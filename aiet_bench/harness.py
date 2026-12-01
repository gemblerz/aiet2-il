"""B3 session runner: ``python -m aiet_bench run``.

One session = one benchmark config (checkpoint + control stack) on one site, over a list
of bundle items. Per trial it writes::

    <out>/<site_id>/<session_id>/
        manifest.json         session manifest (B2): site/task/config/taxonomy docs + digests,
                              effective control stack (A3), model descriptor, provenance (B4)
        environment.lock      installed packages of the interpreter that ran the session
        bundle.json           the seeded initial conditions (C1)
        trials/<NNN>_item<III>/
            record.json       trial record (B2): outcome, scores, metrics, pointers
            ticks.csv         one row per control tick (spans A, E, deadlines, staleness)
            inferences.csv    one row per real inference (spans B, C, D, sensor-to-command)
            resources.csv     GPU/CPU samples during the trial
            video_<cam>.mp4   policy-input video with a trial-time overlay
"""

from __future__ import annotations

import json
import logging
import math
import sys
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from . import MANIFEST_SCHEMA, RECORD_SCHEMA, __version__
from .bundles import make_bundle
from .config import DENOISING_FIELD, BenchConfig, LoadedDoc, build_lerobot_args, load_taxonomy
from .dictionary import DICTIONARY_VERSION
from .metrics import trial_metrics
from .scoring import INLINE, prompt_score, write_json_atomic
from .telemetry import InferenceRecord, TickRecord, write_csv

logger = logging.getLogger(__name__)


def parse_rollout_config(lerobot_args: list[str]):
    """Build LeRobot's RolloutConfig exactly as ``lerobot-rollout`` would from these flags."""
    import lerobot.scripts.lerobot_rollout  # noqa: F401  (registers robot/camera/teleop configs)
    from lerobot.configs import parser
    from lerobot.rollout import RolloutConfig

    def _parse(cfg):
        return cfg

    # parser.wrap reads the first argument's annotation to pick the config class; this module
    # uses postponed (string) annotations, so set the real class explicitly.
    _parse.__annotations__ = {"cfg": RolloutConfig}
    _parse = parser.wrap()(_parse)

    saved = sys.argv
    sys.argv = ["aiet_bench"] + lerobot_args
    try:
        return _parse()
    finally:
        sys.argv = saved


def model_descriptor(policy) -> dict:
    c = policy.config
    params = list(policy.parameters())
    field = DENOISING_FIELD.get(getattr(c, "type", ""))
    rtc = getattr(c, "rtc_config", None)
    return {
        "type": getattr(c, "type", type(policy).__name__),
        "params_total": int(sum(p.numel() for p in params)),
        "params_trainable": int(sum(p.numel() for p in params if p.requires_grad)),
        "dtype": str(params[0].dtype) if params else None,
        "chunk_size": getattr(c, "chunk_size", None),
        "n_action_steps": getattr(c, "n_action_steps", None),
        "temporal_ensemble_coeff": getattr(c, "temporal_ensemble_coeff", None),
        "denoising_steps": getattr(c, field, None) if field else None,
        "use_amp": getattr(c, "use_amp", None),
        "rtc_config": asdict(rtc) if rtc is not None and hasattr(rtc, "__dataclass_fields__") else None,
        "input_features": {k: str(v) for k, v in (getattr(c, "input_features", {}) or {}).items()},
    }


def effective_control_stack(cfg: BenchConfig, rcfg, model: dict, task: dict) -> dict:
    """A3 block: declared values plus what LeRobot actually resolved."""
    cs = dict(cfg.control_stack)
    eff = {
        "inference": rcfg.inference.type,
        "sync_or_async": "sync (blocking forward in the tick)" if rcfg.inference.type == "sync"
        else "async (RTC background thread)",
        "fps": rcfg.fps,
        "interpolation_multiplier": rcfg.interpolation_multiplier,
        "loop_rate_hz": rcfg.fps * rcfg.interpolation_multiplier,
        "runtime": "torch_compile" if rcfg.use_torch_compile else "eager",
        "device": rcfg.device,
        "placement": cs.get("placement"),
        "denoising_steps": model.get("denoising_steps"),
        "prediction_horizon": model.get("chunk_size"),
        "n_action_steps": model.get("n_action_steps"),
        "temporal_ensembling": model.get("temporal_ensemble_coeff"),
        "smoothing": "linear interpolation" if rcfg.interpolation_multiplier > 1 else "none",
        "observation_age_policy": "latest camera frame (read_latest, max_age 500 ms)",
        "timeout_s": task["timeout_s"],
        "dtype": model.get("dtype"),
        "use_amp": model.get("use_amp"),
    }
    if rcfg.inference.type == "rtc":
        r = rcfg.inference.rtc
        eff.update({
            "execution_horizon": r.execution_horizon,  # RTC guidance prefix length
            "queue_threshold": rcfg.inference.queue_threshold,  # replan trigger (queue depth)
            "rtc_enabled": r.enabled,
            "rtc_mode": r.mode,
            "rtc_max_guidance_weight": getattr(r, "max_guidance_weight", None),
        })
    else:
        eff["execution_horizon"] = model.get("n_action_steps")
    return {"declared": cs, "effective": eff}


def _rel(rec: InferenceRecord, t0: float) -> InferenceRecord:
    d = asdict(rec)
    for k in ("t_start", "obs_t0", "obs_frame_t", "t_commit", "first_cmd_t"):
        d[k] = d[k] - t0 if not math.isnan(d[k]) else math.nan
    return InferenceRecord(**d)


def _parse_items(spec: str | None, n_trials: int | None, bundle_n: int) -> list[int]:
    if spec:
        out = []
        for part in spec.split(","):
            if "-" in part:
                a, b = part.split("-")
                out += list(range(int(a), int(b) + 1))
            else:
                out.append(int(part))
    else:
        out = list(range(n_trials if n_trials is not None else bundle_n))
    bad = [i for i in out if not 0 <= i < bundle_n]
    if bad:
        raise ValueError(f"bundle items {bad} out of range 0..{bundle_n - 1}")
    return out


def _print_trial_summary(n, total, m, stop):
    t, r = m["timing"], m["rates"]

    def g(d, k="p50"):
        v = d.get(k)
        return f"{v:7.1f}" if isinstance(v, float) and not math.isnan(v) else "    n/a"

    print(f"  trial {n + 1}/{total} stop={stop}  infer p50{g(t['inference_ms'])} ms  "
          f"fwd p50{g(t['forward_ms'])} ms  s2c p50{g(t['sensor_to_command_ms'])} ms  "
          f"stale p50{g(t['action_staleness_ms'])} ms  starved={r['starved_tick_rate']:.3f}  "
          f"overrun={r['tick_overrun_rate']:.3f}  inf/s={r['inference_rate_hz']:.2f}")


def run_session(a) -> Path:
    import torch
    from lerobot.rollout import build_rollout_context
    from lerobot.utils.process import ProcessSignalHandler

    from .instrument import Probe
    from .provenance import capture
    from .strategy import BenchmarkStrategy, OperatorInput
    from .telemetry import ResourceSampler
    from .video import VideoRecorder

    site = LoadedDoc.load(a.site)
    task = LoadedDoc.load(a.task)
    taxonomy = load_taxonomy(a.taxonomy)

    schedule_run = None
    config_path = a.config
    if a.schedule:
        sched = json.loads(Path(a.schedule).read_text())
        schedule_run = sched["runs"][a.run_index]
        config_path = schedule_run["config"]
        bundle = sched["bundle"]
        items = schedule_run["items"]
    else:
        bundle = make_bundle(task.data, a.bundle_seed, a.bundle_size)
        items = _parse_items(a.items, a.trials, bundle["n"])
    if bundle["task_id"] != task.data["task_id"]:
        raise ValueError(f"bundle is for task {bundle['task_id']}, not {task.data['task_id']}")
    cfg = BenchConfig.load(config_path, a.policy_path)

    if a.mock:
        from . import mock_robot  # noqa: F401  (registers aiet_mock_so101)
    lr_args = build_lerobot_args(cfg, site.data, task.data, mock=a.mock)
    logger.info("lerobot args: %s", " ".join(lr_args))
    rcfg = parse_rollout_config(lr_args)

    site_id = site.data["site_id"]
    session_id = f"{time.strftime('%Y%m%d-%H%M%S')}_{cfg.config_id}" + ("_mock" if a.mock else "")
    out = Path(a.out) / site_id / session_id
    (out / "trials").mkdir(parents=True, exist_ok=False)
    write_json_atomic(out / "bundle.json", bundle)

    timeout_s = float(a.timeout if a.timeout is not None else task.data["timeout_s"])
    home = (site.data.get("embodiment") or {}).get("home_pose")
    cam_keys = list((site.data.get("cameras") or {}).keys())

    signal_handler = ProcessSignalHandler(use_threads=True, display_pid=False)
    shutdown = signal_handler.shutdown_event
    probe = Probe(cuda_sync=not a.no_cuda_sync)
    strategy = BenchmarkStrategy(rcfg.strategy, probe)
    dev_index = (torch.device(rcfg.device).index or 0) if str(rcfg.device).startswith("cuda") else 0
    sampler = ResourceSampler(device_index=dev_index)

    print(f"\nSession {session_id}\n  output: {out}\n  loading policy + connecting robot ...")
    ctx = build_rollout_context(rcfg, shutdown)
    manifest: dict = {}
    n_done = 0
    try:
        strategy.setup(ctx)
        model = model_descriptor(strategy._engine._policy)
        if cfg.policy_family != "unknown" and model["type"] != cfg.policy_family:
            logger.warning("config says policy family '%s' but checkpoint is '%s'", cfg.policy_family,
                           model["type"])
        emb = site.data["embodiment"]
        prov, lock_text = capture(rcfg.device, cfg.policy_path, emb["robot_type"], emb["robot_id"],
                                  site.data.get("fingerprint_dir"))
        (out / "environment.lock").write_text(lock_text)
        declared_gpu = (site.data.get("compute") or {}).get("inference_device")
        actual_gpu = prov["gpu"].get("device_name")
        if declared_gpu and actual_gpu and declared_gpu != actual_gpu:
            logger.warning("site profile declares GPU '%s' but session runs on '%s'", declared_gpu, actual_gpu)
        manifest = {
            "schema": MANIFEST_SCHEMA,
            "aiet_bench_version": __version__,
            "metric_dictionary_version": DICTIONARY_VERSION,
            "session_id": session_id,
            "site_id": site_id,
            "site_profile_version": site.data.get("profile_version"),
            "mock_robot": bool(a.mock),
            "operator": a.operator,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "status": "running",
            "config_id": cfg.config_id,
            "purpose": schedule_run["purpose"] if schedule_run else a.purpose,
            "schedule": {"file": a.schedule, "run_index": a.run_index} if schedule_run else None,
            "site": {**site.ref(), "data": site.data},
            "task": {**task.ref(), "data": task.data},
            "taxonomy": {**taxonomy.ref(), "data": taxonomy.data},
            "config": {**cfg.doc.ref(), "data": cfg.doc.data},
            "bundle_id": bundle["bundle_id"],
            "items": items,
            "lerobot_args": lr_args,
            "control_stack": effective_control_stack(cfg, rcfg, model, task.data),
            "model": model,
            "measurement": {
                "cuda_sync_around_forward": probe.cuda_sync,
                "resource_backend": sampler.backend,
                "energy_boundary": sampler.energy_boundary,
                "probe_attached": probe.attached,
                "warmup_inferences": a.warmup,
            },
            "provenance": prov,
        }
        write_json_atomic(out / "manifest.json", manifest)

        sampler.start()
        idle_w = sampler.idle_baseline(a.idle_s) if a.idle_s > 0 else None
        manifest["measurement"]["gpu_idle_power_w"] = idle_w
        manifest["measurement"]["idle_baseline_s"] = a.idle_s
        write_json_atomic(out / "manifest.json", manifest)
        strategy.warmup(ctx, a.warmup)
        operator = OperatorInput(enabled=not a.auto)
        loop_hz = rcfg.fps * rcfg.interpolation_multiplier

        for n, item_idx in enumerate(items):
            if shutdown.is_set():
                break
            item = bundle["items"][item_idx]
            if not a.auto:
                print(f"\n=== trial {n + 1}/{len(items)}  bundle item {item_idx} ===")
                print(f"  reset: {task.data.get('reset_procedure', '').strip()}")
                print(f"  initial condition: {item['conditions']}")
                print("  During the trial type  s=success  f=failure  x=intervention  (+Enter); "
                      f"timeout {timeout_s:.0f}s.")
                if input("  Enter to START (q + Enter ends the session): ").strip().lower() == "q":
                    break
            trial_seed = (a.seed * 1_000_003 + n) % 2**31
            torch.manual_seed(trial_seed)
            tdir = out / "trials" / f"{n:03d}_item{item_idx:03d}"
            tdir.mkdir()
            video = None if a.no_video else VideoRecorder(tdir, cam_keys, fps=loop_hz)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            t_win = sampler.begin_window()
            result = strategy.run_trial(ctx, timeout_s, operator, video)
            samples, energy = sampler.end_window(t_win)
            peak = {}
            if torch.cuda.is_available():
                peak = {"peak_mem_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                        "peak_mem_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}
            video_info = video.close() if video else {}

            infs = [_rel(r, result.t0_abs) for r in probe.trial_inferences()]
            write_csv(tdir / "ticks.csv", result.ticks, TickRecord)
            write_csv(tdir / "inferences.csv", infs, InferenceRecord)
            with open(tdir / "resources.csv", "w") as f:
                f.write("t,gpu_util_pct,gpu_power_w,gpu_mem_used_mib,gpu_temp_c,cpu_util_pct\n")
                for s in samples:
                    f.write(",".join([f"{s[0] - result.t0_abs:.4f}", *[f"{x:.2f}" for x in s[1:]]]) + "\n")
            metrics = trial_metrics([asdict(t) for t in result.ticks], [asdict(r) for r in infs], samples,
                                    energy, manifest["control_stack"]["effective"], model, peak,
                                    idle_power_w=idle_w, duration_s=result.duration_s)
            _print_trial_summary(n, len(items), metrics, result.stop_reason)

            record = {
                "schema": RECORD_SCHEMA,
                "trial_uid": uuid.uuid4().hex,
                "session_id": session_id,
                "site_id": site_id,
                "config_id": cfg.config_id,
                "task_id": task.data["task_id"],
                "trial_index": n,
                "bundle_id": bundle["bundle_id"],
                "bundle_item": item,
                "seed": trial_seed,
                "started_at": result.t_start_wall,
                "duration_s": result.duration_s,
                "stop_reason": result.stop_reason,
                "t_stop_s": result.t_stop_s,
                "timeout_s": timeout_s,
                "video": video_info,
                "traces": {"ticks": "ticks.csv", "inferences": "inferences.csv", "resources": "resources.csv"},
                "energy_boundary": sampler.energy_boundary,
                "metrics": metrics,
                "scores": [],
            }
            # Score while the scene is still in its final state, before the arm moves home.
            if a.score == INLINE and not a.auto:
                record["scores"].append(prompt_score(task.data, taxonomy.data, a.operator, INLINE,
                                                     stop_reason=result.stop_reason))
            write_json_atomic(tdir / "record.json", record)
            n_done += 1
            if not shutdown.is_set():
                strategy.go_home(ctx, home)
        manifest["status"] = "completed" if n_done == len(items) else "partial"
    except BaseException:
        if manifest:
            manifest["status"] = "aborted"
        raise
    finally:
        sampler.stop()
        try:
            strategy.teardown(ctx)
        finally:
            if manifest:
                manifest["ended_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                manifest["trials_completed"] = n_done
                write_json_atomic(out / "manifest.json", manifest)
    print(f"\nSession {manifest.get('status')}: {n_done}/{len(items)} trial(s) -> {out}")
    return out
