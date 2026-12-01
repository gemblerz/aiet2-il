"""F3 (subset): aggregate trial records into a comparison report (markdown + JSON).

Rules enforced here:
- every metric key resolves in the A1 dictionary (``dictionary.lookup`` raises otherwise);
- every rate carries a Wilson interval and its counts;
- success is never shown without failure composition, recovery and efficiency (quartet);
- Tier C metrics get a site-anchor caveat when more than one site is in the report;
- mock-robot sessions are excluded unless ``--include-mock`` (they are not results).
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from .dictionary import lookup
from .stats import median_iqr, proportion, summarize
from .telemetry import read_csv

TIMING_KEYS = ("observe_ms", "frame_age_ms", "preprocess_ms", "forward_ms", "postprocess_ms", "inference_ms",
               "send_ms", "sensor_to_command_ms", "action_staleness_ms", "loop_period_ms", "span_closure_error",
               "unattributed_ms")
RATE_KEYS = ("tick_overrun_rate", "starved_tick_rate", "chunk_deadline_miss_rate", "inference_rate_hz",
             "nominal_replan_hz", "executed_action_rate_hz")


def load_sessions(paths: list[str], include_mock: bool) -> list[dict]:
    sessions = []
    for p in paths:
        for mf in sorted(Path(p).rglob("manifest.json")):
            man = json.loads(mf.read_text())
            if man.get("mock_robot") and not include_mock:
                continue
            trials = []
            for rp in sorted((mf.parent / "trials").glob("*/record.json")):
                rec = json.loads(rp.read_text())
                rec["_dir"] = str(rp.parent)
                trials.append(rec)
            sessions.append({"dir": str(mf.parent), "manifest": man, "trials": trials})
    return sessions


def pick_score(rec: dict, scorer: str | None) -> dict | None:
    scores = rec.get("scores") or []
    if scorer:
        scores = [s for s in scores if s.get("scorer") == scorer]
    return scores[0] if scores else None


def _group_key(man: dict) -> tuple:
    purpose = man.get("purpose") or "main"
    return (man["site_id"], man["config_id"], "drift" if purpose.startswith("drift") else "main")


def _pool(trials: list[dict], name: str, cols: tuple[str, ...]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = defaultdict(list)
    for t in trials:
        path = Path(t["_dir"]) / t["traces"][name]
        if not path.exists():
            continue
        rows = read_csv(path)
        for c in cols:
            for r in rows:
                v = r.get(c)
                if name == "ticks" and c in ("send_ms", "staleness_ms") and not r.get("sent"):
                    continue
                if name == "inferences" and c == "sensor_to_command_ms" and not r.get("merged"):
                    continue
                if isinstance(v, float) and not math.isnan(v):
                    out[c].append(v)
    return out


def aggregate(sessions: list[dict], scorer: str | None) -> list[dict]:
    groups: dict[tuple, dict] = {}
    for s in sessions:
        key = _group_key(s["manifest"])
        g = groups.setdefault(key, {"site_id": key[0], "config_id": key[1], "kind": key[2], "sessions": [],
                                    "trials": [], "manifest": s["manifest"]})
        g["sessions"].append(s["dir"])
        g["trials"] += s["trials"]

    out = []
    for key in sorted(groups):
        g = groups[key]
        man = g["manifest"]
        task = man["task"]["data"]
        taxonomy = man["taxonomy"]["data"]
        mode_names = [m["name"] for m in taxonomy["modes"]]
        groups_of = {m["name"]: m.get("aggregate") for m in taxonomy["modes"]}
        trials = g["trials"]
        scored = [(t, pick_score(t, scorer)) for t in trials]
        scored = [(t, s) for t, s in scored if s is not None]
        n = len(scored)
        succ = [(t, s) for t, s in scored if s["success"]]
        fail = [(t, s) for t, s in scored if not s["success"]]
        max_score = max(int(r["score"]) for r in task["rubric"])

        outcome = {
            "n_trials": len(trials),
            "n_scored": n,
            "success_rate": proportion(len(succ), n),
            "rubric_distribution": dict(sorted(Counter(s["rubric_score"] for _, s in scored).items())),
            "rubric_mean_normalized": (sum(s["rubric_score"] for _, s in scored) / (n * max_score)) if n else math.nan,
            "terminal_stage_distribution": dict(Counter(s["terminal_stage"] for _, s in scored)),
            "intervention_rate": proportion(sum(bool(s["intervention"]) for _, s in scored), n),
            "time_to_success_s": median_iqr(
                t["t_stop_s"] for t, s in succ if t.get("stop_reason") == "operator_success"),
        }

        nf = len(fail)
        multi = {m: proportion(sum(m in s["failure_modes"] for _, s in fail), nf) for m in mode_names}
        primary = {m: proportion(sum(s.get("primary_failure") == m for _, s in fail), nf) for m in mode_names}
        exec_modes = [m for m in mode_names if groups_of.get(m) == "execution"]
        sem_modes = [m for m in mode_names if groups_of.get(m) == "semantic"]

        def mean_rate(ms, shares):
            vals = [shares[m]["rate"] for m in ms if not math.isnan(shares[m]["rate"])]
            return sum(vals) / len(vals) if vals else math.nan

        failure = {
            "n_failed": nf,
            "failure_mode_share": multi,
            "primary_failure_share": primary,
            "labels_per_failure": (sum(len(s["failure_modes"]) for _, s in fail) / nf) if nf else math.nan,
            "semantic_related_share": mean_rate(sem_modes, multi),
            "execution_related_share": mean_rate(exec_modes, multi),
            "unlabelled_failures": sum(not s["failure_modes"] for _, s in fail),
        }

        events = [e for _, s in scored for e in s.get("recovery_events", [])]
        recovery = {
            "recovery_rate": proportion(sum(e["recovered"] for e in events), len(events)),
            "recovery_rate_by_mode": {
                m: proportion(sum(e["recovered"] for e in events if e["mode"] == m),
                              sum(e["mode"] == m for e in events))
                for m in mode_names if any(e["mode"] == m for e in events)
            },
        }

        ticks = _pool(trials, "ticks", ("observe_ms", "frame_age_ms", "send_ms", "staleness_ms", "period_ms"))
        infs = _pool(trials, "inferences", ("preprocess_ms", "forward_ms", "postprocess_ms", "inference_ms",
                                            "sensor_to_command_ms"))
        timing = {
            "observe_ms": summarize(ticks["observe_ms"]),
            "frame_age_ms": summarize(ticks["frame_age_ms"]),
            "preprocess_ms": summarize(infs["preprocess_ms"]),
            "forward_ms": summarize(infs["forward_ms"]),
            "postprocess_ms": summarize(infs["postprocess_ms"]),
            "inference_ms": summarize(infs["inference_ms"]),
            "send_ms": summarize(ticks["send_ms"]),
            "sensor_to_command_ms": summarize(infs["sensor_to_command_ms"]),
            "action_staleness_ms": summarize(ticks["staleness_ms"]),
            "loop_period_ms": summarize(ticks["period_ms"]),
            "span_closure_error": summarize(
                t["metrics"]["timing"]["span_closure_error"].get("p50", math.nan) for t in trials),
            "unattributed_ms": summarize(
                t["metrics"]["timing"].get("unattributed_ms", {}).get("p50", math.nan) for t in trials),
        }
        rates = {k: summarize(t["metrics"]["rates"].get(k, math.nan) for t in trials) for k in RATE_KEYS}

        energies = [t["metrics"]["resources"].get("gpu_energy_j") for t in trials]
        energies = [e for e in energies if isinstance(e, (int, float)) and not math.isnan(e)]
        total_e = sum(energies) if energies else math.nan
        resources = {
            "gpu_util_pct": summarize(t["metrics"]["resources"]["gpu_util_pct"].get("mean", math.nan) for t in trials),
            "gpu_power_w": summarize(t["metrics"]["resources"]["gpu_power_w"].get("mean", math.nan) for t in trials),
            "gpu_energy_j": summarize(energies),
            "gpu_energy_per_inference_j": summarize(
                t["metrics"]["resources"].get("gpu_energy_per_inference_j", math.nan) for t in trials),
            "gpu_energy_above_idle_j": summarize(
                t["metrics"]["resources"].get("gpu_energy_above_idle_j", math.nan) for t in trials),
            "gpu_energy_above_idle_per_inference_j": summarize(
                t["metrics"]["resources"].get("gpu_energy_above_idle_per_inference_j", math.nan) for t in trials),
            "gpu_idle_power_w": man["measurement"].get("gpu_idle_power_w"),
            "gpu_energy_per_success_j": (total_e / len(succ)) if succ and energies else math.nan,
            "gpu_temp_c_max": max((t["metrics"]["resources"].get("gpu_temp_c_max", math.nan) for t in trials),
                                  default=math.nan),
            "peak_mem_allocated_mib": max((t["metrics"]["resources"].get("peak_mem_allocated_mib", 0) for t in trials),
                                          default=math.nan),
            "peak_mem_reserved_mib": max((t["metrics"]["resources"].get("peak_mem_reserved_mib", 0) for t in trials),
                                         default=math.nan),
            "cpu_util_pct": summarize(t["metrics"]["resources"]["cpu_util_pct"].get("mean", math.nan) for t in trials),
            "energy_boundary": man["measurement"]["energy_boundary"],
        }
        model = man["model"]
        out.append({
            "site_id": g["site_id"], "config_id": g["config_id"], "kind": g["kind"], "sessions": g["sessions"],
            "control_stack": man["control_stack"]["effective"],
            "model": {k: model.get(k) for k in ("type", "params_total", "params_trainable", "dtype",
                                                 "denoising_steps", "chunk_size", "n_action_steps")},
            "device": man["provenance"]["gpu"].get("device_name"),
            "outcome": outcome, "failure": failure, "recovery": recovery,
            "timing": timing, "rates": rates, "resources": resources,
        })
    return out


# ---------------------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------------------


def _pct(p: dict) -> str:
    if not p.get("n"):
        return "– (0)"
    lo, hi = p["ci95"]
    return f"{100 * p['rate']:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}] ({p['k']}/{p['n']})"


def _num(v, fmt="{:.1f}") -> str:
    return "–" if v is None or (isinstance(v, float) and math.isnan(v)) else fmt.format(v)


def _t(key: str) -> str:
    return lookup(key).tier


def render_markdown(groups: list[dict]) -> str:
    sites = {g["site_id"] for g in groups}
    multi_site = len(sites) > 1
    caveat = " ⚠ site-local" if multi_site else ""
    L = ["# AIET benchmark report", ""]
    L.append(f"Sites: {', '.join(sorted(sites))}. Configs: {len({g['config_id'] for g in groups})}. "
             "Intervals are Wilson 95%. Tier per benchmark-actions.md §2.")
    if multi_site:
        L.append("\n> **Tier C metrics are site-conditional.** They are shown per site only. Do not compare "
                 "them across sites without the D1 reference-configuration anchor.")
    main = [g for g in groups if g["kind"] == "main"]
    drift = [g for g in groups if g["kind"] == "drift"]

    L += ["", "## 1. Quartet: success · failure · recovery · efficiency", "",
          f"| site | config | n scored | success ({_t('success_rate')}){caveat} | "
          f"top failure mode, multi-label ({_t('failure_mode_share')}) | "
          f"recovery ({_t('recovery_rate')}) | inference p50 ms ({_t('inference_ms')}) | "
          f"GPU J/success ({_t('gpu_energy_per_success_j')}) |",
          "|---|---|---|---|---|---|---|---|"]
    for g in main:
        fm = g["failure"]["failure_mode_share"]
        top = max(fm.items(), key=lambda kv: kv[1]["k"], default=(None, None))
        top_s = f"{top[0]} {_pct(top[1])}" if top[0] and top[1]["k"] else "–"
        L.append(f"| {g['site_id']} | {g['config_id']} | {g['outcome']['n_scored']}/{g['outcome']['n_trials']} | "
                 f"{_pct(g['outcome']['success_rate'])} | {top_s} | {_pct(g['recovery']['recovery_rate'])} | "
                 f"{_num(g['timing']['inference_ms'].get('p50'))} | "
                 f"{_num(g['resources']['gpu_energy_per_success_j'], '{:.0f}')} |")

    for g in main:
        L += ["", f"## {g['config_id']} @ {g['site_id']}", ""]
        m, cs = g["model"], g["control_stack"]
        L.append(f"- model `{m['type']}` · {_num(m['params_total'], '{:,}')} params · {m['dtype']} · "
                 f"denoising steps {m['denoising_steps']} · chunk {m['chunk_size']}")
        L.append(f"- device {g['device']} · {cs['inference']} · {cs['fps']} Hz × {cs['interpolation_multiplier']} · "
                 f"execution horizon {cs.get('execution_horizon')} · queue threshold {cs.get('queue_threshold', '–')} "
                 f"· runtime {cs['runtime']} · placement {cs.get('placement')}")
        L.append(f"- sessions: {', '.join(Path(s).name for s in g['sessions'])}")
        o = g["outcome"]
        L += ["", "**Task outcome**", "", "| metric | tier | value |", "|---|---|---|",
              f"| success_rate | {_t('success_rate')} | {_pct(o['success_rate'])} |",
              f"| rubric_distribution | {_t('rubric_distribution')} | {o['rubric_distribution']} |",
              f"| rubric_mean_normalized | {_t('rubric_mean_normalized')} | {_num(o['rubric_mean_normalized'], '{:.2f}')} |",
              f"| terminal_stage_distribution | {_t('terminal_stage_distribution')} | {o['terminal_stage_distribution']} |",
              f"| time_to_success_s (median [IQR], n) | {_t('time_to_success_s')} | "
              f"{_num(o['time_to_success_s'].get('median'))} [{_num(o['time_to_success_s'].get('p25'))}, "
              f"{_num(o['time_to_success_s'].get('p75'))}] n={o['time_to_success_s']['n']} |",
              f"| intervention_rate | {_t('intervention_rate')} | {_pct(o['intervention_rate'])} |"]
        f = g["failure"]
        L += ["", f"**Failure structure** ({f['n_failed']} failed, {f['unlabelled_failures']} unlabelled; "
                  f"labels/failure {_num(f['labels_per_failure'], '{:.2f}')})", "",
              f"| mode | multi-label share ({_t('failure_mode_share')}) | primary share ({_t('primary_failure_share')}) |",
              "|---|---|---|"]
        for mode in f["failure_mode_share"]:
            L.append(f"| {mode} | {_pct(f['failure_mode_share'][mode])} | {_pct(f['primary_failure_share'][mode])} |")
        L.append(f"\nsemantic-related {_num(f['semantic_related_share'], '{:.2f}')} · "
                 f"execution-related {_num(f['execution_related_share'], '{:.2f}')} (A6 aggregates)")
        r = g["recovery"]
        L += ["", "**Recovery** (counts always shown; denominator is annotator-defined)", "",
              f"- recovery_rate ({_t('recovery_rate')}): {_pct(r['recovery_rate'])}"]
        for mode, p in r["recovery_rate_by_mode"].items():
            L.append(f"- {mode}: {_pct(p)}")
        L += ["", "**Timing** (pooled over trials; p99 marked * when n < 100)", "",
              "| metric | span | tier | n | p50 | p95 | p99 | std | IQR | p99−p50 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for k in TIMING_KEYS:
            d = g["timing"][k]
            meta = lookup(k)
            fmt = "{:.3f}" if k in ("span_closure_error", "unattributed_ms") else "{:.1f}"
            star = "" if d.get("p99_reliable", True) else "*"
            L.append(f"| {k} | {meta.span} | {meta.tier} | {d.get('n', 0)} | {_num(d.get('p50'), fmt)} | "
                     f"{_num(d.get('p95'), fmt)} | {_num(d.get('p99'), fmt)}{star} | {_num(d.get('std'), fmt)} | "
                     f"{_num(d.get('iqr'), fmt)} | {_num(d.get('p99_minus_p50'), fmt)}{star} |")
        L += ["", "| control-coupling metric | tier | mean over trials | min | max |", "|---|---|---|---|---|"]
        for k in RATE_KEYS:
            d = g["rates"][k]
            fmt = "{:.3f}" if k.endswith("rate") else "{:.2f}"
            L.append(f"| {k} | {_t(k)} | {_num(d.get('mean'), fmt)} | {_num(d.get('min'), fmt)} | {_num(d.get('max'), fmt)} |")
        res = g["resources"]
        L += ["", f"**Resources** (energy boundary: `{res['energy_boundary']}`)", "",
              "| metric | tier | value |", "|---|---|---|",
              f"| gpu_util_pct (mean of trial means) | {_t('gpu_util_pct')} | {_num(res['gpu_util_pct'].get('mean'))} |",
              f"| gpu_power_w (mean of trial means) | {_t('gpu_power_w')} | {_num(res['gpu_power_w'].get('mean'))} |",
              f"| gpu_energy_j per trial (median) | {_t('gpu_energy_j')} | {_num(res['gpu_energy_j'].get('p50'))} |",
              f"| gpu_energy_per_inference_j (median) | {_t('gpu_energy_per_inference_j')} | "
              f"{_num(res['gpu_energy_per_inference_j'].get('p50'), '{:.2f}')} |",
              f"| gpu_idle_power_w (session baseline) | {_t('gpu_idle_power_w')} | {_num(res['gpu_idle_power_w'])} |",
              f"| gpu_energy_above_idle_j per trial (median) | {_t('gpu_energy_above_idle_j')} | "
              f"{_num(res['gpu_energy_above_idle_j'].get('p50'))} |",
              f"| gpu_energy_above_idle_per_inference_j (median) | {_t('gpu_energy_above_idle_per_inference_j')} | "
              f"{_num(res['gpu_energy_above_idle_per_inference_j'].get('p50'), '{:.2f}')} |",
              f"| gpu_energy_per_success_j | {_t('gpu_energy_per_success_j')} | {_num(res['gpu_energy_per_success_j'], '{:.0f}')} |",
              f"| gpu_temp_c_max | {_t('gpu_temp_c_max')} | {_num(res['gpu_temp_c_max'], '{:.0f}')} |",
              f"| peak_mem_allocated_mib | {_t('peak_mem_allocated_mib')} | {_num(res['peak_mem_allocated_mib'], '{:.0f}')} |",
              f"| peak_mem_reserved_mib | {_t('peak_mem_reserved_mib')} | {_num(res['peak_mem_reserved_mib'], '{:.0f}')} |",
              f"| cpu_util_pct (mean of trial means) | {_t('cpu_util_pct')} | {_num(res['cpu_util_pct'].get('mean'))} |"]

    if drift:
        L += ["", "## Drift checks (reference configuration, C1)", "",
              "| site | config | n scored | success | inference p50 ms |", "|---|---|---|---|---|"]
        for g in drift:
            L.append(f"| {g['site_id']} | {g['config_id']} | {g['outcome']['n_scored']} | "
                     f"{_pct(g['outcome']['success_rate'])} | {_num(g['timing']['inference_ms'].get('p50'))} |")
        L.append("\nCompare drift-check success against the same configuration's main-block success; "
                 "flag the session if the intervals do not overlap.")
    return "\n".join(L) + "\n"


def _clean(o):
    if isinstance(o, float) and math.isnan(o):
        return None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def build_report(paths: list[str], out: str | None, scorer: str | None, include_mock: bool) -> str:
    sessions = load_sessions(paths, include_mock)
    if not sessions:
        raise SystemExit("no sessions found (mock sessions need --include-mock)")
    groups = aggregate(sessions, scorer)
    md = render_markdown(groups)
    if out:
        Path(out).write_text(md)
        Path(out).with_suffix(".json").write_text(json.dumps(_clean(groups), indent=2, default=str))
    return md
