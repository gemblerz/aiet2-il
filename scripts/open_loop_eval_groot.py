#!/usr/bin/env python3
"""Open-loop evaluation for Isaac-GR00T checkpoints.

Mirrors the output schema of scripts/open_loop_eval.py (overall / per_joint /
per_horizon / timing) so results can be compared side-by-side with the SmolVLA
and Pi0.5 JSONs produced by that script.

Must run inside the Isaac-GR00T venv (which has `gr00t` installed):

    source "$ISAAC_GR00T_DIR/.venv/bin/activate"
    python scripts/open_loop_eval_groot.py \
        --model_path <path/to/checkpoint-NNNN> \
        --dataset_path ./artifacts/datasets/so101_overhead_groot/dataset \
        --embodiment_tag new_embodiment \
        --max_episodes 5 --warmup_steps 5 \
        --output_json ./artifacts/eval-gr00t/gr00t_open_loop.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
from groot_isaac import so101_overhead_config  # noqa: F401 — registers modality

from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.policy.gr00t_policy import Gr00tPolicy


@dataclass
class EvalAggregate:
    sum_sq: float = 0.0
    sum_abs: float = 0.0
    count: int = 0
    max_abs: float = 0.0

    def update(self, diff: np.ndarray) -> None:
        if diff.size == 0:
            return
        abs_diff = np.abs(diff)
        self.sum_sq += float(np.sum(diff * diff))
        self.sum_abs += float(np.sum(abs_diff))
        self.count += int(diff.size)
        self.max_abs = max(self.max_abs, float(np.max(abs_diff)))

    def metrics(self) -> dict[str, float]:
        if self.count == 0:
            return {"mse": 0.0, "rmse": 0.0, "mae": 0.0, "max_abs_err": self.max_abs}
        mse = self.sum_sq / self.count
        return {
            "mse": mse,
            "rmse": mse ** 0.5,
            "mae": self.sum_abs / self.count,
            "max_abs_err": self.max_abs,
        }


@dataclass
class TimingAggregate:
    latencies_ms: list[float] = field(default_factory=list)

    def update(self, latency_s: float) -> None:
        self.latencies_ms.append(latency_s * 1000.0)

    def metrics(self, *, chunk_size: int, batch_size: int, dataset_fps: int) -> dict[str, Any]:
        n = len(self.latencies_ms)
        if n == 0:
            return {"measured_forward_passes": 0}
        arr = sorted(self.latencies_ms)

        def _pct(p: float) -> float:
            k = max(0, min(n - 1, int(round((n - 1) * p))))
            return arr[k]

        mean_ms = sum(self.latencies_ms) / n
        chunk_span_s = chunk_size / float(dataset_fps) if dataset_fps > 0 else 0.0
        rtf = (chunk_span_s / (mean_ms / 1000.0)) if mean_ms > 0 else float("inf")
        return {
            "measured_forward_passes": n,
            "batch_size": batch_size,
            "chunk_size": chunk_size,
            "dataset_fps": dataset_fps,
            "mean_ms_per_forward": mean_ms,
            "p50_ms_per_forward": _pct(0.50),
            "p95_ms_per_forward": _pct(0.95),
            "min_ms_per_forward": arr[0],
            "max_ms_per_forward": arr[-1],
            "mean_ms_per_sample_batched": mean_ms / max(batch_size, 1),
            "chunk_horizon_covers_s": chunk_span_s,
            "chunk_real_time_factor": rtf,
        }


def _as_td(arr: np.ndarray, key_label: str) -> np.ndarray:
    """Normalize a per-key chunk to shape (T, D). Handles (T,), (T, D), (1, T, D), (T, D, 1)."""
    a = np.asarray(arr)
    # Drop a leading length-1 batch axis
    while a.ndim > 2 and a.shape[0] == 1:
        a = a[0]
    # Drop a trailing length-1 axis (e.g., (T, D, 1))
    while a.ndim > 2 and a.shape[-1] == 1:
        a = a[..., 0]
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError(f"Could not normalize {key_label} to (T, D); got shape {np.asarray(arr).shape}")
    return a


def _concat_target(step_data: Any, action_keys: list[str]) -> tuple[np.ndarray, list[int]]:
    """Return [H, D] ground-truth chunk + per-key column widths."""
    parts: list[np.ndarray] = []
    widths: list[int] = []
    for k in action_keys:
        a = _as_td(step_data.actions[k], key_label=f"target[{k}]")
        parts.append(a)
        widths.append(a.shape[1])
    return np.concatenate(parts, axis=-1), widths


def _concat_pred(pred: dict[str, np.ndarray], action_keys: list[str], widths: list[int]) -> np.ndarray:
    """Concatenate predicted chunks keyed by (possibly prefixed) action keys. Returns [H, D]."""
    parts: list[np.ndarray] = []
    for k, w in zip(action_keys, widths):
        v = pred.get(f"action.{k}", pred.get(k))
        if v is None:
            raise KeyError(f"Policy output missing action key {k!r} / 'action.{k}'. Got {list(pred.keys())}")
        v = _as_td(v, key_label=f"pred[{k}]")
        if v.shape[1] < w:
            raise ValueError(f"Pred for {k} has {v.shape[1]} dims, target expects {w}")
        parts.append(v[:, :w])
    return np.concatenate(parts, axis=-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--dataset_path", required=True)
    ap.add_argument("--embodiment_tag", default="new_embodiment")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--episode", type=int, default=None, help="Evaluate a single episode id only.")
    ap.add_argument("--max_episodes", type=int, default=0, help="0 = all episodes.")
    ap.add_argument("--max_steps_per_episode", type=int, default=0, help="0 = all steps.")
    ap.add_argument("--max_total_steps", type=int, default=0, help="0 = unlimited.")
    ap.add_argument("--warmup_steps", type=int, default=5)
    ap.add_argument("--dataset_fps", type=int, default=30)
    ap.add_argument("--output_json", required=True)
    args = ap.parse_args()

    print(f"[gr00t-eval] loading policy from {args.model_path}", flush=True)
    policy = Gr00tPolicy(
        model_path=args.model_path,
        embodiment_tag=args.embodiment_tag,
        device=args.device,
        strict=True,
    )
    modality_config = policy.get_modality_config()
    action_keys = list(modality_config["action"].modality_keys)
    language_key = modality_config["language"].modality_keys[0]
    emb_tag_resolved = EmbodimentTag.resolve(args.embodiment_tag)

    print(f"[gr00t-eval] loading dataset from {args.dataset_path}", flush=True)
    dataset = LeRobotEpisodeLoader(dataset_path=args.dataset_path, modality_configs=modality_config)
    n_episodes_total = len(dataset)

    if args.episode is not None:
        episode_ids = [args.episode]
    else:
        episode_ids = list(range(n_episodes_total))
        if args.max_episodes > 0:
            episode_ids = episode_ids[: args.max_episodes]

    agg = EvalAggregate()
    per_joint: list[EvalAggregate] | None = None
    per_horizon: list[EvalAggregate] | None = None
    timing = TimingAggregate()
    joint_names: list[str] | None = None
    chunk_size_actual = 0
    total_steps = 0
    cuda_active = args.device.startswith("cuda") and torch.cuda.is_available()

    for ep_idx in episode_ids:
        episode_data = dataset[ep_idx]
        n_steps = len(episode_data)
        if args.max_steps_per_episode > 0:
            n_steps = min(n_steps, args.max_steps_per_episode)

        for step_idx in range(n_steps):
            if args.max_total_steps > 0 and total_steps >= args.max_total_steps:
                break
            try:
                step_data = extract_step_data(
                    episode_data,
                    step_index=step_idx,
                    modality_configs=modality_config,
                    embodiment_tag=emb_tag_resolved,
                    allow_padding=False,
                )
            except Exception:
                break  # off the end of the labelled window

            observation = {
                "video": {k: np.stack(step_data.images[k])[None] for k in step_data.images},
                "state": {k: step_data.states[k][None] for k in step_data.states},
                "language": {language_key: [[step_data.text]]},
            }

            if cuda_active:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            result = policy.get_action(observation)
            if cuda_active:
                torch.cuda.synchronize()
            elapsed_s = time.perf_counter() - t0

            if isinstance(result, tuple):
                pred_actions = result[0]
            else:
                pred_actions = result

            if total_steps >= args.warmup_steps:
                timing.update(elapsed_s)

            if total_steps == 0:
                print("[gr00t-eval] first prediction shapes:", flush=True)
                for k_dbg, v_dbg in pred_actions.items():
                    print(f"    pred[{k_dbg!r}].shape = {np.asarray(v_dbg).shape}", flush=True)
                for k_dbg in action_keys:
                    print(f"    target[{k_dbg!r}].shape = {np.asarray(step_data.actions[k_dbg]).shape}", flush=True)

            target, widths = _concat_target(step_data, action_keys)
            pred = _concat_pred(pred_actions, action_keys, widths)
            H = min(pred.shape[0], target.shape[0])
            D = min(pred.shape[1], target.shape[1])
            diff = pred[:H, :D] - target[:H, :D]

            agg.update(diff)
            if per_joint is None:
                per_joint = [EvalAggregate() for _ in range(D)]
                per_horizon = [EvalAggregate() for _ in range(H)]
                chunk_size_actual = H
                joint_names = []
                for k, w in zip(action_keys, widths):
                    if w == 1:
                        joint_names.append(k)
                    else:
                        joint_names.extend(f"{k}_{i}" for i in range(w))
                joint_names = joint_names[:D]
                while len(joint_names) < D:
                    joint_names.append(f"joint_{len(joint_names)}")
            for j in range(D):
                per_joint[j].update(diff[:, j])
            for h in range(H):
                per_horizon[h].update(diff[h, :])

            total_steps += 1
            if total_steps % 25 == 0:
                last_ms = timing.latencies_ms[-1] if timing.latencies_ms else 0.0
                print(
                    f"[gr00t-eval] ep={ep_idx} step={step_idx} total={total_steps} "
                    f"last_fwd={last_ms:.1f}ms running_mae={agg.metrics()['mae']:.3f}",
                    flush=True,
                )
        if args.max_total_steps > 0 and total_steps >= args.max_total_steps:
            break

    result_json = {
        "policy_name": "gr00t",
        "policy_path": args.model_path,
        "dataset_path": args.dataset_path,
        "embodiment_tag": args.embodiment_tag,
        "episode": args.episode,
        "device": args.device,
        "batch_size": 1,
        "num_workers": 0,
        "evaluated_batches": total_steps,
        "evaluated_action_values": agg.count,
        "warmup_batches": args.warmup_steps,
        "overall": agg.metrics(),
        "per_joint": [
            {"joint": (joint_names or [f"joint_{i}"])[i], **p.metrics()}
            for i, p in enumerate(per_joint or [])
        ],
        "per_horizon": [h.metrics() for h in (per_horizon or [])],
        "timing": timing.metrics(
            chunk_size=chunk_size_actual, batch_size=1, dataset_fps=args.dataset_fps
        ),
    }

    out_path = Path(args.output_json).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"results": [result_json]}, indent=2))
    print(f"[gr00t-eval] saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
