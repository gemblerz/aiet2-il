"""Per-trial metrics computed from the raw traces (keys resolve in ``dictionary.py``).

Raw traces (ticks.csv / inferences.csv / resources.csv) are always kept next to the
record, so metrics can be recomputed when definitions change (F2) without re-running.
"""

from __future__ import annotations

import math
from collections import Counter

from .stats import summarize


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def _rate(num: int, den: int) -> float:
    return num / den if den else math.nan


def chunk_budget_ms(control_stack: dict, model: dict) -> float:
    """Time an inference has before the robot starves.

    RTC (LeRobot): a new inference starts when the queue depth falls to
    ``queue_threshold``, so it has queue_threshold / fps before the queue is empty
    (capped by the chunk length). Sync: the forward pass blocks the tick, so the per-tick
    period is the budget.
    """
    fps = float(control_stack["fps"])
    if control_stack["inference"] == "rtc":
        steps = int(control_stack["queue_threshold"])
        if model.get("chunk_size"):
            steps = min(steps, int(model["chunk_size"]))
        return 1e3 * steps / fps
    return 1e3 / (fps * int(control_stack.get("interpolation_multiplier", 1)))


def nominal_replan_hz(control_stack: dict, model: dict) -> float:
    fps = float(control_stack["fps"])
    chunk = model.get("chunk_size")
    if control_stack["inference"] == "rtc":
        if not chunk:
            return math.nan
        executed = max(1, int(chunk) - int(control_stack["queue_threshold"]))
        return fps / executed
    if model.get("temporal_ensemble_coeff") is not None:
        return fps
    n_exec = model.get("n_action_steps") or 1
    return fps / int(n_exec)


def trial_metrics(ticks: list[dict], infs: list[dict], resources: list[tuple], energy_j: float | None,
                  control_stack: dict, model: dict, peak_mem: dict, idle_power_w: float | None = None,
                  duration_s: float | None = None) -> dict:
    sent = [t for t in ticks if int(t["sent"])]
    t_first = _f(sent[0]["t"]) if sent else math.nan
    t_end = _f(ticks[-1]["t"]) + _f(ticks[-1]["period_ms"]) / 1e3 if ticks else math.nan
    active_s = (t_end - t_first) if sent else math.nan
    after_first = [t for t in ticks if sent and _f(t["t"]) >= t_first]

    merged = [r for r in infs if int(r["merged"])]
    budget = chunk_budget_ms(control_stack, model)

    closure, unattributed = [], []
    for t in ticks:
        body = _f(t["body_ms"])
        parts = sum(_f(t[k]) for k in ("observe_ms", "process_obs_ms", "infer_call_ms", "send_ms"))
        if body > 0:
            closure.append(abs(body - parts) / body)
            unattributed.append(body - parts)

    per_chunk = Counter(int(t["chunk_id"]) for t in sent if int(t["chunk_id"]) >= 0)

    timing = {
        "observe_ms": summarize(_f(t["observe_ms"]) for t in ticks),
        "frame_age_ms": summarize(_f(t["frame_age_ms"]) for t in ticks),
        "preprocess_ms": summarize(_f(r["preprocess_ms"]) for r in infs),
        "forward_ms": summarize(_f(r["forward_ms"]) for r in infs),
        "postprocess_ms": summarize(_f(r["postprocess_ms"]) for r in infs),
        "inference_ms": summarize(_f(r["inference_ms"]) for r in infs),
        "send_ms": summarize(_f(t["send_ms"]) for t in sent),
        "sensor_to_command_ms": summarize(_f(r["sensor_to_command_ms"]) for r in merged),
        "action_staleness_ms": summarize(_f(t["staleness_ms"]) for t in sent),
        "loop_period_ms": summarize(_f(t["period_ms"]) for t in ticks[1:]),
        "span_closure_error": summarize(closure),
        "unattributed_ms": summarize(unattributed),
    }
    rates = {
        # first command written (tick start + its body), relative to trial start
        "startup_ms": (t_first * 1e3 + _f(sent[0]["body_ms"])) if sent else math.nan,
        "tick_overrun_rate": _rate(sum(int(t["overrun"]) for t in ticks), len(ticks)),
        "starved_tick_rate": _rate(sum(int(t["starved"]) for t in after_first), len(after_first)),
        "chunk_budget_ms": budget,
        "chunk_deadline_miss_rate": _rate(sum(_f(r["inference_ms"]) > budget for r in merged), len(merged)),
        "inference_rate_hz": len(merged) / active_s if active_s and active_s > 0 else math.nan,
        "nominal_replan_hz": nominal_replan_hz(control_stack, model),
        "executed_action_rate_hz": len(sent) / active_s if active_s and active_s > 0 else math.nan,
        "executed_actions_per_chunk": summarize(per_chunk.values()),
        "n_ticks": len(ticks),
        "n_sent": len(sent),
        "n_inferences": len(infs),
        "n_merged": len(merged),
        "n_discarded": len(infs) - len(merged),
        "frame_time_known_rate": _rate(sum(not math.isnan(_f(t["frame_age_ms"])) for t in ticks), len(ticks)),
    }

    def col(i):
        return [s[i] for s in resources if not math.isnan(s[i])]

    res = {
        "samples": len(resources),
        "gpu_util_pct": summarize(col(1)),
        "gpu_power_w": summarize(col(2)),
        "gpu_mem_used_mib": summarize(col(3)),
        "gpu_temp_c_max": max(col(4)) if col(4) else math.nan,
        "cpu_util_pct": summarize(col(5)),
        "gpu_energy_j": energy_j if energy_j is not None else math.nan,
        "gpu_energy_per_inference_j": (energy_j / len(merged)) if energy_j and merged else math.nan,
        "gpu_idle_power_w": idle_power_w if idle_power_w is not None else math.nan,
        "gpu_energy_above_idle_j": (energy_j - idle_power_w * duration_s)
        if energy_j is not None and idle_power_w is not None and duration_s else math.nan,
        "gpu_energy_above_idle_per_inference_j": ((energy_j - idle_power_w * duration_s) / len(merged))
        if energy_j is not None and idle_power_w is not None and duration_s and merged else math.nan,
        **peak_mem,
    }
    return {"timing": timing, "rates": rates, "resources": res}
