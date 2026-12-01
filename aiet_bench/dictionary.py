"""Metric dictionary v0 (action A1, subset implemented in this iteration).

Every metric the report emits must resolve to exactly one entry here; ``report.py``
raises on an unknown key. Tiers follow benchmark-actions.md §2:

    A  invariant          compare across sites directly
    B  normalizable       compare with the stated context / normalization
    C  site-conditional   never compare raw across sites; route through the site anchor

Spans follow benchmark.md §2:  A camera+state read, B preprocess, C policy forward,
D postprocess, E action processor + serial write.  F (actuation) is only measured by the
D5 fingerprint (``control_latency_ms``).
"""

from __future__ import annotations

from dataclasses import dataclass

DICTIONARY_VERSION = "0.1"


@dataclass(frozen=True)
class Metric:
    key: str
    unit: str
    tier: str
    span: str
    definition: str
    context: str = ""


_M = [
    # ---- model descriptors (A) -------------------------------------------------------
    Metric("params_total", "count", "A", "-", "Total parameters of the loaded policy."),
    Metric("params_trainable", "count", "A", "-", "Parameters with requires_grad at load time."),
    Metric("denoising_steps", "steps", "A", "-",
           "Flow/diffusion steps per chunk as loaded (None for non-iterative heads)."),
    Metric("chunk_size", "actions", "A", "-", "Prediction horizon of one forward pass."),
    # ---- task outcome (C) ------------------------------------------------------------
    Metric("success_rate", "proportion", "C", "trial",
           "Fraction of scored trials reaching the task's success_score. Wilson 95% CI.",
           "Site anchor required for cross-site use."),
    Metric("rubric_distribution", "count per level", "C", "trial",
           "Ordinal rubric outcome counts. Kept ordinal; the mean is descriptive only."),
    Metric("rubric_mean_normalized", "[0,1]", "C", "trial",
           "Mean rubric score / max score. Descriptive; assumes equal step utility."),
    Metric("time_to_success_s", "s", "C", "trial",
           "Operator-marked completion time, successful trials only (median, IQR). "
           "Selection-biased: read with success_rate; failures are censored at timeout."),
    Metric("intervention_rate", "proportion", "C", "trial",
           "Fraction of trials with any human intervention or safety stop."),
    Metric("terminal_stage_distribution", "count per stage", "C", "trial",
           "Stage reached by each trial (E4), derived from the rubric."),
    # ---- failure structure (B) -------------------------------------------------------
    Metric("failure_mode_share", "proportion of failed trials", "B", "trial",
           "Multi-label: fraction of failed trials carrying each mode (rows may sum >100%)."),
    Metric("primary_failure_share", "proportion of failed trials", "B", "trial",
           "Single-label: fraction of failed trials whose primary mode is each mode (sums to 100%)."),
    Metric("labels_per_failure", "labels", "B", "trial", "Mean number of mode labels per failed trial."),
    Metric("semantic_related_share", "proportion", "B", "trial",
           "A6 aggregate: state-mismatch share (multi-label basis)."),
    Metric("execution_related_share", "proportion", "B", "trial",
           "A6 aggregate: mean of grasp-instability and repetition-loop shares (multi-label basis)."),
    # ---- recovery (B/C) --------------------------------------------------------------
    Metric("recovery_rate", "proportion", "B/C", "trial",
           "Successful recoveries / recovery opportunities, Wilson 95% CI. Always shown with counts.",
           "Denominator is annotator-defined (C5)."),
    Metric("recovery_rate_by_mode", "proportion", "B/C", "trial",
           "Recovery rate split by the failure mode that created the opportunity."),
    # ---- timing (B) -------------------------------------------------------------------
    Metric("observe_ms", "ms", "B", "A",
           "robot.get_observation(): motor sync_read + latest camera frames."),
    Metric("frame_age_ms", "ms", "B", "A",
           "Age of the oldest camera frame at the end of the observation read."),
    Metric("preprocess_ms", "ms", "B", "B", "Policy preprocessor pipeline, per real inference."),
    Metric("forward_ms", "ms", "B", "C",
           "Policy forward pass (predict_action_chunk / _get_action_chunk), CUDA-synchronized.",
           "Needs GPU model, runtime, denoising steps; compare with open-loop span-C numbers."),
    Metric("postprocess_ms", "ms", "B", "D", "Policy postprocessor pipeline, per real inference."),
    Metric("inference_ms", "ms", "B", "B-D", "preprocess + forward + postprocess, per real inference."),
    Metric("send_ms", "ms", "B", "E", "Robot action processor + serial write of one command."),
    Metric("sensor_to_command_ms", "ms", "B", "A-E",
           "Observation read start -> first command from that inference written (t5 - t0)."),
    Metric("action_staleness_ms", "ms", "B", "frame->E",
           "Per executed command: write time minus capture time of the oldest frame that produced it."),
    Metric("loop_period_ms", "ms", "C", "tick", "Achieved control-tick period."),
    Metric("tick_overrun_rate", "proportion", "C", "tick",
           "Per-tick deadline (1/loop rate): ticks whose body exceeded the period."),
    Metric("starved_tick_rate", "proportion", "C", "tick",
           "Ticks with no action available (async chunk deadline missed, or sync warmup)."),
    Metric("chunk_deadline_miss_rate", "proportion", "C", "inference",
           "Inferences whose inference_ms exceeded the chunk budget (executed actions / fps)."),
    Metric("inference_rate_hz", "Hz", "B", "inference",
           "Real inferences per second of active trial time at batch 1 (A1 'inference rate')."),
    Metric("nominal_replan_hz", "Hz", "C", "inference",
           "Configured replanning rate: fps / executed actions per chunk."),
    Metric("executed_action_rate_hz", "Hz", "C", "tick", "Commands actually written per second."),
    Metric("span_closure_error", "proportion", "B", "tick",
           "|sum of measured tick spans - tick body| / tick body (B1 acceptance: <= 2%)."),
    Metric("unattributed_ms", "ms", "B", "tick",
           "tick body - sum of measured spans: glue code (frame build, interpolation, video push) "
           "plus GIL contention from the RTC thread. Read with span_closure_error on short ticks."),
    # ---- resources (B) ----------------------------------------------------------------
    Metric("gpu_util_pct", "%", "B", "trial", "NVML GPU utilization during the trial (mean, p95).",
           "Needs device model and contention context."),
    Metric("gpu_power_w", "W", "B", "trial", "NVML board power during the trial (mean, p95)."),
    Metric("gpu_energy_j", "J", "B", "trial",
           "GPU-board energy per trial. Boundary: GPU board only (NVML), NOT whole system."),
    Metric("gpu_energy_per_inference_j", "J", "B", "trial",
           "gpu_energy_j / real inferences. Includes idle draw; read with gpu_energy_above_idle_j."),
    Metric("gpu_idle_power_w", "W", "B", "session",
           "Mean GPU board power over a quiet window with the policy loaded, before warm-up."),
    Metric("gpu_energy_above_idle_j", "J", "B", "trial",
           "gpu_energy_j - gpu_idle_power_w x trial duration: the energy the rollout added."),
    Metric("gpu_energy_above_idle_per_inference_j", "J", "B", "trial",
           "gpu_energy_above_idle_j / real inferences."),
    Metric("gpu_energy_per_success_j", "J", "C->B", "config",
           "Total GPU energy of all trials / successful trials. Report with the site anchor."),
    Metric("gpu_temp_c_max", "C", "B", "trial", "Max GPU temperature (thermal drift indicator)."),
    Metric("peak_mem_allocated_mib", "MiB", "B", "trial", "torch.cuda.max_memory_allocated in trial."),
    Metric("peak_mem_reserved_mib", "MiB", "B", "trial", "torch.cuda.max_memory_reserved in trial."),
    Metric("cpu_util_pct", "%", "B", "trial", "System CPU utilization during the trial (mean)."),
    # ---- embodiment fingerprint (A/B), D5 subset --------------------------------------
    Metric("pose_repeatability_deg", "deg", "A/B", "F",
           "Encoder-referenced: spread (max distance from mean) of settled pose over N visits."),
    Metric("pose_accuracy_deg", "deg", "A/B", "F", "Encoder-referenced: |settled - commanded| mean."),
    Metric("backlash_deg", "deg", "A/B", "F",
           "Encoder-referenced: settled-position gap approaching the same target from + and -."),
    Metric("tracking_rmse_deg", "deg", "A/B", "F", "RMS commanded-vs-read error on the standard sweep."),
    Metric("tracking_lag_ms", "ms", "A/B", "F", "Lag maximizing commanded/read cross-correlation."),
    Metric("trajectory_jitter_deg", "deg", "A/B", "F",
           "Mean over timesteps of the across-repeat std of the read trajectory."),
    Metric("control_latency_ms", "ms", "A/B", "E-F",
           "Step command write -> first encoder change beyond threshold (includes read latency)."),
]

METRICS: dict[str, Metric] = {m.key: m for m in _M}
assert len(METRICS) == len(_M), "duplicate metric key"


def lookup(key: str) -> Metric:
    try:
        return METRICS[key]
    except KeyError:
        raise KeyError(f"Metric '{key}' has no dictionary entry (A1): add it to aiet_bench/dictionary.py") from None


def tier(key: str) -> str:
    return lookup(key).tier
