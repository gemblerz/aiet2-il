"""B3 control loop: a LeRobot ``RolloutStrategy`` that runs one timed trial at a time.

The tick body matches ``lerobot.rollout.strategies.base.BaseStrategy.run`` +
``send_next_action`` (same processors, interpolator, engine calls, in the same order),
with timestamps around each span. The harness calls ``run_trial`` once per trial and
keeps the policy and hardware warm between trials.
"""

from __future__ import annotations

import logging
import math
import select
import sys
import time
from dataclasses import dataclass, field

from lerobot.rollout.strategies.core import RolloutStrategy
from lerobot.utils.constants import OBS_STR
from lerobot.utils.feature_utils import build_dataset_frame
from lerobot.utils.robot_utils import precise_sleep

from .instrument import Probe
from .telemetry import NAN, TickRecord

logger = logging.getLogger(__name__)

# Operator keys (type the letter, then Enter) during a trial.
STOP_KEYS = {
    "s": "operator_success",      # task visibly completed -> marks time to completion
    "f": "operator_failure",      # gave up / clearly failed
    "x": "operator_intervention", # safety stop or hands-on intervention
    "": "operator_stop",
}


class OperatorInput:
    """Non-blocking line input from the terminal (no X server / keyboard hooks needed)."""

    def __init__(self, enabled: bool):
        self.enabled = enabled and sys.stdin.isatty()

    def poll(self) -> str | None:
        if not self.enabled:
            return None
        r, _, _ = select.select([sys.stdin], [], [], 0)
        if not r:
            return None
        return sys.stdin.readline().strip().lower()[:1]

    def drain(self) -> None:
        while self.enabled and select.select([sys.stdin], [], [], 0)[0]:
            sys.stdin.readline()


@dataclass
class TrialResult:
    ticks: list[TickRecord] = field(default_factory=list)
    stop_reason: str = "timeout"
    t_stop_s: float = math.nan
    t_start_wall: str = ""
    duration_s: float = math.nan
    t0_abs: float = math.nan      # perf_counter at trial start (to make inference times relative)


class BenchmarkStrategy(RolloutStrategy):
    def __init__(self, config, probe: Probe):
        super().__init__(config)
        self.probe = probe

    # LeRobot lifecycle -----------------------------------------------------------
    def setup(self, ctx) -> None:
        self._init_engine(ctx)  # starts the engine (RTC thread starts paused)
        self.probe.attach(self._engine, ctx.hardware.robot_wrapper.inner, ctx.runtime.cfg.device)

    def run(self, ctx) -> None:  # pragma: no cover - harness uses run_trial
        raise RuntimeError("BenchmarkStrategy is driven by the aiet_bench harness via run_trial()")

    def teardown(self, ctx) -> None:
        self._teardown_hardware(ctx.hardware, return_to_initial_position=ctx.runtime.cfg.return_to_initial_position)

    # Helpers -----------------------------------------------------------------------
    def warmup(self, ctx, n_inferences: int, timeout_s: float = 120.0) -> int:
        """Run real inferences on live observations *without sending actions*.

        Removes CUDA JIT / cuDNN autotune / torch.compile cost from trial 1 (C1 warm-up).
        Returns the number of inferences completed.
        """
        if n_inferences <= 0:
            return 0
        engine, robot = self._engine, ctx.hardware.robot_wrapper
        features = ctx.data.dataset_features
        self.reset_control_state()
        self.probe.begin_trial()
        engine.resume()
        t_end = time.perf_counter() + timeout_s
        seen = 0
        try:
            while time.perf_counter() < t_end and not ctx.runtime.shutdown_event.is_set():
                obs = robot.get_observation()
                obs_p = ctx.processors.robot_observation_processor(obs)
                engine.notify_observation(obs_p)
                if not self.probe.is_rtc:
                    engine.get_action(build_dataset_frame(features, obs_p, prefix=OBS_STR))
                    # chunking policies pop from their own queue; force a fresh forward each time
                    engine.reset()
                else:
                    time.sleep(0.02)
                n = len(self.probe.trial_inferences())
                if n >= n_inferences or engine.failed:
                    break
                if self.probe.is_rtc and n > seen:
                    # a full queue stops RTC from inferring; empty it to get the next one
                    seen = n
                    engine.reset()
        finally:
            engine.pause()
            n = len(self.probe.trial_inferences())
            self.reset_control_state()
        logger.info("Warm-up: %d inference(s) without actuation", n)
        return n

    def go_home(self, ctx, home: dict | None, duration_s: float = 3.0) -> bool:
        hw = ctx.hardware
        if home:
            saved = hw.initial_position
            hw.initial_position = {**saved, **home}
            try:
                return self.return_to_initial_position(hw, duration_s=duration_s)
            finally:
                hw.initial_position = saved
        return self.return_to_initial_position(hw, duration_s=duration_s)

    # Trial -------------------------------------------------------------------------
    def run_trial(self, ctx, timeout_s: float, operator: OperatorInput, video=None) -> TrialResult:
        engine = self._engine
        interp = self._interpolator
        robot = ctx.hardware.robot_wrapper
        cfg = ctx.runtime.cfg
        features = ctx.data.dataset_features
        ordered_keys = ctx.data.ordered_action_keys
        probe = self.probe
        period = 1.0 / (cfg.fps * interp.multiplier)

        self.reset_control_state()
        probe.begin_trial()
        operator.drain()
        res = TrialResult(t_start_wall=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        engine.resume()
        t0 = time.perf_counter()
        res.t0_abs = t0
        next_deadline = t0
        prev_start = None
        i = 0
        try:
            while True:
                ts = time.perf_counter()
                if ctx.runtime.shutdown_event.is_set():
                    res.stop_reason = "shutdown"
                    break
                if engine.failed:
                    res.stop_reason = "engine_failed"
                    break
                if ts - t0 >= timeout_s:
                    res.stop_reason = "timeout"
                    break
                key = operator.poll()
                if key is not None:
                    res.stop_reason = STOP_KEYS.get(key, "operator_stop")
                    break

                # span A — observation (motor read + latest camera frames)
                probe.begin_obs()
                ta0 = time.perf_counter()
                obs = robot.get_observation()
                ta1 = time.perf_counter()
                meta = probe.end_obs(ta0, ta1)

                obs_p = self._process_observation_and_notify(ctx.processors, obs)
                tp1 = time.perf_counter()

                # engine call (sync: spans B-D inline; RTC: queue pop)
                infer_ms = 0.0
                if interp.needs_new_action():
                    ti0 = time.perf_counter()
                    action_t = engine.get_action(build_dataset_frame(features, obs_p, prefix=OBS_STR))
                    ti1 = time.perf_counter()
                    infer_ms = (ti1 - ti0) * 1e3
                    if action_t is not None:
                        interp.add(action_t.cpu())
                chunk_id, qsize = probe.action_source()

                # span E — action processor + serial write
                act = interp.get()
                sent, send_ms, stale = 0, 0.0, NAN
                if act is not None:
                    if len(act) != len(ordered_keys):
                        raise ValueError(f"action length {len(act)} != action keys {len(ordered_keys)}")
                    action_dict = {k: act[j].item() for j, k in enumerate(ordered_keys)}
                    te0 = time.perf_counter()
                    robot.send_action(ctx.processors.robot_action_processor((action_dict, obs)))
                    te1 = time.perf_counter()
                    send_ms = (te1 - te0) * 1e3
                    stale = probe.note_sent(chunk_id, te1)
                    sent = 1

                if video is not None:
                    video.push(ts - t0, obs)
                engine.pump_query(obs_p)

                body_end = time.perf_counter()
                res.ticks.append(TickRecord(
                    tick=i, t=ts - t0,
                    observe_ms=(ta1 - ta0) * 1e3,
                    frame_age_ms=(ta1 - meta.frame_t) * 1e3 if meta.frame_known else NAN,
                    process_obs_ms=(tp1 - ta1) * 1e3,
                    infer_call_ms=infer_ms,
                    send_ms=send_ms,
                    body_ms=(body_end - ts) * 1e3,
                    period_ms=(ts - prev_start) * 1e3 if prev_start is not None else period * 1e3,
                    overrun=int(body_end - ts > period),
                    starved=int(act is None),
                    sent=sent,
                    chunk_id=chunk_id if sent else -1,
                    staleness_ms=stale,
                    queue_size=qsize,
                ))
                prev_start = ts
                i += 1

                next_deadline += period
                now = time.perf_counter()
                if now < next_deadline:
                    precise_sleep(next_deadline - now)
                else:
                    next_deadline = now  # overrun: re-anchor, never burst to catch up
        finally:
            engine.pause()
            res.t_stop_s = time.perf_counter() - t0
            res.duration_s = res.t_stop_s
        return res
