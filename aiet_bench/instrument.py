"""Non-invasive instrumentation of LeRobot's rollout engine (B1 spans B, C, D + provenance
of every executed command).

Nothing in LeRobot is edited. After ``strategy._init_engine`` has started the engine,
``Probe.attach`` replaces a few *instance* attributes:

- ``engine._preprocessor`` / ``engine._postprocessor``  -> timed proxies   (spans B, D)
- ``policy.predict_action_chunk`` / ``policy._get_action_chunk`` -> timed (span C).
  Both are wrapped because SmolVLA's ``select_action`` calls ``_get_action_chunk``
  directly; a per-thread depth counter makes nested calls count once.
- ``engine.notify_observation`` -> remembers which observation read produced each
  processed observation (for staleness).
- RTC only: ``engine._obs_holder`` -> dict subclass that notes which observation the
  background thread took; ``engine._action_queue.{merge,get_with_task,clear}`` -> keep a
  shadow list labelling every queued action with the inference that produced it.
- each camera's ``read_latest`` / ``async_read`` -> records the frame's capture time.

Lock order (no deadlock): ``engine._obs_lock -> Probe._qlock -> ActionQueue.lock``.
The main thread never holds ``_qlock`` while taking ``_obs_lock``.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass

from .telemetry import NAN, InferenceRecord

logger = logging.getLogger(__name__)

FORWARD_METHODS = ("predict_action_chunk", "_get_action_chunk")


@dataclass
class ObsMeta:
    t0: float          # observation read start (span A start)
    t1: float          # observation read end
    frame_t: float     # capture time of the oldest camera frame (t0 if unknown)
    frame_known: bool


class _TimedPipeline:
    """Callable proxy that reports the wall time of each call, forwards everything else."""

    def __init__(self, inner, callback):
        self.__dict__["_inner"] = inner
        self.__dict__["_callback"] = callback

    def __call__(self, *args, **kwargs):
        t0 = time.perf_counter()
        out = self._inner(*args, **kwargs)
        self._callback(t0, time.perf_counter())
        return out

    def __getattr__(self, name):
        return getattr(self.__dict__["_inner"], name)

    def __setattr__(self, name, value):
        setattr(self.__dict__["_inner"], name, value)


class _ObsHolder(dict):
    """RTC observation holder that tells the probe which observation was taken."""

    def __init__(self, src: dict, probe: Probe):
        super().__init__(src)
        self._probe = probe

    def get(self, key, default=None):
        value = super().get(key, default)
        if key == "obs" and value is not None:
            self._probe._note_taken(value)
        return value


class Probe:
    def __init__(self, cuda_sync: bool = True):
        self.cuda_sync = cuda_sync
        self._device = None
        self._torch = None
        self.is_rtc = False
        self._main_thread = threading.current_thread()
        self._tl = threading.local()
        self._qlock = threading.Lock()
        self._nlock = threading.Lock()
        self._notified: OrderedDict[int, ObsMeta] = OrderedDict()
        self._frame_ts: dict[str, float | None] = {}
        self._shadow: list[int] = []
        self._last_pop_chunk = -1
        self._last_qsize = -1
        self._last_sync_chunk = -1
        self._next_id = 0
        self._by_id: dict[int, InferenceRecord] = {}
        self.inferences: list[InferenceRecord] = []
        self.current_obs: ObsMeta | None = None
        self._t_begin = 0.0
        self.attached: dict[str, bool] = {}

    # ------------------------------------------------------------------ attach
    def attach(self, engine, robot, device: str | None) -> None:
        import torch

        self._torch = torch
        if device and str(device).startswith("cuda") and torch.cuda.is_available():
            self._device = torch.device(device)
        else:
            self.cuda_sync = False

        from lerobot.rollout.inference.rtc import RTCInferenceEngine

        self.is_rtc = isinstance(engine, RTCInferenceEngine)
        engine._preprocessor = _TimedPipeline(engine._preprocessor, self._on_pre)
        engine._postprocessor = _TimedPipeline(engine._postprocessor, self._on_post)
        self.attached["pre_post"] = True

        policy = engine._policy
        n = 0
        for name in FORWARD_METHODS:
            orig = getattr(policy, name, None)
            if callable(orig):
                setattr(policy, name, self._make_forward(orig))
                n += 1
        self.attached["forward"] = n > 0
        if n == 0:
            logger.warning("No forward method found on %s: span C will be missing", type(policy).__name__)

        orig_notify = engine.notify_observation

        def notify(obs):
            meta = self.current_obs
            if meta is not None:
                with self._nlock:
                    self._notified[id(obs)] = meta
                    while len(self._notified) > 64:
                        self._notified.popitem(last=False)
            orig_notify(obs)

        engine.notify_observation = notify

        if self.is_rtc:
            engine._obs_holder = _ObsHolder(engine._obs_holder, self)
            self._attach_queue(engine._action_queue)
        self.attached["rtc_queue"] = self.is_rtc

        n_cam = 0
        for name, cam in (getattr(robot, "cameras", None) or {}).items():
            for meth in ("read_latest", "async_read"):
                if callable(getattr(cam, meth, None)):
                    setattr(cam, meth, self._make_camera_reader(name, cam, getattr(cam, meth)))
            n_cam += 1
        self.attached["cameras"] = n_cam

    def _make_forward(self, orig):
        def timed(*args, **kwargs):
            tl = self._tl
            if getattr(tl, "fdepth", 0) > 0:
                return orig(*args, **kwargs)
            tl.fdepth = 1
            try:
                if self.cuda_sync:
                    self._torch.cuda.synchronize(self._device)
                t0 = time.perf_counter()
                out = orig(*args, **kwargs)
                if self.cuda_sync:
                    self._torch.cuda.synchronize(self._device)
                t1 = time.perf_counter()
            finally:
                tl.fdepth = 0
            rec = getattr(tl, "rec", None)
            if rec is not None:
                rec.forward_ms = (t1 - t0) * 1e3
                delay = kwargs.get("inference_delay")
                rec.requested_delay = int(delay) if delay is not None else -1
            return out

        return timed

    def _make_camera_reader(self, name, cam, orig):
        def read(*args, **kwargs):
            frame = orig(*args, **kwargs)
            ts = None
            lock = getattr(cam, "frame_lock", None)
            if lock is not None:
                with lock:
                    # Exact only if no newer frame landed since the read; otherwise unknown.
                    if getattr(cam, "latest_frame", None) is frame:
                        ts = getattr(cam, "latest_timestamp", None)
            self._frame_ts[name] = ts
            return frame

        return read

    def _attach_queue(self, queue) -> None:
        orig_merge, orig_get, orig_clear = queue.merge, queue.get_with_task, queue.clear

        def merge(original_actions, processed_actions, real_delay, action_index_before_inference=None, *,
                  task=None):
            rec = getattr(self._tl, "rec", None)
            cid = rec.id if rec is not None else -1
            with self._qlock:
                li_before = queue.last_index
                old = self._shadow
                orig_merge(original_actions, processed_actions, real_delay, action_index_before_inference,
                           task=task)
                n_q = 0 if queue.queue is None else len(queue.queue)
                if queue.cfg.enabled:
                    shadow = [cid] * n_q
                else:
                    shadow = old[li_before:] + [cid] * len(processed_actions)
                if len(shadow) != n_q:  # defensive: never mislabel silently
                    logger.debug("shadow/queue length mismatch (%d vs %d)", len(shadow), n_q)
                    shadow = (shadow + [cid] * n_q)[:n_q]
                self._shadow = shadow
            if rec is not None:
                rec.merged = 1
                rec.t_commit = time.perf_counter()
                rec.measured_delay = int(real_delay)
            self._tl.rec = None

        def get_with_task():
            with self._qlock:
                idx = queue.last_index
                out = orig_get()
                if out is not None:
                    self._last_pop_chunk = self._shadow[idx] if idx < len(self._shadow) else -1
                    self._last_qsize = max(0, len(self._shadow) - idx - 1)
                else:
                    self._last_qsize = 0
            return out

        def clear():
            with self._qlock:
                orig_clear()
                self._shadow = []

        queue.merge, queue.get_with_task, queue.clear = merge, get_with_task, clear

    # ------------------------------------------------------------- callbacks
    def _note_taken(self, obs) -> None:
        with self._nlock:
            self._tl.taken = self._notified.get(id(obs))

    def _on_pre(self, t0: float, t1: float) -> None:
        if threading.current_thread() is self._main_thread:
            meta = self.current_obs
        else:
            meta = getattr(self._tl, "taken", None)
        self._tl.rec = InferenceRecord(
            id=-1, thread=threading.current_thread().name, t_start=t0,
            preprocess_ms=(t1 - t0) * 1e3, forward_ms=NAN, postprocess_ms=NAN, inference_ms=NAN,
            obs_t0=meta.t0 if meta else NAN, obs_frame_t=meta.frame_t if meta else NAN,
            requested_delay=-1, measured_delay=-1, merged=0, t_commit=NAN, first_cmd_t=NAN,
            sensor_to_command_ms=NAN,
        )

    def _on_post(self, t0: float, t1: float) -> None:
        rec = getattr(self._tl, "rec", None)
        if rec is None:
            return
        rec.postprocess_ms = (t1 - t0) * 1e3
        rec.inference_ms = (t1 - rec.t_start) * 1e3
        if math.isnan(rec.forward_ms):
            # Sync chunking policy popped a queued action: no real inference happened.
            self._tl.rec = None
            return
        with self._qlock:
            rec.id = self._next_id
            self._next_id += 1
            self._by_id[rec.id] = rec
            self.inferences.append(rec)
        if not self.is_rtc:
            rec.merged = 1
            rec.t_commit = t1
            self._last_sync_chunk = rec.id
            self._tl.rec = None
        # RTC: keep tl.rec; the merge wrapper (same thread, right after) completes it.

    # ----------------------------------------------------------- loop-facing API
    def begin_obs(self) -> None:
        self._frame_ts.clear()

    def end_obs(self, t0: float, t1: float) -> ObsMeta:
        ts = list(self._frame_ts.values())
        known = bool(ts) and all(t is not None for t in ts)
        frame_t = min(ts) if known else t0
        meta = ObsMeta(t0=t0, t1=t1, frame_t=frame_t, frame_known=known)
        self.current_obs = meta
        return meta

    def action_source(self) -> tuple[int, int]:
        """(chunk id of the action just obtained, queue depth after the pop)."""
        if self.is_rtc:
            return self._last_pop_chunk, self._last_qsize
        return self._last_sync_chunk, -1

    def note_sent(self, chunk_id: int, t_sent: float) -> float:
        """Mark a command write; returns its staleness in ms (NaN if unknown)."""
        rec = self._by_id.get(chunk_id)
        if rec is None:
            return NAN
        if math.isnan(rec.first_cmd_t):
            rec.first_cmd_t = t_sent
            if not math.isnan(rec.obs_t0):
                rec.sensor_to_command_ms = (t_sent - rec.obs_t0) * 1e3
        return (t_sent - rec.obs_frame_t) * 1e3 if not math.isnan(rec.obs_frame_t) else NAN

    def begin_trial(self) -> None:
        with self._qlock:
            self.inferences = []
            self._by_id = {}
            self._last_pop_chunk = -1
            self._last_sync_chunk = -1
        self._t_begin = time.perf_counter()

    def trial_inferences(self) -> list[InferenceRecord]:
        with self._qlock:
            return [r for r in self.inferences if r.t_start >= self._t_begin]
