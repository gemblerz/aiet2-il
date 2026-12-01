"""Mock SO-101 follower for harness self-tests without hardware (B1 self-test).

Mirrors what the harness touches on the real ``so101_follower``:

- the same six ``<motor>.pos`` features (degrees; gripper 0-100);
- cameras running a background capture thread at ``cam_fps`` that store
  ``latest_frame`` / ``latest_timestamp`` under ``frame_lock`` (the OpenCVCamera layout),
  so frame-age and staleness measurement is exercised exactly as on hardware;
- serial-like delays on read and write, and first-order servo lag toward the goal, so
  the D5 fingerprint procedure returns non-trivial numbers.

Select with ``--mock`` on ``python -m aiet_bench run|fingerprint``. Timing numbers from a
mock session are **not** benchmark results; they only prove the instrument works.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from lerobot.robots import Robot, RobotConfig

MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


@RobotConfig.register_subclass("aiet_mock_so101")
@dataclass
class MockSO101Config(RobotConfig):
    camera_names: list[str] = field(default_factory=list)
    camera_shapes: dict[str, list[int]] = field(default_factory=dict)  # name -> [height, width]
    cam_fps: float = 30.0
    read_latency_s: float = 0.003   # Feetech sync_read of 6 motors is a few ms
    write_latency_s: float = 0.001
    servo_tau_s: float = 0.06       # first-order lag time constant
    deadband_deg: float = 0.3       # emulates backlash/deadband: goal error below this is not corrected
    noise_deg: float = 0.05


class _MockCamera:
    def __init__(self, name: str, height: int, width: int, fps: float):
        self.name, self.height, self.width, self.fps = name, height, width, fps
        self.frame_lock = threading.Lock()
        self.latest_frame: np.ndarray | None = None
        self.latest_timestamp: float | None = None
        self._stop = threading.Event()
        self.thread: threading.Thread | None = None
        yy, xx = np.mgrid[0:height, 0:width]
        self._base = np.stack([(xx * 255 // max(1, width - 1)), (yy * 255 // max(1, height - 1)),
                               np.full_like(xx, 64)], axis=-1).astype(np.uint8)

    def connect(self):
        self._stop.clear()
        self.thread = threading.Thread(target=self._loop, daemon=True, name=f"mockcam-{self.name}")
        self.thread.start()
        t_end = time.perf_counter() + 2.0
        while self.latest_frame is None and time.perf_counter() < t_end:
            time.sleep(0.005)

    def _loop(self):
        period = 1.0 / self.fps
        k = 0
        while not self._stop.is_set():
            t = time.perf_counter()
            img = self._base.copy()
            x = int((math.sin(t) * 0.4 + 0.5) * (self.width - 40))
            img[self.height // 2 - 20:self.height // 2 + 20, x:x + 40] = (255, 0, 0)
            with self.frame_lock:
                self.latest_frame = img
                self.latest_timestamp = t
            k += 1
            self._stop.wait(max(0.0, period - (time.perf_counter() - t)))

    def read_latest(self, max_age_ms: int = 500) -> np.ndarray:
        with self.frame_lock:
            frame, ts = self.latest_frame, self.latest_timestamp
        if frame is None or ts is None:
            raise RuntimeError(f"{self.name} has not captured any frames yet.")
        if (time.perf_counter() - ts) * 1e3 > max_age_ms:
            raise TimeoutError(f"{self.name} latest frame is too old")
        return frame

    def disconnect(self):
        self._stop.set()
        if self.thread is not None:
            self.thread.join(timeout=1)
            self.thread = None


class MockSO101(Robot):
    config_class = MockSO101Config
    name = "aiet_mock_so101"

    def __init__(self, config: MockSO101Config):
        if config.calibration_dir is None:
            # Robot.__init__ mkdirs a calibration dir; keep the mock out of the real HF cache.
            import tempfile
            from pathlib import Path

            config.calibration_dir = Path(tempfile.gettempdir()) / "aiet_mock_so101_calibration"
        super().__init__(config)
        self.config = config
        self._connected = False
        self.cameras = {
            n: _MockCamera(n, *config.camera_shapes.get(n, [480, 640]), fps=config.cam_fps)
            for n in config.camera_names
        }
        self._pos = {m: 0.0 for m in MOTORS}
        self._pos["gripper"] = 10.0
        self._goal = dict(self._pos)
        self._t_last = time.perf_counter()
        self._rng = np.random.default_rng(0)
        self._lock = threading.Lock()

    @cached_property
    def observation_features(self) -> dict:
        feats: dict = {f"{m}.pos": float for m in MOTORS}
        for n, cam in self.cameras.items():
            feats[n] = (cam.height, cam.width, 3)
        return feats

    @cached_property
    def action_features(self) -> dict:
        return {f"{m}.pos": float for m in MOTORS}

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self, calibrate: bool = True) -> None:
        for cam in self.cameras.values():
            cam.connect()
        self._connected = True

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def _integrate(self) -> None:
        now = time.perf_counter()
        dt = now - self._t_last
        self._t_last = now
        decay = math.exp(-dt / self.config.servo_tau_s)
        db = self.config.deadband_deg
        for m in MOTORS:
            err = self._goal[m] - self._pos[m]
            if abs(err) <= db:
                continue  # inside the deadband: the servo does not correct
            # exponential approach, but the servo stops at the deadband edge (direction-dependent
            # resting point -> measurable backlash of ~2 x deadband)
            new_err = err * decay
            if abs(new_err) < db:
                new_err = math.copysign(db, err)
            self._pos[m] = self._goal[m] - new_err

    def get_observation(self) -> dict:
        time.sleep(self.config.read_latency_s)
        with self._lock:
            self._integrate()
            obs = {f"{m}.pos": self._pos[m] + float(self._rng.normal(0, self.config.noise_deg)) for m in MOTORS}
        for n, cam in self.cameras.items():
            obs[n] = cam.read_latest()
        return obs

    def send_action(self, action: dict) -> dict:
        time.sleep(self.config.write_latency_s)
        with self._lock:
            self._integrate()
            for k, v in action.items():
                m = k.removesuffix(".pos")
                if m in self._goal:
                    self._goal[m] = float(v)
        return action

    def disconnect(self) -> None:
        for cam in self.cameras.values():
            cam.disconnect()
        self._connected = False
