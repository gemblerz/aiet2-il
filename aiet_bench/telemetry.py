"""B1 telemetry: per-tick and per-inference traces, plus a GPU/CPU/energy sampler.

All timestamps are ``time.perf_counter()`` seconds (same clock LeRobot cameras use for
``latest_timestamp``), stored relative to the trial start when written to disk.
"""

from __future__ import annotations

import csv
import logging
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

logger = logging.getLogger(__name__)

NAN = float("nan")


@dataclass
class TickRecord:
    tick: int
    t: float                 # tick start (s, trial-relative)
    observe_ms: float        # span A
    frame_age_ms: float      # oldest camera frame age at end of span A
    process_obs_ms: float    # robot observation processor + engine notify
    infer_call_ms: float     # engine.get_action on the control thread (sync: B-D; rtc: queue pop)
    send_ms: float           # span E
    body_ms: float           # whole tick body before pacing sleep
    period_ms: float         # start-to-start
    overrun: int             # body exceeded the tick period
    starved: int             # no action available this tick
    sent: int
    chunk_id: int            # inference that produced the command (-1 if none)
    staleness_ms: float      # command write - oldest frame capture of the producing obs
    queue_size: int          # RTC queue depth after the pop (-1 for sync)


@dataclass
class InferenceRecord:
    id: int
    thread: str
    t_start: float           # preprocess start (s, trial-relative)
    preprocess_ms: float     # span B
    forward_ms: float        # span C
    postprocess_ms: float    # span D
    inference_ms: float      # B + C + D wall time (pre start -> post end)
    obs_t0: float            # observation read start of the producing obs
    obs_frame_t: float       # capture time of its oldest camera frame
    requested_delay: int     # RTC inference_delay passed to the policy (-1 sync)
    measured_delay: int      # RTC: ceil(latency * fps) handed to queue.merge (-1 sync)
    merged: int              # RTC: chunk merged into queue (sync: 1)
    t_commit: float          # RTC: merge time; sync: postprocess end
    first_cmd_t: float       # first command from this inference written
    sensor_to_command_ms: float


def write_csv(path: Path, rows: list, cls) -> None:
    names = [f.name for f in fields(cls)]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=names)
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r) if not isinstance(r, dict) else r)


def read_csv(path: Path) -> list[dict]:
    out = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            conv = {}
            for k, v in row.items():
                try:
                    conv[k] = float(v)
                except (TypeError, ValueError):
                    conv[k] = v
            out.append(conv)
    return out


# ---------------------------------------------------------------------------------------
# Resource sampler
# ---------------------------------------------------------------------------------------


def _torch_device_uuid(device_index: int) -> str | None:
    try:
        import torch

        uuid = getattr(torch.cuda.get_device_properties(device_index), "uuid", None)
        if uuid is None:
            return None
        s = str(uuid)
        return s if s.startswith("GPU-") else f"GPU-{s}"
    except Exception:
        return None


class ResourceSampler:
    """Samples GPU utilization/power/memory/temperature and CPU load at ~10 Hz.

    Backends, in order: NVML (``pip install nvidia-ml-py``; also gives the hardware
    energy counter), ``nvidia-smi -lms`` subprocess (energy integrated from power),
    CPU-only. The backend in use is written to every record as the energy boundary.
    """

    def __init__(self, device_index: int = 0, period_s: float = 0.1):
        self.period_s = period_s
        self.device_index = device_index
        self.uuid = _torch_device_uuid(device_index)
        self.backend = "none"
        self._nvml = None
        self._handle = None
        self._smi: subprocess.Popen | None = None
        self._samples: list[tuple] = []  # (t, util, power_w, mem_mib, temp_c, cpu_pct)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._energy_mj_start: float | None = None
        try:
            import psutil

            self._psutil = psutil
            psutil.cpu_percent(interval=None)
        except Exception:
            self._psutil = None
        self._init_backend()

    def _init_backend(self) -> None:
        try:
            import pynvml

            pynvml.nvmlInit()
            if self.uuid:
                self._handle = pynvml.nvmlDeviceGetHandleByUUID(self.uuid)
            else:
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            self._nvml = pynvml
            self.backend = "nvml"
            return
        except Exception as e:
            logger.info("NVML unavailable (%s); trying nvidia-smi", e)
        if shutil.which("nvidia-smi"):
            self.backend = "nvidia-smi"

    @property
    def energy_boundary(self) -> str:
        return {"nvml": "gpu_board_nvml_counter", "nvidia-smi": "gpu_board_power_integrated"}.get(
            self.backend, "unmeasured"
        )

    def device_info(self) -> dict:
        info = {"backend": self.backend, "uuid": self.uuid}
        if self.backend == "nvml":
            n = self._nvml
            try:
                name = n.nvmlDeviceGetName(self._handle)
                info["name"] = name.decode() if isinstance(name, bytes) else name
                info["power_limit_w"] = n.nvmlDeviceGetPowerManagementLimit(self._handle) / 1000.0
            except Exception:
                pass
        return info

    # -- lifecycle -------------------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        if self.backend == "nvidia-smi":
            cmd = [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,power.draw,memory.used,temperature.gpu",
                "--format=csv,noheader,nounits",
                f"-lms={int(self.period_s * 1000)}",
            ]
            cmd.append(f"--id={self.uuid}" if self.uuid else f"--id={self.device_index}")
            self._smi = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            self._thread = threading.Thread(target=self._smi_loop, daemon=True, name="aiet-smi")
        else:
            self._thread = threading.Thread(target=self._poll_loop, daemon=True, name="aiet-res")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._smi is not None:
            self._smi.terminate()
            try:
                self._smi.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._smi.kill()
            self._smi = None
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

    def _cpu(self) -> float:
        return self._psutil.cpu_percent(interval=None) if self._psutil else NAN

    def _poll_loop(self) -> None:
        n, h = self._nvml, self._handle
        while not self._stop.is_set():
            t = time.perf_counter()
            util = power = mem = temp = NAN
            if n is not None:
                try:
                    util = float(n.nvmlDeviceGetUtilizationRates(h).gpu)
                    power = n.nvmlDeviceGetPowerUsage(h) / 1000.0
                    mem = n.nvmlDeviceGetMemoryInfo(h).used / 2**20
                    temp = float(n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU))
                except Exception:
                    pass
            with self._lock:
                self._samples.append((t, util, power, mem, temp, self._cpu()))
            self._stop.wait(self.period_s)

    def _smi_loop(self) -> None:
        assert self._smi is not None and self._smi.stdout is not None
        for line in self._smi.stdout:
            if self._stop.is_set():
                break
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 4:
                continue
            vals = []
            for p in parts:
                try:
                    vals.append(float(p))
                except ValueError:
                    vals.append(NAN)
            with self._lock:
                self._samples.append((time.perf_counter(), *vals, self._cpu()))

    def idle_baseline(self, seconds: float = 3.0) -> float | None:
        """Mean GPU board power over a quiet window (call with the policy loaded, before warm-up)."""
        t0 = self.begin_window()
        time.sleep(seconds)
        win, energy = self.end_window(t0)
        if energy is not None and seconds > 0:
            return energy / (time.perf_counter() - t0)
        pw = [s[2] for s in win if s[2] == s[2]]
        return sum(pw) / len(pw) if pw else None

    # -- per-trial windows -----------------------------------------------------------
    def begin_window(self) -> float:
        t = time.perf_counter()
        self._energy_mj_start = self._energy_counter_mj()
        return t

    def _energy_counter_mj(self) -> float | None:
        if self.backend != "nvml":
            return None
        try:
            return float(self._nvml.nvmlDeviceGetTotalEnergyConsumption(self._handle))
        except Exception:
            return None

    def end_window(self, t_start: float) -> tuple[list[tuple], float | None]:
        """Return (samples in window, energy_J or None)."""
        t_end = time.perf_counter()
        with self._lock:
            win = [s for s in self._samples if t_start <= s[0] <= t_end]
            # keep memory bounded across long sessions
            self._samples = [s for s in self._samples if s[0] > t_end - 5.0]
        energy = None
        e1 = self._energy_counter_mj()
        if self._energy_mj_start is not None and e1 is not None:
            energy = (e1 - self._energy_mj_start) / 1000.0
        elif len(win) >= 2:
            pts = [(s[0], s[2]) for s in win if s[2] == s[2]]  # drop NaN
            if len(pts) >= 2:
                energy = sum((t1 - t0) * (p0 + p1) / 2 for (t0, p0), (t1, p1) in zip(pts, pts[1:], strict=False))
        return win, energy
