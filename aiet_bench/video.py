"""Per-trial video capture (B3: mandatory — substrate for scoring and failure annotation).

Frames come from the observation dict the policy saw, so the video shows exactly the
policy's input. Encoding runs on a background thread; if it falls behind, frames are
dropped (and counted) rather than stalling the control loop. The overlay shows only
trial-relative time, never the config, so videos can be scored blind.
"""

from __future__ import annotations

import logging
import queue
import threading
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class VideoRecorder:
    def __init__(self, out_dir: Path, camera_keys: list[str], fps: float, max_queue: int = 240):
        self.out_dir = out_dir
        self.camera_keys = camera_keys
        self.fps = fps
        self._q: queue.Queue = queue.Queue(maxsize=max_queue)
        self._writers: dict[str, cv2.VideoWriter] = {}
        self.frames_written = 0
        self.frames_dropped = 0
        self._thread = threading.Thread(target=self._loop, daemon=True, name="aiet-video")
        self._thread.start()

    def push(self, t_rel: float, obs: dict) -> None:
        frames = {k: obs[k] for k in self.camera_keys if isinstance(obs.get(k), np.ndarray)}
        if not frames:
            return
        try:
            self._q.put_nowait((t_rel, frames))
        except queue.Full:
            self.frames_dropped += 1

    def _writer(self, key: str, frame: np.ndarray) -> cv2.VideoWriter:
        w = self._writers.get(key)
        if w is None:
            h, wd = frame.shape[:2]
            path = self.out_dir / f"video_{key}.mp4"
            w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (wd, h))
            self._writers[key] = w
        return w

    def _loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                break
            t_rel, frames = item
            for key, rgb in frames.items():
                img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if rgb.ndim == 3 and rgb.shape[2] == 3 else rgb
                img = np.ascontiguousarray(img)
                cv2.putText(img, f"t={t_rel:6.2f}s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                self._writer(key, img).write(img)
            self.frames_written += 1

    def close(self) -> dict:
        self._q.put(None)
        self._thread.join(timeout=30)
        for w in self._writers.values():
            w.release()
        return {
            "files": {k: f"video_{k}.mp4" for k in self._writers},
            "frames_written": self.frames_written,
            "frames_dropped": self.frames_dropped,
            "fps": self.fps,
        }
