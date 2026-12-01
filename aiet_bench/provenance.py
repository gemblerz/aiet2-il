"""B4 provenance: everything needed to reconstruct (or explain) a session."""

from __future__ import annotations

import importlib.metadata as md
import json
import logging
import os
import platform
import subprocess
import time
from pathlib import Path

from .config import file_digest

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
DIGEST_CACHE = REPO_ROOT / "artifacts" / "bench" / ".digest_cache.json"

# Irreducible / uncontrolled non-determinism sources to record (F1 sets tolerances).
KNOWN_NONDETERMINISM = [
    "flow-matching / diffusion noise sampling (torch seed set per trial, CUDA kernels may still differ)",
    "cuDNN / cuBLAS non-deterministic kernels (torch.backends.cudnn.deterministic not forced)",
    "RTC background-thread timing: chunk merge points depend on measured latency",
    "camera frame phase relative to the control tick",
    "USB-serial read/write timing and Feetech retry behaviour",
    "human scene reset within the bundle tolerance",
]


def _run(cmd: list[str], cwd: Path | None = None) -> str | None:
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except Exception:
        return None


def git_state(path: Path) -> dict:
    return {
        "path": str(path),
        "commit": _run(["git", "rev-parse", "HEAD"], path),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], path),
        "dirty": bool(_run(["git", "status", "--porcelain", "--untracked-files=no"], path)),
    }


def package_lock() -> tuple[str, str]:
    """(lockfile text, digest) of every installed distribution in this interpreter."""
    lines = sorted({f"{d.metadata['Name']}=={d.version}" for d in md.distributions() if d.metadata["Name"]})
    text = "\n".join(lines) + "\n"
    import hashlib

    return text, "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def gpu_state(device: str | None) -> dict:
    info: dict = {}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_runtime"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version()
        if torch.cuda.is_available():
            idx = (torch.device(device).index or 0) if device and device.startswith("cuda") else 0
            p = torch.cuda.get_device_properties(idx)
            info.update({
                "device_index": idx,
                "device_name": p.name,
                "device_uuid": str(getattr(p, "uuid", "")),
                "total_memory_mib": p.total_memory // 2**20,
                "compute_capability": f"{p.major}.{p.minor}",
                "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            })
    except Exception as e:
        info["error"] = str(e)
    smi = _run(["nvidia-smi", "--query-gpu=name,driver_version,power.limit,clocks.max.sm,pci.bus_id",
                "--format=csv,noheader"])
    if smi:
        info["nvidia_smi"] = smi.splitlines()
    return info


def _load_cache() -> dict:
    try:
        return json.loads(DIGEST_CACHE.read_text())
    except Exception:
        return {}


def checkpoint_digest(path: str) -> dict:
    """Digest every file in a pretrained_model dir. Cached on (size, mtime) — multi-GB."""
    p = Path(path)
    if not p.exists():
        return {"path": path, "exists": False, "note": "not a local path (hub id?)"}
    files = sorted(f for f in (p.rglob("*") if p.is_dir() else [p]) if f.is_file())
    cache = _load_cache()
    out = {}
    dirty = False
    for f in files:
        st = f.stat()
        key = f"{f.resolve()}|{st.st_size}|{int(st.st_mtime)}"
        if key not in cache:
            t0 = time.time()
            cache[key] = file_digest(f)
            dirty = True
            if time.time() - t0 > 2:
                logger.info("hashed %s (%.0f MB)", f.name, st.st_size / 2**20)
        out[str(f.relative_to(p) if p.is_dir() else f.name)] = cache[key]
    if dirty:
        DIGEST_CACHE.parent.mkdir(parents=True, exist_ok=True)
        DIGEST_CACHE.write_text(json.dumps(cache, indent=0))
    import hashlib

    agg = hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()
    return {"path": str(p), "exists": True, "digest": "sha256:" + agg, "files": out}


def calibration_state(robot_type: str, robot_id: str) -> dict:
    try:
        from lerobot.utils.constants import HF_LEROBOT_CALIBRATION

        base = Path(HF_LEROBOT_CALIBRATION)
    except Exception:
        base = Path.home() / ".cache/huggingface/lerobot/calibration"
    # SO-101 follower calibration lives under robots/so_follower or robots/<type>
    candidates = list(base.glob(f"robots/*/{robot_id}.json"))
    if not candidates:
        return {"robot_id": robot_id, "found": False, "searched": str(base / "robots")}
    f = candidates[0]
    st = f.stat()
    return {
        "robot_id": robot_id,
        "found": True,
        "path": str(f),
        "digest": file_digest(f),
        "modified": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(st.st_mtime)),
        "content": json.loads(f.read_text()),
    }


def latest_fingerprint(fp_dir: str | None) -> dict | None:
    if not fp_dir:
        return None
    files = sorted(f for f in Path(fp_dir).glob("fingerprint-*.json") if not f.name.endswith("-mock.json"))
    if not files:
        return {"dir": fp_dir, "found": False}
    f = files[-1]
    return {"found": True, "path": str(f), "digest": file_digest(f)}


def capture(
    device: str | None, policy_path: str, robot_type: str, robot_id: str, fp_dir: str | None
) -> tuple[dict, str]:
    """Return (provenance block, package lockfile text)."""
    lock_text, lock_digest = package_lock()
    try:
        import lerobot

        lerobot_repo = Path(lerobot.__file__).resolve().parents[2]
    except Exception:
        lerobot_repo = None
    return {
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
        },
        "git": {
            "aiet2_il": git_state(REPO_ROOT),
            "lerobot": git_state(lerobot_repo) if lerobot_repo else None,
        },
        "packages_lock_digest": lock_digest,
        "gpu": gpu_state(device),
        "checkpoint": checkpoint_digest(policy_path),
        "calibration": calibration_state(robot_type, robot_id),
        "embodiment_fingerprint": latest_fingerprint(fp_dir),
        "known_nondeterminism": KNOWN_NONDETERMINISM,
    }, lock_text
