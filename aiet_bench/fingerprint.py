"""D5 (subset): embodiment fingerprint from the arm's own encoders — no policy, no fixture.

Procedures (ISO 9283-style, small motions around a *center pose* = the pose the arm is
in when the command starts, or the site profile's ``home_pose``):

1. pose repeatability / accuracy: from a random +/- offset, return to center N times;
   per joint: max |settled - mean| and |mean - commanded|.
2. backlash: approach center from +A and from -A on one joint at a time;
   |mean(+ approach) - mean(- approach)|.
3. tracking + jitter: per joint, sinusoid of amplitude A, period T, repeated K times at the
   control rate; RMS(commanded - read), lag by cross-correlation, and mean over timesteps
   of the across-repeat std of the read trajectory.
4. control latency: per joint, a step of +S; time from command write to the first read
   that moved more than a threshold. Includes one read latency (span E -> F).

Limits stated in every output: positions come from the servo encoders, so link compliance,
gear backlash after the encoder and end-effector error are invisible. Pose accuracy is
"encoder-referenced". External measurement (dial indicator, vision fixture) and grasp
reliability / hand-eye residual are later iterations.
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path

import numpy as np

from . import FINGERPRINT_SCHEMA, __version__
from .config import LoadedDoc
from .provenance import calibration_state

logger = logging.getLogger(__name__)

DEFAULT_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")
MAX_AMPLITUDE_DEG = 15.0


def make_robot(site: dict, mock: bool):
    emb = site["embodiment"]
    if mock:
        from .mock_robot import MockSO101, MockSO101Config

        return MockSO101(MockSO101Config(id=emb.get("robot_id", "mock")))
    from lerobot.robots import make_robot_from_config
    from lerobot.robots.so_follower import SO101FollowerConfig

    return make_robot_from_config(SO101FollowerConfig(port=emb["port"], id=emb["robot_id"], cameras={}))


def _read(robot, joints) -> np.ndarray:
    obs = robot.get_observation()
    return np.array([obs[f"{j}.pos"] for j in joints], dtype=float)


def _send(robot, joints, target: np.ndarray, hold: dict) -> None:
    robot.send_action({**hold, **{f"{j}.pos": float(v) for j, v in zip(joints, target, strict=True)}})


def _move(robot, joints, start, target, hold, duration_s, hz=50.0):
    steps = max(1, int(duration_s * hz))
    for k in range(1, steps + 1):
        _send(robot, joints, start + (target - start) * k / steps, hold)
        time.sleep(1.0 / hz)


def _settle(robot, joints, settle_s) -> np.ndarray:
    time.sleep(settle_s)
    return np.mean([_read(robot, joints) for _ in range(5)], axis=0)


def run_fingerprint(site_path: str, mock: bool, joints: list[str], amplitude: float, repeats: int,
                    move_s: float, settle_s: float, sweep_period_s: float, sweep_repeats: int,
                    step_deg: float, rate_hz: float, out_dir: str | None, yes: bool) -> Path:
    if amplitude > MAX_AMPLITUDE_DEG:
        raise SystemExit(f"amplitude {amplitude} deg exceeds the safety cap of {MAX_AMPLITUDE_DEG} deg")
    site = LoadedDoc.load(site_path)
    emb = site.data["embodiment"]
    rng = np.random.default_rng(0)
    joints = list(joints)

    print(f"D5 fingerprint on {'MOCK ' if mock else ''}{emb['robot_id']}: joints {joints}, "
          f"amplitude ±{amplitude}°, step {step_deg}°, repeats {repeats}.")
    print("The arm will make small motions around its CURRENT pose (or home_pose). Clear the workspace, "
          "keep the e-stop in reach, and place the arm mid-range so ±amplitude stays inside joint limits.")
    if not yes and input("Type 'go' to start: ").strip().lower() != "go":
        raise SystemExit("aborted")

    robot = make_robot(site.data, mock)
    robot.connect()
    t_start = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    try:
        obs0 = robot.get_observation()
        hold = {k: v for k, v in obs0.items() if k.endswith(".pos") and k[:-4] not in joints}
        home = emb.get("home_pose") or {}
        center = np.array([float(home.get(j, obs0[f"{j}.pos"])) for j in joints])
        cur = _read(robot, joints)
        _move(robot, joints, cur, center, hold, move_s * 2)
        _settle(robot, joints, settle_s)

        # 1. repeatability / accuracy -------------------------------------------------
        settled = []
        for _ in range(repeats):
            off = center + rng.choice([-1.0, 1.0], size=len(joints)) * amplitude
            _move(robot, joints, center, off, hold, move_s)
            _settle(robot, joints, settle_s / 2)
            _move(robot, joints, off, center, hold, move_s)
            settled.append(_settle(robot, joints, settle_s))
        settled = np.array(settled)
        mean = settled.mean(axis=0)
        repeat = np.abs(settled - mean).max(axis=0)
        accuracy = np.abs(mean - center)

        # 2. backlash -------------------------------------------------------------------
        backlash = np.zeros(len(joints))
        for ji in range(len(joints)):
            res = {+1: [], -1: []}
            for r in range(max(2, repeats // 2) * 2):
                sign = +1 if r % 2 == 0 else -1
                off = center.copy()
                off[ji] += sign * amplitude
                _move(robot, joints, center, off, hold, move_s)
                _settle(robot, joints, settle_s / 2)
                _move(robot, joints, off, center, hold, move_s)
                res[sign].append(_settle(robot, joints, settle_s)[ji])
            backlash[ji] = abs(np.mean(res[+1]) - np.mean(res[-1]))

        # 3. tracking + jitter --------------------------------------------------------------
        n = int(sweep_period_s * rate_hz)
        tt = np.arange(n) / rate_hz
        tracking_rmse, lag_ms, jitter = (np.zeros(len(joints)) for _ in range(3))
        for ji in range(len(joints)):
            reads = []
            cmd = amplitude * np.sin(2 * np.pi * tt / sweep_period_s)
            for _ in range(sweep_repeats):
                row = []
                t_next = time.perf_counter()
                for k in range(n):
                    tgt = center.copy()
                    tgt[ji] += cmd[k]
                    _send(robot, joints, tgt, hold)
                    row.append(_read(robot, joints)[ji] - center[ji])
                    t_next += 1.0 / rate_hz
                    time.sleep(max(0.0, t_next - time.perf_counter()))
                reads.append(row)
                _settle(robot, joints, settle_s / 2)
            reads = np.array(reads)
            tracking_rmse[ji] = float(np.sqrt(np.mean((reads - cmd) ** 2)))
            m = reads.mean(axis=0)
            xc = np.correlate(m - m.mean(), cmd - cmd.mean(), mode="full")
            lag = int(np.argmax(xc)) - (n - 1)
            lag_ms[ji] = 1e3 * max(lag, 0) / rate_hz
            jitter[ji] = float(reads.std(axis=0).mean())

        # 4. control latency ----------------------------------------------------------------
        latency = {}
        thresh = max(0.5, step_deg / 4)
        for ji, j in enumerate(joints):
            vals = []
            for _ in range(repeats):
                base = _settle(robot, joints, settle_s / 2)
                tgt = base.copy()
                tgt[ji] += step_deg
                _send(robot, joints, tgt, hold)
                t_cmd = time.perf_counter()
                t_onset = math.nan
                while time.perf_counter() - t_cmd < 1.0:
                    if abs(_read(robot, joints)[ji] - base[ji]) > thresh:
                        t_onset = time.perf_counter()
                        break
                vals.append((t_onset - t_cmd) * 1e3)
                _move(robot, joints, tgt, base, hold, move_s / 2)
            latency[j] = vals

        _move(robot, joints, _read(robot, joints), center, hold, move_s)
    finally:
        robot.disconnect()

    per_joint = {
        j: {
            "pose_repeatability_deg": float(repeat[i]),
            "pose_accuracy_deg": float(accuracy[i]),
            "backlash_deg": float(backlash[i]),
            "tracking_rmse_deg": float(tracking_rmse[i]),
            "tracking_lag_ms": float(lag_ms[i]),
            "trajectory_jitter_deg": float(jitter[i]),
            "control_latency_ms": {
                "median": float(np.nanmedian(latency[j])) if not all(math.isnan(v) for v in latency[j]) else None,
                "max": float(np.nanmax(latency[j])) if not all(math.isnan(v) for v in latency[j]) else None,
                "samples": [None if math.isnan(v) else round(v, 2) for v in latency[j]],
            },
        }
        for i, j in enumerate(joints)
    }
    keys = ("pose_repeatability_deg", "pose_accuracy_deg", "backlash_deg", "tracking_rmse_deg",
            "tracking_lag_ms", "trajectory_jitter_deg")
    summary = {k: max(per_joint[j][k] for j in joints) for k in keys}
    lat = [per_joint[j]["control_latency_ms"]["median"] for j in joints if per_joint[j]["control_latency_ms"]["median"]]
    summary["control_latency_ms"] = max(lat) if lat else None

    result = {
        "schema": FINGERPRINT_SCHEMA,
        "aiet_bench_version": __version__,
        "site_id": site.data["site_id"],
        "site_profile": site.ref(),
        "robot_id": emb["robot_id"],
        "mock_robot": mock,
        "measured_at": t_start,
        "measurement_reference": "servo encoders (internal); link compliance and post-encoder backlash invisible",
        "calibration": {k: v for k, v in calibration_state(emb["robot_type"], emb["robot_id"]).items()
                        if k != "content"},
        "params": {"joints": joints, "center_deg": center.tolist(), "amplitude_deg": amplitude,
                   "repeats": repeats, "move_s": move_s, "settle_s": settle_s, "sweep_period_s": sweep_period_s,
                   "sweep_repeats": sweep_repeats, "step_deg": step_deg, "rate_hz": rate_hz,
                   "onset_threshold_deg": thresh},
        "summary_worst_joint": summary,
        "per_joint": per_joint,
    }
    out = Path(out_dir or site.data.get("fingerprint_dir") or ".")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"fingerprint-{time.strftime('%Y%m%d-%H%M%S')}{'-mock' if mock else ''}.json"
    path.write_text(json.dumps(result, indent=2))
    print("\nworst-joint summary:")
    for k, v in summary.items():
        print(f"  {k:<24} {v if v is None else round(v, 3)}")
    print(f"-> {path}")
    return path
