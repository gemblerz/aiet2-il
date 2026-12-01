"""Unit tests for aiet_bench logic that does not need a robot or GPU.

Run:  ../lerobot/.venv/bin/python -m pytest tests/test_aiet_bench.py -q   (from the repo root)
"""

from __future__ import annotations

import math
import threading
from pathlib import Path

import pytest

from aiet_bench import stats
from aiet_bench.bundles import make_bundle, make_schedule
from aiet_bench.config import BenchConfig, LoadedDoc, build_lerobot_args
from aiet_bench.dictionary import METRICS, lookup
from aiet_bench.metrics import chunk_budget_ms, nominal_replan_hz
from aiet_bench.scoring import parse_modes, parse_recovery, prompt_score

ROOT = Path(__file__).resolve().parent.parent
TASK = LoadedDoc.load(ROOT / "bench/tasks/so101_pick_place_flask.yaml").data
TAX = LoadedDoc.load(ROOT / "bench/protocols/failure_taxonomy.yaml").data
SITE = LoadedDoc.load(ROOT / "bench/sites/pilot/profile.yaml").data


def test_wilson_matches_benchmark_md_table():
    # benchmark.md §6.1
    lo, hi = stats.wilson(35, 50)
    assert (round(lo, 3), round(hi, 3)) == (0.562, 0.809)
    lo, hi = stats.wilson(50, 50)
    assert (round(lo, 3), hi) == (0.929, 1.0)
    assert all(math.isnan(x) for x in stats.wilson(0, 0))


def test_summarize_jitter_fields():
    s = stats.summarize(range(1, 101))
    assert s["n"] == 100 and s["p99_reliable"]
    assert s["iqr"] == pytest.approx(49.5)
    assert s["p99_minus_p50"] == pytest.approx(s["p99"] - s["p50"])
    assert not stats.summarize([1.0, 2.0])["p99_reliable"]
    assert stats.summarize([]) == {"n": 0}


def test_dictionary_rejects_unknown_metric():
    assert lookup("forward_ms").span == "C"
    with pytest.raises(KeyError):
        lookup("made_up_metric")
    assert all(m.tier in {"A", "B", "C", "A/B", "B/C", "C->B"} for m in METRICS.values())


def test_failure_and_recovery_parsing():
    assert parse_modes("g, s", TAX) == ["grasp_instability", "state_mismatch"]
    assert parse_modes("", TAX) == []
    with pytest.raises(ValueError):
        parse_modes("z", TAX)
    assert parse_recovery("g+ s-", TAX) == [
        {"mode": "grasp_instability", "recovered": True},
        {"mode": "state_mismatch", "recovered": False},
    ]
    with pytest.raises(ValueError):
        parse_recovery("g", TAX)


def test_prompt_score_multi_label_with_primary():
    answers = iter(["2", "g r", "g", "g+ g-", "n", "slipped twice"])
    entry = prompt_score(TASK, TAX, "tester", "inline", input_fn=lambda _: next(answers))
    assert entry["success"] is False and entry["terminal_stage"] == "grasp"
    assert entry["failure_modes"] == ["grasp_instability", "repetition_loop"]
    assert entry["primary_failure"] == "grasp_instability"
    assert len(entry["recovery_events"]) == 2


def test_prompt_score_success_skips_failure_modes():
    answers = iter(["4", "", "", ""])
    entry = prompt_score(TASK, TAX, "tester", "inline", input_fn=lambda _: next(answers))
    assert entry["success"] and entry["failure_modes"] == [] and entry["primary_failure"] is None


def test_bundle_is_seeded_and_balanced():
    b1, b2 = make_bundle(TASK, 0, 24), make_bundle(TASK, 0, 24)
    assert b1 == b2 and b1["bundle_id"] != make_bundle(TASK, 1, 24)["bundle_id"]
    from collections import Counter

    c = Counter(it["conditions"]["target_position"] for it in b1["items"])
    assert set(c.values()) == {4}  # 24 items over 6 positions x 2 yaws -> each position 4x


def test_schedule_counterbalances_and_drift_checks():
    b = make_bundle(TASK, 0, 10)
    s = make_schedule(["A.yaml", "B.yaml"], "A.yaml", b, block_size=5, drift_items=2)
    purposes = [r["purpose"] for r in s["runs"]]
    assert purposes[0] == "drift_check_start" and purposes[-1] == "drift_check_end"
    assert "drift_check_mid" in purposes
    main = [r["config"] for r in s["runs"] if r["purpose"] == "main"]
    assert main == ["A.yaml", "B.yaml", "B.yaml", "A.yaml"]  # AB / BA


def test_lerobot_args_translation():
    cfg = BenchConfig.load(ROOT / "bench/configs/smolvla_rtc.yaml")
    args = build_lerobot_args(cfg, SITE, TASK)
    assert "--inference.type=rtc" in args
    assert "--inference.queue_threshold=30" in args
    assert f"--task={TASK['instruction']}" in args
    assert any(a.startswith("--robot.cameras=") for a in args)
    cfg2 = BenchConfig.load(ROOT / "bench/configs/selftest_smolvla_base_rtc.yaml")
    cfg2.control_stack["denoising_steps"] = 5
    args2 = build_lerobot_args(cfg2, SITE, TASK, mock=True)
    assert "--policy.num_steps=5" in args2
    assert "--robot.type=aiet_mock_so101" in args2
    assert any(a.startswith("--rename_map=") for a in args2)


def test_control_coupling_definitions():
    rtc = {"inference": "rtc", "fps": 30, "queue_threshold": 30, "interpolation_multiplier": 1}
    assert chunk_budget_ms(rtc, {"chunk_size": 50}) == pytest.approx(1000.0)
    assert chunk_budget_ms(rtc, {"chunk_size": 16}) == pytest.approx(1e3 * 16 / 30)
    assert nominal_replan_hz(rtc, {"chunk_size": 50}) == pytest.approx(1.5)  # 20 actions executed per chunk
    sync = {"inference": "sync", "fps": 30, "interpolation_multiplier": 1}
    assert nominal_replan_hz(sync, {"n_action_steps": 100}) == pytest.approx(0.3)
    assert nominal_replan_hz(sync, {"n_action_steps": 1, "temporal_ensemble_coeff": 0.01}) == 30


@pytest.mark.parametrize("enabled", [True, False])
def test_probe_shadow_labels_track_lerobot_action_queue(enabled):
    torch = pytest.importorskip("torch")
    from lerobot.policies.rtc import ActionQueue
    from lerobot.policies.rtc.configuration_rtc import RTCConfig

    from aiet_bench.instrument import Probe
    from aiet_bench.telemetry import NAN, InferenceRecord

    q = ActionQueue(RTCConfig(enabled=enabled, execution_horizon=4))
    p = Probe(cuda_sync=False)
    p.is_rtc = True
    p._attach_queue(q)

    def merge(cid, n, delay):
        p._tl.rec = InferenceRecord(cid, "t", 0, 0, 0, 0, 0, NAN, NAN, -1, -1, 0, NAN, NAN, NAN)
        acts = torch.arange(n * 2, dtype=torch.float32).reshape(n, 2) + 100 * cid
        q.merge(acts, acts, delay, q.get_action_index(), task="x")

    merge(0, 10, 0)
    got = []
    for _ in range(6):
        a, _task = q.get_with_task()
        got.append((p.action_source()[0], int(a[0].item()) // 100))
    merge(1, 10, 2)
    for _ in range(8):
        a, _task = q.get_with_task()
        got.append((p.action_source()[0], int(a[0].item()) // 100))
    # the probe's label must always equal the chunk the popped action really came from
    assert all(label == true for label, true in got), got
    q.clear()
    assert p._shadow == []


def test_probe_queue_wrappers_are_thread_safe():
    torch = pytest.importorskip("torch")
    from lerobot.policies.rtc import ActionQueue
    from lerobot.policies.rtc.configuration_rtc import RTCConfig

    from aiet_bench.instrument import Probe
    from aiet_bench.telemetry import NAN, InferenceRecord

    q = ActionQueue(RTCConfig(enabled=True))
    p = Probe(cuda_sync=False)
    p.is_rtc = True
    p._attach_queue(q)
    stop = threading.Event()
    errors = []

    def producer():
        cid = 0
        while not stop.is_set():
            p._tl.rec = InferenceRecord(cid, "t", 0, 0, 0, 0, 0, NAN, NAN, -1, -1, 0, NAN, NAN, NAN)
            acts = torch.full((20, 1), float(cid))
            q.merge(acts, acts, 1, q.get_action_index(), task="x")
            cid += 1

    th = threading.Thread(target=producer)
    th.start()
    try:
        for _ in range(5000):
            out = q.get_with_task()
            if out is not None and int(out[0].item()) != p.action_source()[0]:
                errors.append((int(out[0].item()), p.action_source()[0]))
    finally:
        stop.set()
        th.join()
    assert not errors, errors[:5]
