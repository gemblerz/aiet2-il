"""``python -m aiet_bench <command>`` — run from the repo root inside the LeRobot venv.

Commands:
    run          closed-loop session on the robot (or --mock) -> trial records + video
    score        deferred / blinded scoring of recorded trials
    report       aggregate sessions -> markdown + JSON report
    fingerprint  D5 embodiment fingerprint (encoder-referenced)
    plan         seeded bundle + counterbalanced run schedule for several configs
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

DEFAULT_SITE = "bench/sites/pilot/profile.yaml"
DEFAULT_TASK = "bench/tasks/so101_pick_place_flask.yaml"
DEFAULT_TAXONOMY = "bench/protocols/failure_taxonomy.yaml"
DEFAULT_OUT = "artifacts/bench"


def _add_common(p):
    p.add_argument("--site", default=DEFAULT_SITE, help="site profile YAML (A2)")
    p.add_argument("--task", default=DEFAULT_TASK, help="task spec YAML (A4)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m aiet_bench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run a closed-loop session")
    _add_common(r)
    r.add_argument("--taxonomy", default=DEFAULT_TAXONOMY)
    r.add_argument("--config", help="benchmark config YAML (A3): checkpoint + control stack")
    r.add_argument("--policy-path", help="override policy.path from the config")
    r.add_argument("--schedule", help="schedule JSON from `plan`; use with --run-index")
    r.add_argument("--run-index", type=int, default=0)
    r.add_argument("--bundle-seed", type=int, default=0, help="seed of the initial-condition bundle (C1)")
    r.add_argument("--bundle-size", type=int, default=20)
    r.add_argument("--trials", type=int, help="run bundle items 0..N-1 (default: whole bundle)")
    r.add_argument("--items", help="explicit bundle items, e.g. '0-4,9'")
    r.add_argument("--timeout", type=float, help="override the task timeout (s)")
    r.add_argument("--operator", default="op", help="operator / inline scorer id")
    r.add_argument("--purpose", default="main", help="main | drift_check_start | drift_check_mid | ...")
    r.add_argument("--score", choices=["inline", "deferred"], default="inline",
                   help="inline: score after each trial; deferred: score later with `score --blind`")
    r.add_argument("--warmup", type=int, default=3, help="inferences without actuation before trial 1")
    r.add_argument("--seed", type=int, default=0, help="base torch seed (per-trial seed derived)")
    r.add_argument("--idle-s", type=float, default=3.0, help="GPU idle-power baseline window before warm-up")
    r.add_argument("--out", default=DEFAULT_OUT)
    r.add_argument("--mock", action="store_true", help="mock SO-101 + synthetic cameras (self-test)")
    r.add_argument("--auto", action="store_true", help="no prompts: trials run to timeout back-to-back")
    r.add_argument("--no-video", action="store_true")
    r.add_argument("--no-cuda-sync", action="store_true",
                   help="do not synchronize CUDA around the forward pass (span C less exact)")

    s = sub.add_parser("score", help="deferred / blinded scoring")
    s.add_argument("paths", nargs="+", help="session dirs or a results root")
    s.add_argument("--scorer", required=True)
    s.add_argument("--blind", action="store_true", help="shuffle trials across sessions, hide config")
    s.add_argument("--seed", type=int)
    s.add_argument("--rescore", action="store_true")
    s.add_argument("--no-play", action="store_true")

    rp = sub.add_parser("report", help="aggregate sessions into a report")
    rp.add_argument("paths", nargs="+")
    rp.add_argument("--out", help="write markdown here (+ .json alongside)")
    rp.add_argument("--scorer", help="use this scorer's labels (default: first score of each trial)")
    rp.add_argument("--include-mock", action="store_true")

    f = sub.add_parser("fingerprint", help="D5 embodiment fingerprint")
    f.add_argument("--site", default=DEFAULT_SITE)
    f.add_argument("--mock", action="store_true")
    f.add_argument("--joints", default="shoulder_pan,shoulder_lift,elbow_flex,wrist_flex")
    f.add_argument("--amplitude", type=float, default=5.0, help="deg (cap 15)")
    f.add_argument("--repeats", type=int, default=10)
    f.add_argument("--move-s", type=float, default=1.0)
    f.add_argument("--settle-s", type=float, default=1.0)
    f.add_argument("--sweep-period-s", type=float, default=2.0)
    f.add_argument("--sweep-repeats", type=int, default=3)
    f.add_argument("--step-deg", type=float, default=3.0)
    f.add_argument("--rate-hz", type=float, default=30.0)
    f.add_argument("--out", help="default: site profile fingerprint_dir")
    f.add_argument("--yes", action="store_true", help="skip the confirmation prompt")

    pl = sub.add_parser("plan", help="bundle + counterbalanced schedule")
    pl.add_argument("--task", default=DEFAULT_TASK)
    pl.add_argument("--configs", nargs="+", required=True)
    pl.add_argument("--reference", help="reference config for drift checks (C1)")
    pl.add_argument("--bundle-seed", type=int, default=0)
    pl.add_argument("--bundle-size", type=int, default=20)
    pl.add_argument("--block-size", type=int, default=5)
    pl.add_argument("--drift-items", type=int, default=3)
    pl.add_argument("--out", required=True)

    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if a.cmd == "run":
        if not a.config and not a.schedule:
            ap.error("run needs --config or --schedule")
        from .harness import run_session

        run_session(a)
    elif a.cmd == "score":
        from .scoring import score_deferred

        n = score_deferred(a.paths, a.scorer, a.blind, a.seed, a.rescore, play=not a.no_play)
        print(f"scored {n} trial(s)")
    elif a.cmd == "report":
        from .report import build_report

        md = build_report(a.paths, a.out, a.scorer, a.include_mock)
        if not a.out:
            sys.stdout.write(md)
        else:
            print(f"-> {a.out} (+ {Path(a.out).with_suffix('.json')})")
    elif a.cmd == "fingerprint":
        from .fingerprint import run_fingerprint

        run_fingerprint(a.site, a.mock, a.joints.split(","), a.amplitude, a.repeats, a.move_s, a.settle_s,
                        a.sweep_period_s, a.sweep_repeats, a.step_deg, a.rate_hz, a.out, a.yes)
    elif a.cmd == "plan":
        from .bundles import make_bundle, make_schedule
        from .config import LoadedDoc

        task = LoadedDoc.load(a.task).data
        bundle = make_bundle(task, a.bundle_seed, a.bundle_size)
        configs = list(a.configs)
        sched = make_schedule(configs, a.reference, bundle, a.block_size, a.drift_items)
        Path(a.out).write_text(json.dumps(sched, indent=2))
        print(f"{len(sched['runs'])} runs over bundle {bundle['bundle_id']} -> {a.out}")
        for run in sched["runs"]:
            print(f"  run {run['run']:>2}  {run['purpose']:<18} {Path(run['config']).stem:<24} items {run['items']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
