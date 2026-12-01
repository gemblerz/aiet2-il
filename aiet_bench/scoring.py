"""Trial scoring: ordinal rubric (A4), failure modes (A6), recovery events (C5).

Labelling scheme (resolves the A6 specification defect explicitly): **multi-label with a
designated primary mode**. Every failed trial lists *all* modes observed and names one
primary cause, so both the multi-label share (rows may exceed 100%) and the single-label
share (sums to 100%) are computable and never confused.

Recovery events use a compact syntax: ``<code><+|->`` per opportunity, e.g. ``g+ s-`` =
a grasp-instability opportunity that was recovered, then a state-mismatch opportunity
that was not. Recovery = valid task state restored and progress resumed *without
external intervention* (C5).

Every score entry is appended (never overwritten) to the record's ``scores`` list with
the scorer id and mode (inline / blind), so double scoring for C3 needs no schema change.
"""

from __future__ import annotations

import json
import os
import random
import time
from collections.abc import Callable
from pathlib import Path

INLINE, BLIND = "inline", "blind"


def taxonomy_codes(taxonomy: dict) -> dict[str, str]:
    return {m["code"]: m["name"] for m in taxonomy["modes"]}


def parse_modes(text: str, taxonomy: dict) -> list[str]:
    codes = taxonomy_codes(taxonomy)
    out = []
    for tok in text.replace(",", " ").split():
        tok = tok.strip().lower()
        if tok not in codes:
            raise ValueError(f"unknown failure-mode code '{tok}' (valid: {', '.join(codes)})")
        if codes[tok] not in out:
            out.append(codes[tok])
    return out


def parse_recovery(text: str, taxonomy: dict) -> list[dict]:
    codes = taxonomy_codes(taxonomy)
    events = []
    for tok in text.replace(",", " ").split():
        tok = tok.strip().lower()
        if len(tok) < 2 or tok[-1] not in "+-" or tok[:-1] not in codes:
            raise ValueError(f"bad recovery event '{tok}': use <code>+ or <code>- (codes: {', '.join(codes)})")
        events.append({"mode": codes[tok[:-1]], "recovered": tok[-1] == "+"})
    return events


def stage_for_score(task: dict, score: int) -> str:
    for level in task["rubric"]:
        if int(level["score"]) == int(score):
            return level.get("stage", level["label"])
    raise ValueError(f"score {score} not in rubric")


def _ask(prompt: str, parse: Callable[[str], object], input_fn: Callable[[str], str]):
    while True:
        raw = input_fn(prompt).strip()
        try:
            return parse(raw)
        except (ValueError, KeyError) as e:
            print(f"  ! {e}")


def prompt_score(task: dict, taxonomy: dict, scorer: str, mode: str, stop_reason: str | None = None,
                 input_fn: Callable[[str], str] = input) -> dict:
    rubric = sorted(task["rubric"], key=lambda r: int(r["score"]))
    scores = [int(r["score"]) for r in rubric]
    print("\n--- score trial ---")
    for r in rubric:
        print(f"  {r['score']}: {r['label']:<18} {r.get('desc', '')}")
    if stop_reason:
        print(f"  (operator stop reason: {stop_reason})")

    def p_score(s):
        v = int(s)
        if v not in scores:
            raise ValueError(f"score must be one of {scores}")
        return v

    score = _ask("rubric score: ", p_score, input_fn)
    success = score >= int(task["success_score"])

    codes = taxonomy_codes(taxonomy)
    legend = "  ".join(f"{c}={n}" for c, n in codes.items())
    modes: list[str] = []
    primary = None
    if not success:
        print(f"  failure modes: {legend}")
        modes = _ask("failure modes present (codes, space-separated; blank = none/unclear): ",
                     lambda s: parse_modes(s, taxonomy), input_fn)
        if len(modes) == 1:
            primary = modes[0]
        elif len(modes) > 1:
            def p_primary(s):
                m = parse_modes(s, taxonomy)
                if len(m) != 1 or m[0] not in modes:
                    raise ValueError(f"enter exactly one of the listed modes: {modes}")
                return m[0]

            primary = _ask("primary (single) failure mode: ", p_primary, input_fn)
    recovery = _ask("recovery opportunities (e.g. 'g+ s-'; blank = none): ",
                    lambda s: parse_recovery(s, taxonomy), input_fn)

    def p_yn(s):
        if s.lower() in ("y", "yes"):
            return True
        if s.lower() in ("", "n", "no"):
            return False
        raise ValueError("y or n")

    intervention = _ask("human intervention / safety stop? [y/N]: ", p_yn, input_fn)
    notes = input_fn("notes (optional): ").strip()
    return {
        "scorer": scorer,
        "mode": mode,
        "scored_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "rubric_score": score,
        "success": success,
        "terminal_stage": stage_for_score(task, score),
        "failure_modes": modes,
        "primary_failure": primary,
        "recovery_events": recovery,
        "intervention": intervention,
        "notes": notes,
    }


def write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str))
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------
# Deferred / blinded scoring
# ---------------------------------------------------------------------------------------


def play_videos(trial_dir: Path, files: dict[str, str]) -> None:
    """Minimal side-by-side player. space=pause  r=restart  q/Enter=done."""
    import cv2
    import numpy as np

    paths = [trial_dir / f for f in files.values() if (trial_dir / f).exists()]
    if not paths:
        print("  (no video files)")
        return
    if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        print("  no display; open manually:", *[str(p) for p in paths], sep="\n    ")
        return
    caps = [cv2.VideoCapture(str(p)) for p in paths]
    fps = caps[0].get(cv2.CAP_PROP_FPS) or 30
    paused = False
    frame = None
    try:
        while True:
            if not paused:
                imgs = []
                for c in caps:
                    ok, f = c.read()
                    imgs.append(f if ok else None)
                if all(i is None for i in imgs):
                    paused = True
                else:
                    h = max(i.shape[0] for i in imgs if i is not None)
                    imgs = [i if i is not None else np.zeros((h, 640, 3), np.uint8) for i in imgs]
                    imgs = [cv2.resize(i, (int(i.shape[1] * h / i.shape[0]), h)) for i in imgs]
                    frame = np.hstack(imgs)
            if frame is not None:
                cv2.imshow("aiet trial (space pause, r restart, q done)", frame)
            k = cv2.waitKey(int(1000 / fps)) & 0xFF
            if k in (ord("q"), 13, 27):
                break
            if k == ord(" "):
                paused = not paused
            if k == ord("r"):
                for c in caps:
                    c.set(cv2.CAP_PROP_POS_FRAMES, 0)
                paused = False
    finally:
        for c in caps:
            c.release()
        cv2.destroyAllWindows()


def find_trials(paths: list[str]) -> list[Path]:
    out = []
    for p in paths:
        out += sorted(Path(p).rglob("record.json"))
    return out


def score_deferred(paths: list[str], scorer: str, blind: bool, seed: int | None, rescore: bool,
                   play: bool = True, input_fn: Callable[[str], str] = input) -> int:
    records = find_trials(paths)
    todo = []
    for rp in records:
        rec = json.loads(rp.read_text())
        mine = [s for s in rec.get("scores", []) if s.get("scorer") == scorer]
        if mine and not rescore:
            continue
        todo.append(rp)
    if blind:
        random.Random(seed).shuffle(todo)
    print(f"{len(todo)} trial(s) to score as '{scorer}' ({'blind, shuffled' if blind else 'in order'})")
    done = 0
    for i, rp in enumerate(todo, 1):
        rec = json.loads(rp.read_text())
        session_dir = rp.parent.parent.parent
        manifest = json.loads((session_dir / "manifest.json").read_text())
        task = manifest["task"]["data"]
        taxonomy = manifest["taxonomy"]["data"]
        label = f"[{i}/{len(todo)}] trial {rec['trial_uid'][:8]}"
        if not blind:
            label += f"  config={rec['config_id']}  item={rec['bundle_item']['index']}"
        print("\n" + label)
        print("  initial condition:", rec["bundle_item"]["conditions"])
        if play:
            play_videos(rp.parent, rec.get("video", {}).get("files", {}))
        entry = prompt_score(task, taxonomy, scorer, BLIND if blind else "deferred",
                             stop_reason=None if blind else rec.get("stop_reason"), input_fn=input_fn)
        rec.setdefault("scores", []).append(entry)
        write_json_atomic(rp, rec)
        done += 1
    return done
