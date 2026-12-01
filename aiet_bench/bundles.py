"""C1: seeded test bundles of initial conditions and a counterbalanced run schedule.

A *bundle* is a fixed, seeded list of initial conditions drawn from the task spec's
``initial_conditions`` factors. Every configuration in a comparison runs the same bundle
items, so comparisons are paired. Levels are balanced: the full factorial is cycled, then
shuffled with the seed.

A *schedule* splits the bundle into blocks and orders configurations within each block by
a rotating Latin square, so no configuration always runs first (drift / fatigue / warm-up
alias onto order, not onto configuration). The reference configuration re-runs a fixed
drift-check set at session start, middle and end.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random


def make_bundle(task: dict, seed: int, n: int) -> dict:
    factors: dict[str, list] = task.get("initial_conditions") or {}
    names = sorted(factors)
    combos = list(itertools.product(*[factors[k] for k in names])) or [()]
    rng = random.Random(seed)
    pool: list[tuple] = []
    while len(pool) < n:
        block = combos[:]
        rng.shuffle(block)
        pool += block
    items = [{"index": i, "conditions": dict(zip(names, c, strict=True))} for i, c in enumerate(pool[:n])]
    body = {"task_id": task["task_id"], "task_version": task.get("version"), "seed": seed, "n": n,
            "items": items}
    body["bundle_id"] = "b-" + hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:12]
    return body


def latin_order(k: int, row: int) -> list[int]:
    """Row ``row`` of a k x k rotating Latin square (Williams-like for k=2: AB, BA)."""
    return [(row + j) % k for j in range(k)]


def make_schedule(config_paths: list[str], reference: str | None, bundle: dict, block_size: int,
                  drift_items: int = 3) -> dict:
    k = len(config_paths)
    idx = [it["index"] for it in bundle["items"]]
    blocks = [idx[i:i + block_size] for i in range(0, len(idx), block_size)]
    drift = idx[:drift_items] if reference else []
    runs = []

    def add(cfg, items, purpose):
        runs.append({"run": len(runs), "config": cfg, "items": items, "purpose": purpose})

    if reference:
        add(reference, drift, "drift_check_start")
    for b, items in enumerate(blocks):
        for j in latin_order(k, b):
            add(config_paths[j], items, "main")
        if reference and b == (len(blocks) - 1) // 2 and len(blocks) > 1:
            add(reference, drift, "drift_check_mid")
    if reference:
        add(reference, drift, "drift_check_end")
    return {"bundle_id": bundle["bundle_id"], "bundle": bundle, "block_size": block_size,
            "reference": reference, "runs": runs}
