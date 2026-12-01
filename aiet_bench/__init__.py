"""AIET common benchmarking framework — pilot implementation (SO-101 / LeRobot).

Implements the first iteration of the action plan in ``benchmark-actions.md``:

- B1 (subset)  telemetry: spans A–E, staleness, deadlines, replanning, GPU/CPU/energy
- B2 (subset)  per-trial JSON record + per-session manifest
- B3 (subset)  closed-loop harness wrapping ``lerobot-rollout``'s engine, with video
- B4 (subset)  provenance capture (git, packages, GPU, checkpoint/calibration digests)
- A1/A3/A4/A6  metric dictionary, control-stack block, task spec, failure taxonomy (v0)
- C1 (subset)  seeded test bundles, counterbalanced block schedule, blinded scoring
- D5 (subset)  encoder-referenced embodiment fingerprint
- F3 (subset)  report with tiers + intervals; success never shown without failure/recovery

See ``docs/benchmark_framework_implementation.md``.
"""

__version__ = "0.1.0"

# Bump on any breaking change to the record / manifest layout (F2).
RECORD_SCHEMA = "aiet.trial/v0"
MANIFEST_SCHEMA = "aiet.session/v0"
FINGERPRINT_SCHEMA = "aiet.fingerprint/v0"
