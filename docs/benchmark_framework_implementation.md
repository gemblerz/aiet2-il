# AIET benchmark framework — implementation v0.1 (SO-101 pilot)

- **What this is:** the first working iteration of [benchmark-actions.md](../benchmark-actions.md):
  a closed-loop harness that runs the SO-101 checkpoints trained in this repo on the physical
  arm and records task outcome, failure structure, recovery, timing, and energy per trial.
- **Audience:** testbed engineers who run sessions, and program leads tracking which actions
  are implemented.
- **Scope of v0.1:** one site, one task, LeRobot Path A checkpoints (ACT, SmolVLA, Pi0.5,
  LeRobot-wrapped GR00T). It covers the measurement core and leaves the multi-site machinery
  for later (§9).
- **Code:** [aiet_bench/](../aiet_bench/) (package), [bench/](../bench/) (site profile, task
  spec, taxonomy, configs), [tests/test_aiet_bench.py](../tests/test_aiet_bench.py).

---

## 1) What is implemented, by action

| Action | v0.1 status | Where |
|---|---|---|
| **A1** metric dictionary + tiers | 54 entries, each with unit, span, tier and definition. The report refuses any metric without an entry | [aiet_bench/dictionary.py](../aiet_bench/dictionary.py) |
| **A2** site profile | v0 subset: embodiment, cameras, exact GPU model, power-measurement method, placement/network, fingerprint dir | [bench/sites/pilot/profile.yaml](../bench/sites/pilot/profile.yaml) |
| **A3** control stack | Required `control_stack` block per config. The manifest records both the declared values and what LeRobot resolved (denoising steps, chunk size, RTC settings, dtype) | [bench/configs/](../bench/configs/) |
| **A4** task spec | Pilot task with ordinal rubric, stages, timeout, edge-case scoring rules, bundle factors, recovery definitions | [bench/tasks/so101_pick_place_flask.yaml](../bench/tasks/so101_pick_place_flask.yaml) |
| **A6** failure taxonomy | 4 modes + `other`, with a decision tree. Labelling is **multi-label with a primary mode**, so the multi-label and single-label statistics are both computed and never confused | [bench/protocols/failure_taxonomy.yaml](../bench/protocols/failure_taxonomy.yaml) |
| **B1** telemetry | Spans A–E, frame age, staleness, sensor-to-command, deadlines, achieved vs nominal replanning, GPU util/power/energy, peak memory, CPU | `instrument.py`, `telemetry.py`, `metrics.py` |
| **B2** result schema | One `record.json` per trial and one `manifest.json` per session (`aiet.trial/v0`, `aiet.session/v0`), with raw traces kept as CSV. The registry is a directory tree for now | `harness.py` |
| **B3** closed-loop harness | LeRobot's own rollout engine with per-span timing, operator stop keys, mandatory video, and auto-return home between trials | `strategy.py`, `harness.py` |
| **B4** provenance | git state (this repo and LeRobot), package lockfile, GPU/driver/CUDA, checkpoint digest, calibration file and digest, latest fingerprint, known non-determinism sources | `provenance.py` |
| **C1** trial protocol | Seeded, level-balanced bundles. Counterbalanced block schedule (rotating Latin square) with drift-check runs at start, middle and end. Warm-up without actuation. Per-trial torch seed. Blinded deferred scoring | `bundles.py`, `scoring.py` |
| **C5** annotation | Recovery events per opportunity (`g+`, `s-`). Recovery requires no human contact | `scoring.py`, task spec |
| **D5** embodiment fingerprint | Encoder-referenced subset: pose repeatability, pose accuracy, backlash, tracking RMSE and lag, trajectory jitter, control latency | `fingerprint.py` |
| **F3** report | Markdown + JSON. A tier on every row, Wilson intervals with counts, success always shown in the quartet (success · failure · recovery · efficiency), drift-check table. Mock sessions are excluded by default | `report.py` |

Not yet implemented: A5, B2 registry service, C2, C3 agreement statistics, C4, D1–D4, D6, E1–E5, F1, F2. See §9.

---

## 2) How it works

The harness does **not** re-implement deployment. It builds LeRobot's `RolloutConfig` from the
same flags `lerobot-rollout` takes. It then runs a `BenchmarkStrategy`, a subclass of LeRobot's
`RolloutStrategy`, whose tick body repeats `BaseStrategy.run()` + `send_next_action()` step for
step, with timestamps added around each span. A policy therefore behaves the same under the
harness as under the deploy guide ([deploy_so101_hardware.md](./deploy_so101_hardware.md)).

Timing that happens inside LeRobot (preprocessor, forward pass, postprocessor, RTC queue) is
captured by replacing a few **instance attributes** after the engine starts. Nothing in
`../lerobot` is edited:

```text
 control thread (30 Hz tick)                              RTC background thread
 ───────────────────────────                              ─────────────────────
 [A] robot.get_observation()  ── camera.read_latest()    obs_holder.get("obs")   ← which obs?
     motor sync_read             └ frame capture time    [B] preprocessor(obs)    ← timed proxy
 process obs → engine.notify_observation  ← obs id→time  [C] predict_action_chunk ← timed, CUDA-synced
 engine.get_action() → queue.get_with_task ← chunk label [D] postprocessor        ← timed proxy
 [E] action processor + robot.send_action                 queue.merge(chunk)      ← shadow labels
     → staleness = write time − frame capture time
```

Every executed command is traced back to the inference that produced it, including under RTC.
A shadow list mirrors LeRobot's `ActionQueue` and labels every queued action with its chunk id.
It is tested against the real queue in both RTC replace and append modes, and under a
concurrent producer/consumer stress test. Lock order is `engine._obs_lock → probe → queue.lock`,
so the hooks cannot deadlock.

---

## 3) Setup (once per machine)

```bash
cd <repo-root>
source ../lerobot/.venv/bin/activate          # every aiet_bench command runs in the LeRobot venv
pip install nvidia-ml-py                      # optional, recommended: hardware GPU energy counter
```

Without `nvidia-ml-py`, the harness falls back to sampling `nvidia-smi` and integrating power
into energy. The manifest records which method was used (`energy_boundary`).

Then complete deploy guide steps 1–4 (ports, calibration, camera framing, teleop dry run). Edit
[bench/sites/pilot/profile.yaml](../bench/sites/pilot/profile.yaml): copy the directory to
`bench/sites/<phy|nu|famu>/`, then set the port, the camera indices and the **exact** GPU model.
Bump `profile_version` whenever the cell changes.

Point each config in [bench/configs/](../bench/configs/) at its checkpoint
(`policy.path`), or pass `--policy-path` on the command line.

## 4) Per-session runbook

### 4.1 Self-test (no arm, 2 minutes, run after any software change)

```bash
HF_HUB_OFFLINE=1 python -m aiet_bench run --mock --auto \
  --config bench/configs/selftest_smolvla_base_rtc.yaml --trials 2 --timeout 10 --out /tmp/aiet_selftest
python -m aiet_bench report /tmp/aiet_selftest --include-mock
```

This runs the public `lerobot/smolvla_base` checkpoint on the real GPU path against a mock
SO-101. The mock has the same six motors, cameras that keep capture timestamps the way
LeRobot's OpenCV cameras do, serial delays, and servo lag. **Pass criteria:**

- `probe_attached` in the manifest shows `pre_post`, `forward`, `rtc_queue` (RTC configs)
  and `cameras: 2`
- `frame_time_known_rate` = 1.0
- no starved ticks
- `span_closure_error` is printed (see §6.3 for how to read it)

Mock timing numbers are **not** results.

### 4.2 Embodiment fingerprint (D5): start of day, and after any mechanical change

```bash
python -m aiet_bench fingerprint --site bench/sites/pilot/profile.yaml
```

Before running, put the arm mid-range by hand or teleop. The procedure moves ±5° around the
**current pose** (or `home_pose`), with a hard cap of 15°. It takes about 4 minutes and writes
`bench/sites/pilot/fingerprints/fingerprint-<timestamp>.json`. Every later session manifest
references the latest fingerprint by digest. Compare `summary_worst_joint` with the previous
fingerprint. A jump in backlash or repeatability points to a hardware change. Fix the cell
before benchmarking models.

### 4.3 Closed-loop session (one config)

```bash
python -m aiet_bench run \
  --config bench/configs/smolvla_rtc.yaml \
  --bundle-seed 0 --bundle-size 20 --trials 10 \
  --operator yk
```

What happens:

1. Loads the policy, connects the arm, and captures provenance. **Hashing a multi-GB checkpoint
   takes a while once; the digest is cached afterwards.**
2. Measures 3 s of GPU idle power, then runs 3 warm-up inferences **without moving the arm**.
   This keeps CUDA JIT and autotune out of trial 1.
3. For each trial it prints the bundle item (for example `{'target_position': 'P3',
   'target_yaw_deg': 90}`) and the reset procedure, then waits for Enter.
4. While a trial runs, type one of these and press **Enter**:

   | Key | Meaning |
   |---|---|
   | `s` | Task visibly completed. The stop time becomes time-to-completion |
   | `f` | Clearly failed or stuck |
   | `x` | Safety stop or intervention |
   | (empty) | Stop the trial |

   The trial ends on its own at the task timeout (60 s). Ctrl+C ends the session safely: the
   arm returns home and every finished record is kept.
5. **Inline scoring** happens before the arm moves, so the scorer sees the final state. You
   are asked for:
   - rubric score 0–4
   - failure modes, as codes (`g r s p o`), plus the primary mode if more than one applies
   - recovery events, for example `g+ s-`
   - intervention y/n
   - notes
6. The arm returns home and you reset the scene for the next item.

Useful flags:

| Flag | Effect |
|---|---|
| `--items 0-4,9` | Run exact bundle items (for resuming or re-running) |
| `--score deferred` | Skip inline scoring and score blind later (§4.4) |
| `--timeout` | Override the task timeout |
| `--purpose drift_check_start` | Tag a reference-config run as a drift check |
| `--no-cuda-sync` | Skip CUDA syncs around the forward pass. Only to check that they don't change behaviour |

**Use the same `--bundle-seed` and `--bundle-size` for every config in a comparison.** That makes
the comparison paired: every config sees identical initial conditions.

### 4.4 Blinded, deferred scoring (C1)

```bash
python -m aiet_bench score artifacts/bench/pilot --scorer annotatorB --blind --seed 7
```

Trials are shuffled across sessions. The config id and stop reason are hidden. Both camera
videos play side by side (space pauses, `r` restarts, `q` finishes) and the same questions
follow. Every score is **appended** with the scorer's id and the mode (inline / blind), so a
second annotator never overwrites the first. That is the substrate for C3 agreement later.

### 4.5 Report

```bash
python -m aiet_bench report artifacts/bench/pilot --out artifacts/bench/pilot/report.md
python -m aiet_bench report artifacts/bench/pilot --scorer annotatorB   # use one scorer's labels
```

`report.json` is written next to the markdown, for downstream analysis.

### 4.6 Multi-config comparison with a counterbalanced schedule (C1)

```bash
python -m aiet_bench plan \
  --configs bench/configs/smolvla_rtc.yaml bench/configs/pi05_rtc.yaml bench/configs/act_sync.yaml \
  --reference bench/configs/smolvla_rtc.yaml \
  --bundle-size 20 --block-size 5 --out artifacts/bench/schedule.json
# then, in order, one invocation per run:
python -m aiet_bench run --schedule artifacts/bench/schedule.json --run-index 0 --operator yk
python -m aiet_bench run --schedule artifacts/bench/schedule.json --run-index 1 --operator yk
...
```

The bundle is cut into blocks. The config order rotates per block (A B C, B C A, …), so no
config always runs first, warmest or freshest. The reference config re-runs the first 3 items at
session start, middle and end. The report's **drift-check table** compares those runs against
the reference's main runs. Each run reloads its policy, which takes roughly 30–60 s for a VLA.

---

## 5) Output layout

```text
artifacts/bench/<site_id>/<YYYYmmdd-HHMMSS>_<config_id>/
  manifest.json        site/task/taxonomy/config documents with digests, effective control stack,
                       model descriptor, measurement settings, provenance, status
  environment.lock     packages of the interpreter that ran the session
  bundle.json          the seeded initial conditions
  trials/<NNN>_item<III>/
    record.json        outcome, stop reason, scores[], computed metrics, pointers
    ticks.csv          one row per control tick
    inferences.csv     one row per real inference
    resources.csv      GPU/CPU samples (~10 Hz)
    video_top.mp4, video_side.mp4   the frames the policy saw, with a trial-time overlay
```

The raw CSVs are the ground truth. When a metric definition changes, recompute from them; the
session does not need to be re-run.

---

## 6) How each metric is measured

All clocks are `time.perf_counter()`, the same clock LeRobot cameras use for frame timestamps.
Spans follow [benchmark.md §2](../benchmark.md):

- **A** — camera and state read
- **B** — preprocess
- **C** — policy forward pass
- **D** — postprocess
- **E** — action processing and serial write

### 6.1 Task outcome, failure, recovery (from scores)

| Metric | Tier | How |
|---|---|---|
| `success_rate` | C | Trials with rubric score = `success_score`, over scored trials. Wilson 95% |
| `rubric_distribution`, `terminal_stage_distribution` | C | Counts per level / stage. Kept ordinal |
| `rubric_mean_normalized` | C | Descriptive only (assumes equal step utility) |
| `time_to_success_s` | C | Stop time of trials scored as success **and** stopped with `s`. Median [IQR]. Selection-biased; always read with success_rate |
| `intervention_rate` | C | Trials scored with intervention = y |
| `failure_mode_share` | B | Multi-label: failed trials carrying the mode / failed trials. Rows may sum past 100% |
| `primary_failure_share` | B | Single-label: failed trials whose primary mode is this mode. Sums to 100% |
| `semantic_related_share` / `execution_related_share` | B | A6 aggregates: state_mismatch share / mean of grasp_instability and repetition_loop shares |
| `recovery_rate`, `recovery_rate_by_mode` | B/C | Recovered events / opportunities, always shown with counts (k/n) |

### 6.2 Timing and control coupling (from `ticks.csv` / `inferences.csv`)

| Metric | Tier | How |
|---|---|---|
| `observe_ms` (A) | B | Wall time of `robot.get_observation()`: motor `sync_read` plus fetching the latest frames |
| `frame_age_ms` (A) | B | End of observation read minus capture time of the **oldest** camera frame. The capture time is exact: it is read under the camera's lock and only accepted if no newer frame has landed |
| `preprocess_ms` (B), `postprocess_ms` (D) | B | Timed proxies around the engine's processor pipelines, real inferences only |
| `forward_ms` (C) | B | `predict_action_chunk` / `_get_action_chunk`, with `torch.cuda.synchronize` on both sides. Comparable to the open-loop span-C numbers |
| `inference_ms` (B–D) | B | Preprocess start to postprocess end |
| `send_ms` (E) | B | Action processor plus `send_action` (serial write), per command |
| `sensor_to_command_ms` (A–E) | B | Start of the observation read to the write of the **first** command from that inference (t5 − t0) |
| `action_staleness_ms` | B | Per executed command: write time minus capture time of the oldest frame behind its chunk. This is how old the world is when the arm acts |
| `loop_period_ms`, `tick_overrun_rate` | C | Tick start to tick start; ticks whose body exceeded 1/loop rate (per-tick deadline) |
| `starved_tick_rate` | C | Ticks after the first command with no action available: the async chunk deadline was missed |
| `chunk_deadline_miss_rate` | C | Inferences with `inference_ms` above the chunk budget. **RTC:** `min(queue_threshold, chunk)/fps`, the time before the queue drains. **Sync:** one tick period |
| `inference_rate_hz` | B | Real inferences / active trial time (batch 1). The A1 "inference rate" |
| `nominal_replan_hz` | C | **RTC:** `fps / (chunk − queue_threshold)`. **Sync:** `fps / n_action_steps` (or fps with temporal ensembling). Compare with `inference_rate_hz` |
| `executed_action_rate_hz`, `executed_actions_per_chunk` | C | Commands written per second; commands per producing chunk |
| `span_closure_error`, `unattributed_ms` | B | Tick body minus the sum of the measured spans, as a fraction and in ms (§6.3) |

p99 and p99 − p50 are marked `*` when computed from fewer than 100 samples.

### 6.3 Resources and energy (from `resources.csv` + NVML)

| Metric | Tier | How |
|---|---|---|
| `gpu_util_pct`, `gpu_power_w`, `gpu_temp_c_max` | B | NVML (or nvidia-smi) at 10 Hz on the GPU torch is using, matched by UUID |
| `gpu_energy_j` | B | NVML hardware energy counter at trial start and end (fallback: integrated power). **Boundary: GPU board only**, not whole system; recorded as `energy_boundary` |
| `gpu_idle_power_w` | B | Mean board power over 3 s with the policy loaded, before warm-up |
| `gpu_energy_above_idle_j`, `…_per_inference_j` | B | `energy − idle × duration`. Use these per inference: raw energy is dominated by idle draw (about 40 W on this workstation) |
| `gpu_energy_per_success_j` | C→B | Total trial energy / successes. Report with the site anchor |
| `peak_mem_allocated_mib`, `peak_mem_reserved_mib` | B | `torch.cuda.max_memory_*` reset at each trial start |

**Reading span closure.** The B1 acceptance target is ≤ 2%. On the self-test:

- **Sync:** 0.7%.
- **RTC:** about 3%, on a tick body of only 4–5 ms.

The RTC residual is about 0.14 ms per tick. It is glue code (frame building, interpolation,
video queueing) slowed by the RTC thread competing for the GIL. That is real loop cost, not an
instrument error. Judge closure by `unattributed_ms` when ticks are short.

### 6.4 Embodiment fingerprint (D5, from `fingerprint-*.json`)

| Metric | Tier | How |
|---|---|---|
| `pose_repeatability_deg` | A/B | From random ±A offsets, return to center N times. Per joint: max distance of the settled reading from its mean |
| `pose_accuracy_deg` | A/B | Mean settled reading minus commanded |
| `backlash_deg` | A/B | Approach center from +A and from −A, one joint at a time. Gap between the two means |
| `tracking_rmse_deg`, `tracking_lag_ms` | A/B | Sinusoid of amplitude A, period T, at the control rate. RMS error and the lag that maximizes cross-correlation (resolution 1 tick) |
| `trajectory_jitter_deg` | A/B | Mean over timesteps of the across-repeat standard deviation of the read trajectory |
| `control_latency_ms` (E–F) | A/B | Step of S degrees. Time from write to the first read past the threshold. Includes one read (~3 ms) |

All D5 numbers are **encoder-referenced**. Link compliance, backlash after the encoder and
end-effector error are invisible to them. The mock self-test checks the procedure: a 0.3°
deadband in the mock is measured as 0.60° of backlash, as expected.

---

## 7) Findings from building and self-testing (act on these before the campaign)

1. **LeRobot RTC replans on queue depth, not on `execution_horizon`.** A new inference starts
   when the queue holds ≤ `--inference.queue_threshold` actions (default **30**).
   `execution_horizon` (10) is only the length of the RTC guidance prefix. With SmolVLA's
   50-action chunk, that means about 20 actions executed per chunk and a nominal
   **1.5 Hz** replan. The self-test measured 1.62 Hz and 18.5 executed actions per chunk.
   The deploy guide's "replans every 10 actions (≈ 0.33 s)" would be 3 Hz. For a chunk of 30
   or fewer (GR00T), a threshold of 30 means back-to-back inference. **Consequences:**
   - `queue_threshold` is a mandatory control-stack field.
   - It is the real replanning knob for the as-deployed vs matched estimands.
   - The deploy guide should be corrected.
2. **RTC's conditioning delay carries over between trials.** LeRobot conditions each chunk on
   the **maximum** of the last 100 measured latencies. That tracker lives as long as the RTC
   thread and is not cleared by `engine.reset()`. In the self-test, the slow first warm-up
   inference set `requested_delay` = 15 steps while trials measured 4–8.
   - Trial N's behaviour therefore depends on the latency history of trials N−1, N−2, …
   - Both values are recorded per inference (`requested_delay`, `measured_delay`).
   - Next iteration: restart the engine per trial, or reset the tracker.
3. **Sync chunked execution acts on old observations.** With SmolVLA sync (50 actions per
   forward), median action staleness was about **0.9 s** (p95 1.7 s), against 0.55 s under
   RTC. Sync looks fine on latency (no starvation, 2% tick overruns) while acting on stale
   observations. This is the quantity benchmark.md §4.2 said was missing. Expect it to matter
   for failure composition.
4. **Guided RTC costs forward time.** SmolVLA's forward pass was ~130 ms sync vs ~190 ms
   (p95 ~280 ms) under guided RTC on the same GPU. Compare across modes on `forward_ms`, never
   on open-loop span-C numbers.
5. **Calibration path.** In the installed LeRobot, SO-100 and SO-101 share one class, and the
   calibration file is `~/.cache/huggingface/lerobot/calibration/robots/so_follower/<id>.json`,
   not the `so101_follower/` path in the deploy guide. Provenance finds it in either place.

---

## 8) Known limitations of v0.1

- **Single site, single task.** No D1 round robin, no site-effect model. All Tier C numbers
  are site-local.
- **Path B (Isaac-GR00T native server) is not supported.** It needs an `InferenceEngine` that
  calls the ZMQ server, which would also produce the first network spans.
- **One config per process.** Interleaving happens at block level through `plan`, not
  trial by trial.
- **Operator input is line-based** (letter + Enter), so stop times include the operator's
  reaction time. Time-to-completion is coarse, about ±1 s.
- **No inter-rater statistics yet.** Scores from several scorers are stored; agreement
  (Krippendorff's α / weighted κ) is not computed.
- **D5 is encoder-only.** No external reference, no grasp reliability, no hand-eye residual.
- **Energy is GPU-board only.** No whole-system meter.
- **`warmup` resets RTC state**, but the RTC latency tracker survives (finding 2).
- **No roofline** (D6). Raw latencies still mix model, hardware and eager-PyTorch overhead
  (benchmark-actions.md §1.6).

## 9) Next iterations (proposed order)

| # | Work | Actions | Why next |
|---|---|---|---|
| 1 | Pilot session: 10–20 trials per config on the three VLAs + ACT; admit or rescope the task by the 20–80% band | B3, A4 | First real numbers; tells us if the pilot task can discriminate at all |
| 2 | Agreement script on double-scored trials (weighted κ for the rubric, α for modes, separate numerator/denominator agreement for recovery) | C3, C5 | Annotator reliability gates every failure/recovery claim |
| 3 | Per-trial engine restart (or tracker reset); `queue_threshold` sweep | A3, E5 | Removes finding 2's carry-over; turns finding 1 into a measured curve |
| 4 | VLA-Perf configs for SmolVLA/Pi0.5/GR00T on this GPU; roofline columns in the report | D6 | Explains the latency ranking before any latency campaign |
| 5 | Frozen open-loop set + report, re-using `scripts/open_loop_eval*.py` | C4 | Tier A cross-site check at no robot cost |
| 6 | Pre-registered analysis (paired bundles, ordinal model, sequential stopping) as code over `report.json` | C2 | Needed before results are cited |
| 7 | Isaac-GR00T ZMQ engine with network upload/download spans; latency injection | B1, E5 | Placement / async-staleness question |
| 8 | Second site: copy `bench/sites/pilot`, run self-test + fingerprint + reference config | A2, D1, D5 | Starts the round robin |
| 9 | Schema versioning + change log; registry beyond a directory tree | F2, B2 | Before results accumulate across sites |

## 10) Tests

```bash
pip install pytest   # not in the LeRobot venv by default
python -m pytest tests/test_aiet_bench.py -q
```

13 tests cover:
- Wilson intervals, checked against benchmark.md §6.1
- jitter summaries
- dictionary enforcement
- score parsing and the multi-label + primary flow
- bundle seeding and balance
- schedule counterbalancing
- config → LeRobot flag translation
- deadline and replanning definitions
- RTC chunk provenance against LeRobot's real `ActionQueue` (replace and append modes, concurrent stress)

The end-to-end path is covered by the mock self-test (§4.1).
