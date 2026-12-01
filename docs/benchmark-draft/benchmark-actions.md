# AIET common benchmarking framework — action plan

- **Deliverable:** A common framework for comparing AI models, computational resources
  and approaches, and task-execution performance across **PHY, NU, and FAMU**, using
  consistent metrics, protocols, and procedures for **performance, computational
  efficiency, robustness, and reproducibility**.
- **Audience:** Program leads and testbed engineers. Metric rationale, measurement spans,
  estimand design, and statistical power remain in [benchmark.md](./benchmark.md) (in the same directory).
- **Emphasis:** Physical-hardware metrics: embodiment noise, execution stability,
  failure structure, and recovery. Compute and fidelity metrics remain in scope.
- **Status:** Plan, v3. No action has started. v3 adds the inference-performance prior
  art (VLA-Perf modelling, §1.3; measured edge-to-cloud scaling, §1.4) and actions D6
  and E5.

---

## 1) The problem this framework has to solve

### 1.1 Three sites make this a measurement-systems problem

A three-site benchmark is a **measurement-systems** problem: a PHY result of 72% versus
NU at 58% may reflect the model, robot, GPU, operator, lighting, or object set. The
framework therefore uses **interlaboratory (round-robin) studies** and ISO 5725's split
between **repeatability** (same-site reruns) and **reproducibility** (different-site
runs), reporting reproducibility with a confidence interval.

### 1.2 Prior art on the task-execution side: SO-101 failure and recovery

Yu & Qiu, *Benchmarking Vision-Language-Action Models on SO-101: Failure and Recovery
Analysis* (arXiv:2606.08881), provides the closest prior art: a standardized real-world
SO-101 benchmark with four tasks, four policies (π0.5, SmolVLA, Wall-X, ACT), 100
demonstrations per task, 20 trials per model-task pair, and 320 hardware episodes. A copy
is in this directory. Three findings shape this plan:

**(a) Success rate alone is a weak instrument; recovery separates policies far better.**

| Policy | Avg success | Recovery rate |
|--------|-------------|---------------|
| ACT | 33.75% | 6.45% |
| SmolVLA | 32.50% | 3.23% |
| Wall-X | 51.25% | 20.51% |
| π0.5 | 56.25% | 30.77% |

Success spans 1.7×; **recovery spans 9.5×**, making recovery cheaper to resolve at a
fixed trial budget. At 20 trials, the authors identify the ACT-vs-SmolVLA success gap
(33.75% vs 32.50%) as noise, unlike their recovery gap.

**(b) Execution failures dominate.** Grasp instability and repetition loops occur in
>91% of failed episodes for every policy; success and latency alone cannot expose this.

**(c) Task difficulty must be calibrated or the task yields no information.** Their
per-task success ranges:

| Task | Range across policies | Discriminative? |
|------|----------------------|-----------------|
| Pen Transfer | 70–95% | Weak — near ceiling |
| Selective Color Sorting | 0–10% | **None — floor effect** |
| Multi-Object Packing | 10–55% | **Strongest** |
| Precision Pen Placement | 45–80% | Good |

Color Sorting consumed 80 hardware episodes without separating policies, motivating A4.

### 1.3 Prior art on the compute side: VLA-Perf

Jiang, Clemons, Sankaralingam & Kozyrakis (NVIDIA Research), *How Fast Can I Run My VLA?
Demystifying VLA Inference Performance with VLA-Perf* (arXiv:2602.18397), is the
compute-side counterpart to Yu & Qiu. A copy is in this directory. It measures **latency
and throughput only, never task success**, and assumes every model is accurate enough.

**What it provides:**

| Asset | What it is | Use to us |
|-------|-----------|-----------|
| **VLA-Perf** ([NVlabs/vla-perf](https://github.com/NVlabs/vla-perf), open source) | Roofline model. Each operator costs `max(FLOPs / peak FLOP/s, bytes / mem BW)`; network transfers cost `latency + bytes / BW`; end-to-end latency is the sum over components and transfers | Predicts latency for any model × GPU × placement × network **without that hardware**. This is the basis of D6 |
| **Fidelity calibration** | An optimized Triton π0 on an RTX 4090 reaches **73–83% of roofline** (1–3 cameras; Ma et al., arXiv:2510.26742) | A benchmark for what "well-implemented" means |
| **Hardware and network tables** | Peak FLOP/s and memory bandwidth for Jetson Thor, RTX 4090, A100, H100 and B100. Bandwidth and RTT for Ethernet 1G/10G, WiFi 6/7, 4G/5G and two cloud paths | Starting values for site profiles (A2) and placement studies (E5) |
| **Metric definitions** | Latency runs from observation to action received by the robot. Throughput is in Hz at batch 1 and can exceed 1/latency under async. Robot execution and sensing are excluded | These map onto our spans (benchmark.md §2) and let us add network spans (B1) |

**Takeaways relevant to this plan.** All are model predictions, not hardware measurements.

| # | Finding | Consequence here |
|---|---------|------------------|
| 2 | The action expert is **memory-bound on every GPU**; the vision encoder and VLM are compute-bound except on Jetson Thor (LPDDR, 270 GB/s), where everything is memory-bound | FLOPs alone cannot rank efficiency. Report bytes moved and the roofline (D3, D6) |
| 3 | Latency of each component scales roughly linearly with its parameter count | A model that is several times larger yet faster points to an implementation gap, not a model property (§1.6) |
| 6 | **Denoising steps** scale action-expert latency linearly (10→50 steps ≈ 2.15× end-to-end). A 5× larger chunk adds only ~11% | Denoising steps become a mandatory `control_stack` field (A3). Chunk size is not a latency lever |
| 9 | Server-side inference, even on a consumer GPU over WiFi, beats on-device Jetson Thor unless the network is very poor (4G, distant cloud) | Placement and network path are site variables that must be recorded (A2) |
| 10 | Splitting VLM-on-server and action-expert-on-device is usually slower than device-only, because of the KV-cache download (12–258 ms) | Deprioritize split inference |
| 11, 15 | Async inference raises throughput 2.6–14× over slow networks but **does not reduce latency**. The authors leave open whether the extra staleness hurts task success | **This is an open question our closed-loop harness can answer** (E5) |
| 13 | Jetson Thor runs π0 at ~19 Hz. 100 Hz needs model-level changes | Edge-target results will sit in a different latency regime from workstation results |

**Limits of what it can tell us.** Rooflines are optimistic upper bounds. Fidelity was
validated against one implementation of one model. ACT-style non-VLM policies need
hand-written configs. It does not model sensing, preprocessing, serial I/O or actuation
(our spans A, B, D, E, F), and it predicts nothing about success, failure or recovery.
It informs the CE dimension only.

### 1.4 Prior art on measured edge-to-cloud scaling

Taherin, Lin, Akbari, Akbari, Zhao, Chen, Kaeli & Wang (Northeastern University and
EmbodyX), *Cross-Platform Scaling of Vision-Language-Action Models from Edge to Cloud
GPUs* (GLSVLSI '26, doi:10.1145/3787109.3816400). A copy is in this directory.
VLA-Perf predicts; this paper **measures**. It covers seven model configurations
(OpenVLA, SpatialVLA and OpenVLA-OFT, plus the authors' own VOTE ×3 and QwenVLA). They
run on a Jetson AGX Orin at four power modes and on four datacenter GPUs (H100, A100,
A6000, V100). Success is reported separately, on the LIBERO simulator.

If the program's NU site is this group, it already owns this hardware and a timing
harness (open question, §7).

**What it provides:**

| Asset | What it is | Use to us |
|-------|-----------|-----------|
| **Measured latency / throughput / peak-memory grid** | 7 configs × (Orin at 4 power modes + 4 datacenter GPUs) | A second, independent validation set for D6. Orin is not in VLA-Perf's hardware tables |
| **Orin power-mode table** | TPC count and GPU, CPU and memory clocks at 15 W, 30 W, 50 W and MAX | Power mode becomes a recorded hardware setting on edge targets (A2, A3) |
| **Microbenchmark protocol** | Untimed warm-up, then 100 consecutive inferences on one 224×224 image with a fixed prompt | Close to what B1/D3 need. We extend it with tails, intervals and energy |

**Findings relevant to this plan:**

| Finding | Consequence here |
|---------|------------------|
| H100 latency is **~10× lower** than Orin at MAX. The gap is 4.8× (QwenVLA) to 8.5× (VOTE-MLP4) and widens for larger backbones | Edge-target results sit in a different regime. Recompute the matched point per target (benchmark.md §3.3) |
| Throughput falls **non-linearly with power budget**. The 50 W → 30 W step, where GPU TPCs drop from 8 to 4, costs the most. Small models keep more of their MAX throughput | Power mode is a configuration variable, not a deployment detail. Record it (A2, A3) and sweep it on edge targets (D3) |
| **Model ranking is preserved** across every GPU and power mode | Supports ranking on the workstation and confirming on the edge (benchmark.md E1 Stage 3), **for latency only**. Success under edge latency still has to be measured |
| **Orin at MAX (55.6 Hz, VOTE-MLP4) beats a V100 (32.3 Hz)** | "Edge" vs "datacenter" is not a usable hardware category. Record device model and generation (A2) and normalize through D6 |
| Peak memory is set by backbone and vision encoder; action-head changes are negligible | Memory is predictable from the model config |
| Larger chunks / fewer action tokens raise throughput at ≤2.9 points LIBERO cost | Simulation evidence only. It says nothing about SO-101 |

**A definitional conflict the framework must settle.** This paper defines throughput as
**actions per second** (actions per chunk ÷ latency). VLA-Perf uses **inferences per
second**. Actions/s grows with chunk size even when latency is flat (VLA-Perf
Takeaway 6), and it counts predicted actions the robot may never execute. A1 fixes the
definitions (§2).

**Limits of what it can tell us.**
- Success comes from simulation and is measured separately from latency, so the paper
  says nothing about how latency affects success.
- Latency is mean-only, with no tails, jitter or intervals.
- Power is capped but never measured, so no energy figures.
- Inputs are a single camera on eager PyTorch 2.3, with no pre/post-processing and no
  network.
- Two of the five models are the authors' own.

A back-of-envelope roofline for their OpenVLA-on-H100 figure (7.36 Hz ≈ 136 ms, against
roughly 35 ms for prefill plus 7 sequential decode tokens on a 7B model) suggests
**~25% of roofline**. That is the same eager-stack gap our own numbers show (§1.6).

### 1.5 The consequences for this plan

1. **A shared reference configuration must run at all three sites** (D1) — the only
   instrument that estimates site effects.
2. **Not every metric travels between sites, and the framework must say which do** (§2).
3. **Physical embodiment must be measured, not assumed** (D5): actuator noise, joint
   backlash, control latency, trajectory jitter, positional repeatability, and hand-eye
   calibration otherwise become site effects indistinguishable from model differences.
4. **Failure structure and recovery are first-class outputs** (A6, C5, E3), not
   anecdotes in a discussion section.
5. **Raw latency measures the software stack as much as the model.** A roofline
   prediction for every configuration on every site's hardware (D6) separates model,
   hardware and implementation. It is the portable reference that a raw millisecond
   figure lacks.
6. **Inference placement, network path and sync/async mode are part of the configuration**
   (A2, A3, E5). They change latency by orders of magnitude, and the link between async
   staleness and task success is unmeasured.
7. **On edge targets, power mode and device generation are part of the hardware
   configuration** (A2, D3), and **"throughput" needs one definition** (A1). Without
   both, two sites can report incompatible numbers for the same model.

### 1.6 Inherited baseline

The natural pilot is the characterized SO-101/LeRobot stack: four policies, one
pick-and-place task, and 50 episodes. Latency and open-loop error for three policies are
in `artifacts/` and [benchmark.md §1](./benchmark.md). Key gaps:

- **Accuracy and latency rankings are opposite**, and neither is validated against task
  success.
- **It has no closed-loop success measurement at all** — and no failure or recovery
  measurement either. Across three sites this is the largest gap the plan closes (B3).
- **Our latency numbers are probably far from the hardware's limit.** VLA-Perf's roofline
  for a 2-camera π0 on an RTX 4090 is 22.5 ms. Our Pi0.5 measures **256 ms** with two
  cameras. Scaling for a workstation card with ~0.6× the 4090's memory bandwidth (the RTX
  5000 Ada on this machine) still puts the roofline near 40 ms, so we reach roughly
  **≤15% of roofline**, against 73–83% for an optimized implementation. GR00T N1.7
  (3B, 65.7 ms) also runs faster than SmolVLA (0.45B, 118.7 ms), which contradicts
  Takeaway 3. **Today's latency ranking most likely reflects eager-PyTorch implementation
  differences, not the models.** Denoising-step counts and image token counts also differ
  between the three policies and are not recorded. The timing JSONs do not record the GPU
  model either, so the hardware attribution is an assumption. D6 resolves this first, at
  no robot cost.

---

## 2) Comparability tiers

Every metric dictionary entry (A1) carries exactly one comparability tier.

| Tier | Meaning | Cross-site use |
|------|---------|----------------|
| **A — Invariant** | Identical by construction, independent of site hardware and operators | Compare directly, no caveat |
| **B — Normalizable** | Comparable after a declared normalization or alongside mandatory context | Compare with the normalization applied |
| **C — Site-conditional** | Confounded with site; meaningful only relative to that site's anchor | Never compare raw; route through the site-effect model (D4) |

Provisional assignment (finalized in A1):

| Metric | Tier | Why |
|--------|------|-----|
| Model parameters, FLOPs per inference | A | Property of the model |
| Open-loop error on the frozen shared set (A5-normalized) | A | Same data, same code, no robot |
| Per-horizon error growth | A | Same |
| Dataset / checkpoint digests | A | Definitional |
| **Pose repeatability, backlash, tracking error, hand-eye residual** | **A/B** | **Physical property of the cell, measured by a fixed procedure independent of any policy (D5)** |
| Roofline-predicted latency (VLA-Perf) | A | Function of model config and published hardware spec only (D6) |
| Inference latency, jitter, peak memory | B | Needs hardware ID, runtime/software stack, microbenchmark scale (D3) and roofline (D6) |
| **Roofline efficiency** (measured / roofline) | **B** | **Cancels most of the hardware difference; what remains is implementation quality (D6)** |
| Inference rate at batch 1 (Hz) | B | Equals 1/latency only for synchronous inference; needs the sync/async mode (A3) |
| Executed-action rate (Hz) | C | Depends on the site's control rate and execution horizon (A1, A3) |
| Network transfer latency | C | Property of the site's link and placement; record it, never compare it raw (A2, B1) |
| Energy per inference | B | Needs stated measurement boundary |
| Compute utilization | B | Needs device class and contention context |
| **Failure-mode distribution** | **B** | **Shape of the distribution travels better than absolute rates; needs identical taxonomy + annotation protocol (A6, C5)** |
| **Recovery rate** | **B/C** | **Ratio form cancels some site difficulty; still needs a common recovery-opportunity definition** |
| Task success rate, graded progress | C | Robot, operator, lighting, object set all differ |
| Time to completion | C | Plus embodiment speed limits |
| Deadline-miss rate | C | Depends on site compute *and* site control rate |
| Robustness retention | C→B | Relative retention travels better than absolute success |
| Energy per successful completion | C→B | Tier B numerator over a Tier C denominator; report with the anchor |

- **Tier A metrics are the backbone.** They are cheap, need no robot, and disagreement
  between sites is a bug that must be resolved before trusting Tier C results (C4).
- **A Tier C metric shown cross-site without its anchor caveat is a reporting defect**,
  enforced in F3.
- **Physical-cell metrics are Tier A/B:** a fixed, policy-independent mechanical
  procedure makes them portable and able to explain, not merely estimate, site effects.

---

## 3) Action register

Each action states the work, its contribution, the artifact produced, and how we know it
is done. Dependencies use action IDs.

**Contributes to**: **P** performance · **CE** computational efficiency · **R**
robustness · **Rp** reproducibility · **X** cross-site comparability.

---

### Group A — Harmonization: common definitions

#### A1 — Metric dictionary with comparability tiers
- **Work:** One normative dictionary of every metric the program reports. Per metric:
definition, unit, measurement span, recording method, mandatory context, confounds, and
**comparability tier** (§2).
- **Contributes to:** P · CE · R · Rp · X — backbone artifact; every other action
references it.
- **Output:** `metrics/dictionary.md` + `metrics/schema.json`.
- **Acceptance:** Every metric any site reports resolves to exactly one entry. A metric
with no entry cannot appear in a program report.
- **Note:** [benchmark.md §4](./benchmark.md) supplies the single-site definitions for the
timing, resource, control-coupling and task-outcome families. A1 generalizes and tiers
them, and adds the physical-cell family (D5) and the failure/recovery family (A6).
- **Throughput definitions (required):** **inference rate** (inferences/s at batch 1);
**executed-action rate** (execution horizon × inference rate, capped by the control
rate). **Predicted-action rate** (chunk size ÷ latency, the definition in §1.4's paper)
may appear only when labelled as such, because it rewards chunk size the robot does not
use.

#### A2 — Site profile specification
- **Work:** A machine-readable profile each testbed publishes and keeps current:
embodiment, kinematics, action/observation spaces, camera rig, compute, power-measurement
capability, task inventory, dataset inventory, reset capability, operator model, **the
measured embodiment-noise fingerprint from D5**, and the **inference placement and
network path**: on-device, edge server or cloud; link type; and measured RTT and
upload/download bandwidth, in VLA-Perf's `NetworkConfig` form. Inference devices are
recorded by **exact model and generation**, never by class ("edge", "datacenter").
Jetson-class devices also record their **power mode** (`nvpmodel`) and clocks.
- **Contributes to:** X · Rp — makes heterogeneity explicit and versioned instead of tacit.
- **Output:** `sites/{phy,nu,famu}/profile.yaml` + schema.
- **Acceptance:** All three validate and are referenced by ID from every result record.
Profile changes are versioned (F2) and force re-anchoring (D1).

#### A3 — Control-stack specification and the two estimands
- **Work:** Adopt the two-estimand design from [benchmark.md §3](./benchmark.md): every
comparison reports **as-deployed** (each configuration at its own best safe settings —
primary) and **matched** (common settings within a comparison block — secondary, for
attribution). Specify the stack that must be fixed and logged: execution horizon,
prediction horizon, temporal ensembling, queue/go threshold, smoothing, observation-age
policy, blocking behaviour, timeout, **denoising steps** (the dominant latency knob for
diffusion/flow policies; VLA-Perf Takeaway 6), **sync vs async inference**, **inference
placement**, **runtime** (eager, `torch.compile`, TensorRT, custom kernels), and on
Jetson-class targets the **power mode**.
- **Contributes to:** P · CE · X — the documented failure mode is OpenVLA's Appendix D.4,
where int8 reads 58.1% or 74.4% *from the same weights* depending only on whether the
controller was equalized.
- **Output:** `protocols/control-stack.md`; mandatory `control_stack` block per record.
- **Acceptance:** No result enters the registry (B2) without a complete `control_stack`.
- **Depends on:** A1.
- **Multi-site caveat:** "Matched" is definable only within a comparison block; the common
feasible replanning rate differs per site. Where embodiments differ in native prediction
horizon, no comparison is ever fully matched — state the residual mismatch.

#### A4 — Execution-centric task suite
- **Work:** Organize tasks by the **execution property they probe, not assumed semantic
  difficulty**. As the SO-101 paper notes, semantically complex tasks "may sometimes be
  solved through learned visuomotor correlations." Include at least:

| Dimension | What it probes | Reference task |
|-----------|----------------|----------------|
| **Control fidelity** | Low-level grasp and transport execution | Pen Transfer |
| **Grounding robustness** | Language-conditioned selection under distractors | Selective Color Sorting |
| **Temporal consistency** | Long-horizon stability and error accumulation | Multi-Object Packing |
| **Embodiment-noise robustness** | Fine positional/contact tolerance | Precision Pen Placement |

- **Task specification:** Initial-state distribution, success predicate, **ordered
  progress rubric**, timeout, reset, permitted intervention, and **recovery-opportunity
  definition** (C5). Designate **anchor tasks** runnable at multiple sites.
- **Contributes to:** P · R · X — execution properties transfer across heterogeneous
  embodiments better than task names.
- **Output:** `tasks/<task-id>.md`; `tasks/anchor-matrix.md`.
- **Acceptance:** Admit a task only if pilot success is in the **20–80% band**; re-scope
  or drop floor/ceiling tasks. Selective Color Sorting's 0–10% range separated nothing
  after 80 hardware episodes.
- **Depends on:** A2.

#### A5 — Embodiment and action-space normalization
- **Work:** Define how robot-specific quantities are reported so they mean the same thing
across embodiments: joint error normalized by calibrated range; end-effector error in
metres where forward kinematics exists; gripper state as a normalized scalar. State
explicitly what is **not** normalizable and stays site-local.
- **Contributes to:** X — without this, "MAE of 4.8°" at two sites are not the same
measurement.
- **Output:** `metrics/normalization.md` + reference implementation in B1.
- **Acceptance:** The same recorded episode processed under two site profiles yields
normalized errors agreeing to floating-point tolerance.
- **Depends on:** A1, A2.
- **Branch:** If sites share an embodiment this is small. If not, end-effector-space error
becomes the primary cross-site fidelity metric and this action grows substantially.

#### A6 — Failure taxonomy and semantic/execution decomposition
- **Work:** Adopt and *repair* the SO-101 paper's failure taxonomy. Four modes:

| Mode | Definition |
|------|-----------|
| **Grasp instability** | Failure to establish or maintain a stable grasp; slippage during manipulation |
| **Repetition loop** | Repeated or oscillatory action sequences making no meaningful progress |
| **State mismatch** | Policy acts on an internal task state inconsistent with the environment and does not detect it (e.g. transporting after a failed grasp) |
| **Precision misalignment** | Positioning/insertion accuracy insufficient under tight spatial constraints, despite otherwise correct execution |

Aggregate into **semantic-related** (state mismatch) and **execution-related**
(mean of grasp instability and repetition loop). Precision misalignment is reported
separately, not aggregated — it is task-specific rather than a general instability
pattern.

- **Specification defect to fix:** The paper claims one primary mode per failed trial,
  but ACT's 53 failed episodes carry 159 labels (**3.00 per failure**) and its Table 4 row
  sums to ~300%. Explicitly choose single-label (primary cause) or multi-label (all modes)
  annotation and match the statistic to that choice.

- **Contributes to:** R · P · X — exposes execution-related failures (>91% of failed
  episodes for every SO-101 policy) hidden by success and latency.
- **Output:** Dictionary entries in A1; `protocols/failure-taxonomy.md` with a decision
tree and worked examples per mode.
- **Acceptance:** Two annotators at different sites labelling the same recorded failures
agree within the C3 threshold.
- **Depends on:** A1, A4.

---

### Group B — Instrumentation: build once, ship everywhere

#### B1 — Shared telemetry and measurement library
- **Work:** One installable package implementing every Tier A and Tier B measurement:
timing spans A–E ([benchmark.md §2](./benchmark.md)), latency distribution including p99
and tail-excursion jitter, parameter counts, peak memory, utilization and **power
sampling**, deadline accounting against both deadlines, achieved-vs-nominal replanning
rate, **the D5 physical-cell procedures**, and, for server-side placement, **network
upload/download spans** plus batch-1 throughput reported separately from latency.
- **Contributes to:** CE · Rp · X — identical measurement code is the strongest available
guarantee that a number means the same thing at three sites.
- **Output:** `aiet-bench` package, versioned and pinned by digest.
- **Acceptance:** Self-test passes on all three sites' hardware; measured spans sum to the
end-to-end span within 2%.
- **Depends on:** A1, A3.
- **Scope note:** The inherited scripts time only span C and carry no memory, parameter,
energy or deadline instrumentation. B1 is new work.

#### B2 — Common results schema and registry
- **Work:** Define the result record — one per trial, one manifest per session — and stand
up a shared store. Each record carries site ID and profile version, config ID, model and
dataset digests, control-stack block, environment manifest (B4), bundle index, all
metrics, rubric score, **failure-mode labels, recovery events**, and artifact pointers.
- **Contributes to:** Rp · X — makes a result citable and re-runnable rather than a slide.
- **Output:** `schema/result.json`; registry service or versioned repository.
- **Acceptance:** All three sites write to it; any result is locatable by digest and
re-executable from its manifest alone.
- **Depends on:** A1, A2, A3, A6, B4.

#### B3 — Closed-loop evaluation harness
- **Work:** A common harness that executes a trial, applies the control stack, records
telemetry via B1, prompts the reset procedure, captures synchronized video, and emits a
B2 record. Site-specific robot I/O sits behind an adapter so the harness is shared.
Video capture is **mandatory, not optional** — it is the substrate for failure
annotation (C5) and blinded scoring (C1).
- **Contributes to:** P · CE · R · X — the instrument that produces every task-execution
number in the program.
- **Output:** `aiet-bench-harness` + per-site adapters.
- **Acceptance:** Runs a full session unattended-except-for-resets at the pilot site and
emits schema-valid records with usable video.
- **Depends on:** B1, B2, A4.
- **Critical path:** No closed-loop success, failure or recovery measurement exists
anywhere in the inherited stack. **This is the largest build item and gates every
performance and robustness result.**

#### B4 — Environment and provenance capture
- **Work:** Automatic capture of everything needed to reconstruct a run: container digest,
driver/CUDA/runtime versions, package lockfile, checkpoint digest, dataset version and
checksum, **calibration state and the most recent D5 fingerprint**, RNG seeds, and known
non-determinism sources.
- **Contributes to:** Rp — the reproducibility substrate; F1 measures against it.
- **Output:** `aiet-bench.provenance`; `environment.lock` per session.
- **Acceptance:** A manifest from one site reconstructs a byte-identical software
environment at another, or reports precisely which components could not be matched.
- **Documented limit:** Some non-determinism is irreducible — the GR00T
stack documents 5–6% run-to-run variance from non-deterministic image augmentation,
larger than many effects of interest. Record such sources so F1 can set honest
tolerances.

---

### Group C — Protocol: how a trial is run, annotated and analysed

#### C1 — Trial protocol
- **Work:** The SOP for a measurement session: fixed seeded **test bundles** of initial
conditions shared across all configurations in a comparison; randomized interleaving;
blinded scoring; warm-up and thermal management; a **reference configuration re-run at
session start, middle and end** as a drift check; mandatory per-trial logging.
- **Contributes to:** P · R · Rp · X — these controls are what make a limited-trial result
mean anything. Drift is first-order: published work varying only hardware moved pooled
success from 0.93 to 0.51, and thermal drift appears after roughly 8 hours of continuous
operation — inside a normal multi-configuration session.
- **Output:** `protocols/trial-sop.md`, bundle generator, blinded scoring tool.
- **Acceptance:** A session whose drift-check re-runs disagree beyond tolerance is flagged
and repeated.
- **Depends on:** A4, B3.

#### C2 — Pre-registered statistical analysis plan
- **Work:** Fix before collection: unit of analysis, primary endpoint, interval method
(**Wilson**, never Wald — Wald fails exactly at the near-0% and near-100% rates robot
evaluations produce), the mixed-effects site model (D4), multiplicity handling, any
sequential stopping rule, and the tie/indifference rule.
- **Contributes to:** P · Rp · X — pre-registration prevents the selection effects a
multi-stage, multi-site campaign invites.
- **Output:** `protocols/analysis-plan.md`, version-locked before Phase 3.
- **Acceptance:** Analysis code reproduces every published figure from registry data with
no analyst discretion.
- **Depends on:** A1, A4, A6.
- **Power:** At 50 trials per configuration, a two-arm comparison resolves roughly
  27-point differences against a 50% baseline, not 5-point ones. At 20 trials, the
  1.25-point ACT-vs-SmolVLA gap is uninterpretable. Weight endpoints toward recovery
  (9.5× observed range) and failure composition.
- **Must be encoded:** Selecting winners from noisy per-site results and reporting those
same observations as the final estimate is winner's curse. Confirmation uses a fresh
bundle.

#### C3 — Inter-rater reliability for scoring *and* failure annotation
- **Work:** A shared calibration set of recorded rollouts spanning all rubric levels **and
all failure modes**. Every scorer/annotator at every site labels it; compute agreement
(Krippendorff's α, or quadratic-weighted κ for the ordered rubric); set a qualification
threshold; re-qualify on schedule and whenever the rubric or taxonomy changes.
- **Contributes to:** P · R · Rp · X — with graded human scoring and human failure
annotation, the annotator is part of the instrument. Published work with a rubric *and*
QA still found ~2.3% grader discrepancy; unmeasured, that is indistinguishable from a
site effect.
- **Output:** `protocols/scoring-calibration/`; per-annotator qualification record.
- **Acceptance:** All active annotators meet threshold on both the rubric and the
taxonomy; agreement reported alongside every cross-site result.
- **Depends on:** A4, A6.
- **Annotation risk:** Distinguishing repetition from slow progress, or state mismatch
  from grasp instability, requires the A6 decision tree and measured agreement.

#### C4 — Shared frozen open-loop evaluation set
- **Work:** Freeze a versioned, checksummed evaluation dataset any model can be scored on
at any site with no robot time. Standard report: overall and A5-normalized per-joint
error, per-horizon error growth, timing and resource blocks.
- **Contributes to:** CE · X · Rp — the cheapest cross-site instrument and the only
**Tier A** fidelity measurement; runs without a robot.
- **Output:** `datasets/eval-frozen-v1/` + manifest; report generator.
- **Acceptance:** The same checkpoint scored at two sites produces identical metrics to
numerical tolerance. **Any disagreement is a stack bug and must be resolved before any
closed-loop cross-site claim.**
- **Depends on:** A1, A5, B1.
- **Screening gate only:** Open-loop error is an unreliable cross-family proxy. In the
  SO-101 results, π0.5 and Wall-X differ by 5 success points but 10 recovery points;
  ACT and SmolVLA are tied on success but differ 2× on recovery. C4 detects broken
  checkpoints and stacks; it does not select models.

#### C5 — Failure and recovery annotation protocol
- **Work:** Operationalize A6 into a repeatable procedure. Define precisely, with worked
video examples: what constitutes a **recovery opportunity** (an intermediate execution
failure from which continuation is still possible), what counts as a **successful
recovery** (valid task state restored and progress resumed **without external
intervention**), the annotation decision tree, the labelling scheme (single- vs
multi-label, per A6), and the timeout and intervention rules that bound an episode.
- **Contributes to:** R · P · X — recovery rate is only comparable across sites if
"opportunity" means the same thing everywhere. It is a ratio, and the denominator is the
subjective part.
- **Output:** `protocols/failure-recovery-annotation.md`; annotation tool integrated with
the B3 video capture.
- **Acceptance:** Cross-site annotator agreement on both the numerator and the
**denominator** meets the C3 threshold. Denominator agreement is reported separately —
it is the weaker of the two and the one that silently breaks comparability.
- **Depends on:** A6, B3, C3.
- **Denominator controls:** Annotator judgment affects whether recovery is Tier B or C.
  Policy quality also changes opportunity count and composition: SO-101 models had
  **26–39 opportunities** across 80 episodes; π0.5 had 8/26 = 30.77%, versus Wall-X at
  8/39 = 20.51%. Condition comparisons on the failure mode and stage that created each
  opportunity, as required by E3.

---

### Group D — Cross-site comparability

#### D1 — Reference configuration and round-robin
- **Work:** Designate a **reference configuration** — one checkpoint, one task, one
control stack, one bundle definition — and run it to full trial count at all three sites
under C1. Repeat on a fixed cadence and after any site-profile change.
- **Contributes to:** X · Rp — **the keystone action.** The only measurement that
estimates the site effect, and therefore the only thing licensing any cross-site
comparison.
- **Output:** `results/round-robin/<date>/` and site-effect estimates.
- **Acceptance:** Three complete sessions with drift checks passing and annotator
agreement above threshold.
- **Depends on:** A2, A3, A4, B3, C1, C2, C3, C5, D5.
- **Task choice:** Use a task in the 20–80% band (A4). A reference task at the
floor or ceiling cannot resolve a site effect any more than it can resolve a model
effect.
- **Embodiment branch:** If sites share an embodiment, one checkpoint runs everywhere
and site effects are directly estimated. If not, each site runs its nearest-equivalent
task with a site-local reference policy, and cross-site comparison becomes *relative to
each site's own anchor* — a weaker but valid claim that must be stated as such.

#### D2 — Repeatability and reproducibility decomposition
- **Work:** From D1 and deliberate same-site repeat sessions, decompose total variance
into within-session, between-session-same-site (**repeatability**) and between-site
(**reproducibility**) components. Publish each with intervals and set ceilings.
- **Contributes to:** Rp · X — converts reproducibility into a reported number, which is
what the deliverable asks for.
- **Output:** `results/variance-components.md`, refreshed each cycle.
- **Acceptance:** Components estimated with stated intervals; a documented ceiling and an
escalation path when exceeded. A defensible starting target is a between-site SD of
≤10 points on the reference configuration, to be revised after the first cycle.
- **Depends on:** D1.
- **Per-endpoint reporting:** Variance components differ by metric. Expect success rate to
carry the largest site variance and Tier A open-loop metrics the smallest; recovery
rate's position between them is an open empirical question this action answers.

#### D3 — Compute normalization and energy accounting
- **Work:** Make computational efficiency portable across unlike hardware in three layers:
(i) **always** report raw latency/memory/utilization with hardware ID; (ii) run a
standard **compute microbenchmark** at each site for a common throughput scale;
(iii) report hardware-independent quantities — parameters, FLOPs per inference, bytes
moved, **energy per inference (J)** and **energy per successful completion (J/success)**;
(iv) on edge targets, a **power-mode sweep** (15 W → MAX on Orin-class devices), because
throughput falls non-linearly with the power budget (§1.4).
- **Contributes to:** CE · X — raw latency is meaningless across different GPUs. **Energy
per successful completion is the most portable efficiency metric available here**: it
folds latency, utilization and outcome into one number and is the honest way to weigh a
fast-but-failing configuration against a slow-but-reliable one.
- **Output:** `metrics/compute-normalization.md`; microbenchmark in B1; per-site
power-measurement SOP.
- **Acceptance:** Microbenchmark run at all three sites; energy reported with a stated
measurement boundary — GPU-only telemetry and whole-system inline metering are **not
interchangeable** and must be labelled. A power **cap** is a setting, not a
measurement: energy must be metered, never inferred from the mode.
- **Depends on:** A1, A2, B1.
- **Caveat:** Parameter count explains at most ~15% of cross-architecture latency
variance; report it as a descriptor, never an efficiency proxy. FLOPs alone are no
better: action experts are memory-bound on every GPU and whole VLAs are memory-bound
on Jetson-class LPDDR. D6 combines FLOPs and bytes with the hardware spec.

#### D5 — Embodiment noise characterization *(physical-cell microbenchmark)*
- **Work:** The physical counterpart to D3. A fixed, policy-independent mechanical
procedure run at every site on a schedule, producing an **embodiment fingerprint**
stored in the site profile (A2) and in every session manifest (B4). Following ISO 9283
conventions for industrial manipulator performance where applicable:

| Measurement | Procedure | Why it matters on physical hardware |
|---|---|---|
| **Pose repeatability** | Command one pose N times from a fixed approach; measure spread | The floor on any precision task; directly bounds Precision-Placement-style performance |
| **Pose accuracy** | Commanded vs achieved pose | Systematic offset that a policy trained elsewhere will not expect |
| **Backlash / hysteresis** | Approach the same pose from opposing directions; measure the gap | A named SO-101 noise source; drives grasp misalignment |
| **Joint tracking error** | Execute a standard trajectory; compare commanded vs achieved | Distinguishes a bad policy from a bad servo |
| **Trajectory jitter** | Repeat the standard trajectory; per-timestep dispersion | Execution instability independent of the policy |
| **Control latency** | Command issue → motion onset | Completes the end-to-end span (span F in benchmark.md §2) that software timing cannot see |
| **Hand-eye calibration residual** | Reprojection error against a fixture | Mismatch between what the camera sees and where the arm goes |
| **Grasp reliability** | N repeated grasps of a standard object at a fixed pose | Isolates gripper/pad condition from policy skill |

- **Contributes to:** R · X · Rp — makes physical-world comparison defensible by
  explaining site effects, detecting fingerprint drift before campaigns, and separating
  hardware faults from model regressions.
- **Output:** `protocols/embodiment-characterization.md`; fixture bill of materials;
`aiet-bench` implementation; `sites/*/fingerprint-<date>.json`.
- **Acceptance:** Fingerprint measured at all three sites, repeated at a defined cadence
and after any mechanical change, calibration, or part replacement. Drift beyond a stated
tolerance forces re-anchoring (D1) and invalidates comparisons spanning the change.
- **Depends on:** A2, B1.
- **Analysis use:** Enter fingerprint terms as D4 covariates; if pose repeatability
  explains between-site success variance, remediate the cell rather than the model.

#### D4 — Site-effect model
- **Work:** Specify the model behind every cross-site statement: a mixed-effects /
hierarchical model with site as a random effect, task difficulty as a latent term
anchored by D1, **embodiment-fingerprint terms (D5) as covariates**, and configuration
as the fixed effect of interest. Define what it may and may not claim.
- **Contributes to:** X · P — how a defensible "model A beats model B across the program"
sentence gets written.
- **Output:** `analysis/site-model.md` + implementation.
- **Acceptance:** Recovers known effects on simulated data; **refuses to extrapolate to
unanchored site–task pairs** rather than silently producing an estimate.
- **Depends on:** C2, D1, D5.
- **Endpoint coverage:** The model must handle the ordered rubric (ordinal, not Gaussian),
the binary success endpoint, and the recovery ratio with its annotator-dependent
denominator. These are three different likelihoods; C2 specifies each.

#### D6 — Analytical performance model and roofline efficiency
- **Work:** Adopt VLA-Perf (§1.3) as the program's analytical latency model. Write and
  version a model config for every policy in the program (SmolVLA, Pi0.5 and GR00T N1.7
  map onto its vision encoder / VLM / action-expert structure; ACT needs a hand-written
  config). Write a hardware config for every site's inference device and a network config
  from each site's measured link (A2). Add Jetson AGX Orin hardware configs per power
mode from §1.4's spec tables. For every measured configuration report:
  (i) **roofline-predicted latency** (Tier A); (ii) **roofline efficiency** = roofline /
  measured (Tier B); (iii) the compute- vs memory-bound classification per component.
- **Contributes to:** CE · X — the efficiency layer D3 is missing. Raw milliseconds from
  unlike GPUs cannot be compared. Roofline efficiency can, and a low value points to the
  fix (software, not model or hardware). It also prices hardware, placement and network
  options **before** any trial time is spent on them.
- **Output:** `perf-model/` (VLA-Perf configs per model, device and site link, pinned to
  a VLA-Perf version); roofline columns added to the C4 report.
- **Acceptance:** Every Tier B latency in the registry carries its roofline prediction.
  The three existing workstation measurements (§1.6) are explained: each one's gap is
  either closed or attributed to a named cause (eager-mode overhead, denoising steps,
  image tokens, pre/post-processing inside the timer). D6's predictions are also checked
  against the measured Orin/H100/A100/A6000/V100 grid in §1.4, which gives a second,
  independent fidelity estimate beyond VLA-Perf's single π0 validation.
- **Depends on:** A1, A2, A3, B1.
- **First step (days, no robot):** Run VLA-Perf for Pi0.5, SmolVLA and GR00T N1.7 at the
  recorded denoising steps and camera count on the workstation GPU. Then compare against
  `artifacts/eval*/` timings and add the GPU model to the timing JSON. If efficiency is
  ≤20%, the E1 Stage 3 / E3 latency results in benchmark.md would measure implementation
  overhead. Decide whether to optimize (compile/TensorRT) before running them.
- **Caveat:** A roofline is an upper bound, and its fidelity was validated on one π0
  implementation. Use it for ranking and gap-finding. Never report it as an achieved
  latency.

---

### Group E — Robustness, failure structure and recovery

#### E1 — Perturbation battery and physical kit
- **Work:** Graded perturbation tiers applied identically everywhere: lighting level and
colour temperature, distractor objects, widened initial-pose distribution, partial
occlusion, novel object instance, language paraphrase, and **hardware perturbation**
(mount shift, recalibration, gripper-pad change, control-rate change). Assemble a
physical kit — specified objects, light sources, fixtures — and ship an identical one to
each site. The kit includes the **D5 characterization fixture**.
- **Contributes to:** R · X — robustness is comparable only if the perturbation is
identical, and "a distractor object" is not a specification.
- **Output:** `protocols/perturbation-battery.md`; bill of materials; three kits.
- **Acceptance:** Kits delivered and inventoried; a tier applied at two sites produces
matching condition logs **and matching post-perturbation D5 fingerprints** where the
tier is mechanical.
- **Depends on:** A4, A2, D5.
- **Hardware evidence:** Across 210 conditions, changing only mounts, calibration,
  control rate, and gripper pads reduced pooled success from 0.93 to 0.51. D5 turns these
  existing cross-site differences from confounds into covariates.

#### E2 — Robustness retention metrics
- **Work:** Define robustness as **retention relative to that configuration's own nominal
performance**, per tier, with intervals — not as an absolute score. Aggregates:
worst-tier retention and mean retention, reported separately. Retention is computed for
**success, graded progress, and recovery rate** independently, since the SO-101 data
shows they move differently.
- **Contributes to:** R · X — relative retention is far less site-sensitive than absolute
success and is the more transferable robustness statement.
- **Output:** Dictionary entries in A1; analysis in C2.
- **Acceptance:** Retention computable for every configuration with both nominal and
perturbed sessions.
- **Depends on:** A1, E1.
- **Expected effect:** Literature perturbations reduce aggregate success from ~95% to
  below 30%, and object substitution takes >90% models to 0%; small effects may indicate
  under-perturbation.

#### E3 — Recovery-aware evaluation
- **Work:** Make recovery a **primary reported endpoint**, not a supplementary one.
Report, per model-task pair: recovery opportunities, successful recoveries, recovery
rate with a Wilson interval, and recovery rate decomposed by the failure mode that
created the opportunity. Add **time-to-recovery** (steps or seconds from failure onset
to restored valid state) and **recovery attempt count**, which distinguish a policy that
recovers quickly from one that eventually stumbles back on track.
- **Contributes to:** R · P · X — recovery spans 3.23%→30.77% (9.5×) versus success at
  32.5%→56.25% (1.7×), offering more discrimination at a fixed trial budget.
- **Output:** Dictionary entries in A1; analysis in C2; reporting in F3.
- **Acceptance:** Recovery endpoints reported for every closed-loop campaign; denominator
agreement (C5) reported alongside.
- **Depends on:** A6, C5, C2.
- **Interpretation:** Recovery rate is a ratio over an annotator-defined
denominator, so a change in recovery rate can come from either term. Always report
numerator and denominator counts, never the ratio alone.

#### E4 — Long-horizon error accumulation
- **Work:** For multi-stage tasks, record **per-stage** progress, stage-entry success
rate, and the conditional probability of completing stage *k+1* given stage *k*. Report
the stage at which each failure occurred.
- **Contributes to:** R · P — exposes where long tasks fail. Multi-Object Packing was the
  most discriminative SO-101 task, with a 10–55% spread across policies.
- **Output:** Stage schema in A4 task specs; dictionary entries in A1.
- **Acceptance:** Every multi-stage task spec defines its stages; every failed trial
records its terminal stage.
- **Depends on:** A4, A6.
- **Design implication:** Because long-horizon tasks are the most discriminative, the
suite should contain at least one, and the trial budget should favour it over
near-ceiling tasks like simple pick-and-place.

#### E5 — Placement, async and staleness versus task outcome
- **Work:** Extend benchmark.md's latency-sensitivity experiment (§7.3) to the
  deployment axes VLA-Perf models but cannot score. On the reference configuration (D1),
  compare a small sampled set: on-device vs edge-server placement, a wired vs wireless
  link (or injected equivalent delay), and **sync vs async** inference. Record latency,
  throughput and **observation staleness** together with success, failure mode and
  recovery.
- **Contributes to:** P · CE · R — VLA-Perf shows async can raise throughput up to ~14×
  over slow links without lowering latency. It names the effect of the extra staleness
  on control stability and success as open. The program can measure that on hardware.
- **Output:** Dictionary entries for staleness (A1); a placement × async results table in
  F3, with the D6 prediction beside each measured row.
- **Acceptance:** For each tested cell, measured latency/throughput sits within the
  stated D6 efficiency band. Success, failure composition and recovery are reported with
  intervals.
- **Depends on:** A3, B1, B3, C2, D1, D6.
- **Scope guard:** Sample cells, do not cross them, and use D6 to drop cells predicted to
  miss the control deadline. Skip device-server split inference (Takeaway 10).

---

### Group F — Reproducibility and governance

#### F1 — Reproduction audit
- **Work:** On a fixed cadence, one site attempts to reproduce another site's published
result **from its registry manifest alone**. Record agreement, every discrepancy, and
the effort required. Publish the outcome whether or not it succeeds.
- **Contributes to:** Rp · X — makes the reproducibility claim testable. D2 measures
variance under a controlled protocol; F1 tests whether the *recorded artifact* suffices
for someone else to re-run.
- **Output:** `results/repro-audits/<date>.md`.
- **Acceptance:** Audit executed each cycle; agreement reported against a pre-stated
tolerance accounting for documented irreducible non-determinism (B4) and for any D5
fingerprint difference between the two cells.
- **Depends on:** B2, B4, D2, D5.

#### F2 — Versioning and change control
- **Work:** Version the dictionary, protocols, schema, library, task specs, bundles, site
profiles **and embodiment fingerprints**. Define which changes invalidate prior results
and force re-anchoring; require every result to record the versions in force.
- **Contributes to:** Rp · X — without it the framework drifts silently and historical
comparisons quietly stop being valid.
- **Output:** `GOVERNANCE.md` + release process.
- **Acceptance:** Every record carries a complete version set; a breaking change — including
a mechanical change that moves a D5 fingerprint beyond tolerance — triggers a documented
re-anchor.
- **Depends on:** A1, A2, B2, D5.

#### F3 — Reporting and release
- **Work:** A standard comparison report and results view rendering each metric with its
comparability tier, interval, and site-effect caveat. **Every policy comparison reports
the quartet: success, failure-mode composition, recovery, and efficiency** — never
success alone. Default to showing uncertainty.
- **Contributes to:** P · CE · R · Rp · X — the output surface. A correct analysis
presented as a bare leaderboard will be read as a bare leaderboard.
- **Output:** Report template and results view.
- **Acceptance:** No published figure lacks an interval; no Tier C metric appears
cross-site without its anchor caveat; no success-rate table is published without its
failure and recovery companions.
- **Depends on:** B2, C2, D4, E3.
- **Rationale:** SO-101 found that comparable success rates can mask substantially
  different recovery behavior and failure characteristics.

---

## 4) Traceability — action to deliverable

### 4.1 Objects of comparison

| Deliverable clause | Primary actions | How it is satisfied |
|---|---|---|
| Compare **AI models** | A1, A5, A6, C4, D1, D4, E3 | Tier A open-loop fidelity, plus closed-loop success, failure composition and recovery routed through the site-effect model |
| Compare **computational resources and approaches** | A3, B1, D3, D6, E5 | Normalized latency/memory/utilization, roofline efficiency, FLOPs, energy per inference and per success, placement and sync/async mode, under declared control stacks |
| Compare **task-execution performance** | A4, B3, C1, C2, C3, C5, D4, E4 | Execution-centric task suite with graded rubric, stage-level progress, failure annotation and pre-registered analysis |

### 4.2 Quality dimensions

| Dimension | Actions | Headline quantity |
|---|---|---|
| **Performance** | A4, B3, C1, C2, C3, D1, D4, E4, F3 | Graded progress and success with Wilson intervals, site-adjusted, decomposed by stage |
| **Computational efficiency** | A1, A3, B1, D3, D6, E5 | Energy per successful completion; roofline efficiency; normalized latency; peak memory |
| **Robustness** | A6, C5, D5, E1, E2, E3, E4 | Failure-mode composition; recovery rate; per-tier retention; embodiment-noise fingerprint |
| **Reproducibility** | B2, B4, D1, D2, D5, F1, F2 | Repeatability and reproducibility SDs with intervals; audit pass rate; fingerprint stability |
| **Cross-site comparability** *(enabling)* | A2, A5, C4, D1, D3, D4, D5, D6, F2 | Site-effect estimates with fingerprint covariates; comparability tier of every metric |

### 4.3 Coverage and risk concentration

Every action maps to at least one clause. The three highest-risk single points:

- **B3** — no closed-loop harness exists; all Performance and Robustness work waits on it.
- **D1** — without the round-robin, nothing is cross-site in more than name.
- **D5** — without the embodiment fingerprint, three physically different cells produce
  differences we can measure but never explain or remediate.

---

## 5) Phasing

| Phase | Actions | Gate to exit |
|-------|---------|--------------|
| **P0 — Define** | A1, A2, A3, A4, A5, A6 | Site profiles validate; dictionary, task suite and failure taxonomy ratified by all sites |
| **P1 — Build & fingerprint** | B1, B2, B4, C4, D3 (i–ii), **D5**, **D6** | Library self-tests pass everywhere; **same checkpoint scores identically on the frozen set at all sites**; first embodiment fingerprint captured per site; existing latencies explained against roofline |
| **P2 — Pilot** | B3, C1, C2, C3, C5 | Full session runs end-to-end at the pilot site; scorers *and* failure annotators qualified |
| **P3 — Anchor** | D1, D2, D4, F1 | Round-robin complete at all three sites; variance components published with fingerprint covariates |
| **P4 — Campaign** | E1, E2, E3, E4, E5, D3 (iii) | Kits deployed; comparisons executed under the registered plan |
| **P5 — Sustain** | F1, F2, F3 recurring | Audit cadence and re-anchor process running |

- **P1 gate:** Frozen-set agreement costs no robot time and catches divergent
  preprocessing or normalization before it appears as a phantom site effect.
- **D5 timing:** Capture the embodiment fingerprint in P1, before D1, to explain site
  effects and establish the mechanical-drift baseline.
- **D6 timing:** Its first step can start today with no dependencies on the rest of P0.
  It decides whether the inference stack needs optimizing before any latency-sensitive
  hardware campaign.

---

## 6) Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| **No shared embodiment across sites** | Direct model comparison impossible; headline claims become anchor-relative | Resolve in A2 immediately; A5, D1, D4 carry branches. Decide early — it changes what the program can claim |
| **Tasks land at floor or ceiling** | Trial budget spent for zero information | A4's 20–80% admission gate; pilot every task before committing a campaign. Colour Sorting's 0–10% across four policies is the worked example |
| **Trial budget too small to separate configurations** | Most comparisons return "indistinguishable" | C2 states resolution honestly; weight endpoints toward recovery and failure composition, whose dynamic range is far larger; graded scoring and paired bundles recover power |
| **Failure/recovery annotation diverges between sites** | A Tier B metric silently degrades to Tier C | C5 pins the definitions, especially the recovery denominator; C3 measures annotator agreement on both terms before Phase 3 |
| **Single- vs multi-label taxonomy left ambiguous** | Failure distributions non-comparable and easily misread | A6 fixes the labelling scheme explicitly. The source paper's own tables sum to ~300% while its text claims single-label — do not inherit that |
| **B3 slips** | Critical path; Performance and Robustness stall | Start B3 at the pilot site during P1; keep the adapter interface thin |
| **Embodiment drift mistaken for model effect** | Wrong conclusions, unreproducible results | D5 on a cadence and after any mechanical change; fingerprint in every manifest; F2 forces re-anchor on drift |
| **Site effect exceeds configuration effect** | Cross-site conclusions unsupportable | A finding, not a failure — D2 quantifies it, D5 explains it; fall back to within-site comparisons plus measured site variance |
| **Drift inside a session aliases onto configuration** | Silent bias | Randomized interleaving and triple drift checks (C1) |
| **Irreducible training/inference non-determinism** | Noise floor above effects of interest | Measure it (B4, D2); require multiple training seeds where it dominates |
| **Latency differences reflect software stack, not model or hardware** | Wrong CE conclusions; edge-vs-workstation comparisons dominated by implementation overhead | D6 roofline efficiency on every latency; runtime recorded in `control_stack` (A3); optimize before latency campaigns if efficiency is low |
| **"Throughput" reported under different definitions** | Actions/s and inferences/s silently compared; chunk size looks like speed | A1 defines inference rate and executed-action rate; predicted-action rate only when labelled |
| **Edge results taken at an unrecorded power mode** | Same device, several-fold different throughput across sites | Power mode in the site profile and `control_stack` (A2, A3); D3 power-mode sweep |
| **Roofline treated as achieved performance** | Over-optimistic hardware or placement choices | D6 reports predictions as bounds only; E5 measures the cells that matter |
| **Reporting outruns evidence** | Tier C numbers read as Tier A; success-only tables reinstate the blind spot | F3 enforces tiers, intervals, and the success/failure/recovery/efficiency quartet |

---

## 7) What is needed from each site to start

P0 requires each site to provide:

- Completed draft **site profile** (A2), with gaps marked.
- Runnable tasks and any shared with another site (A4), determining whether D1 is direct
  or anchor-relative.
- **Inference compute inventory** (exact device model, runtime) and power-measurement
  availability (D3, D6).
- **Network path** between robot and inference host, with measured RTT and bandwidth
  (A2, E5).
- **D5 mechanical inventory:** calibration-fixture mounting and available external
  measurement (dial indicator, vision fixture, probe).
- **Operator model:** trial staff, weekly hours, and feasibility of blinded scoring and
  video-based failure annotation (C1, C3, C5).
- One engineer to own the local B3 adapter and serve as a C3 annotator.
- Ability to host or mirror the **registry** (B2) and frozen dataset (C4).

### Open questions for program leads

- Is there a reporting cadence or external milestone that should set the D1 round-robin
  cycle?
- Is cross-site **model transfer** in scope? It is excluded from v1 unless requested,
  materially enlarges A5 and D4, and requires D5 to interpret embodiment differences.
- Should the program adopt the four SO-101 tasks where embodiments allow? Default:
  adopt three for external comparison and replace uninformative Colour Sorting.
- Is the NU site the Northeastern group behind the cross-platform scaling paper (§1.4)?
  If so, can its Orin and datacenter-GPU setup and timing harness seed B1, D3 and D6?
- Is server-side or cloud inference in scope at any site, or is every site on-device /
  local-workstation? This sets how much of E5 applies.
- Should simulation be in scope at any site? The framework is written for hardware-only
  evaluation because the inherited stack has no simulator.

---

## 8) Related documents

- [benchmark.md](./benchmark.md) — single-site metric definitions, measurement spans,
  estimand design, statistical protocol and correlation hypotheses
- `BENCHMARKING VLA on SO101.pdf` — Yu & Qiu, arXiv:2606.08881. Source of the
  execution-centric task design (A4), failure taxonomy (A6), recovery metrics (E3) and
  the empirical priors in §1.2
- `How Fast Can I Run My VLA.pdf` — Jiang et al. (NVIDIA), arXiv:2602.18397. Source of
  the VLA-Perf roofline model (D6), the placement/network/async findings (E5), and the
  compute priors in §1.3. Tool: https://github.com/NVlabs/vla-perf
- `Cross-Platform Scaling of VLA for edge-to-cloud.pdf` — Taherin et al. (Northeastern),
  GLSVLSI '26. Source of the measured edge/datacenter grid used to validate D6, the Orin
  power-mode findings (A2, D3), and the throughput-definition conflict (A1) in §1.4
- [docs/open_loop_eval_smolvla_pi05.md](../open_loop_eval_smolvla_pi05.md) — the
  existing open-loop evaluation that C4 standardizes
- [docs/deploy_so101_hardware.md](../deploy_so101_hardware.md) — the rollout path
  B3's pilot adapter wraps
