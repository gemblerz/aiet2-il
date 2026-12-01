# Benchmarking VLA policies on SO-101: metrics, correlations, and experiment design

Audience: engineers on this project who will implement the benchmarking framework and
run the hardware trials. Assumes familiarity with
[docs/open_loop_eval_smolvla_pi05.md](../open_loop_eval_smolvla_pi05.md) and
[docs/deploy_so101_hardware.md](../deploy_so101_hardware.md).

Status: **design document, v1.** Nothing here is implemented yet. Section 9 is the
build order.

---

## 1) Why this document exists

We can currently train four policies (ACT, SmolVLA, Pi0.5, GR00T N1.7) on
`dominicdx/so101_overhead` and measure how far their predicted joint angles deviate
from a held-out teleoperated demonstration. We cannot answer the question we actually
have:

> For this task, at a target success rate, what is the reasonable VLA fidelity that works — how much data do we need to collect to get there? how much computing resource do we need to train the model? and what latency the model should support/guarantee? We need to rank model/compute configurations via a specific cost function with fixed weights or a Pareto frontier of the configurations.

Here is the concrete failure. These are our own measured numbers
(`artifacts/eval*/`, workstation GPU, batch 1, CUDA-synchronized, joint units degrees):

| Policy | Params | Chunk | mean ms/fwd | p95 ms | RTF | Overall MAE | MAE h=0 → tail |
|--------|--------|-------|-------------|--------|-----|-------------|-----------------|
| GR00T N1.7 | 3B | 16 | 65.7 | 71.2 | 8.11 | 4.82° | 2.66° → 6.87° (h=15) |
| SmolVLA | 0.45B | 50 | 118.7 | 123.6 | 14.04 | 3.88° | 1.96° → 5.59° (h=49) |
| Pi0.5 | ~3B | 50 | 256.1 | 260.5 | 6.51 | 1.81° | 0.86° → 2.57° (h=49) |

Sources: `artifacts/eval-gr00t/gr00t_lowlr_timing.json` (the v3 low-LR checkpoint, the
one `docs/groot_finetune_lessons.md` identifies as the winner),
`artifacts/eval/smolvla_timing.json`, `artifacts/eval-pi05/pi05_timing.json`.

**Accuracy and latency rank inversely.** Pi0.5 is 2.7× more accurate than GR00T and
3.9× slower. Ranking by MAE picks Pi0.5; ranking by latency picks GR00T. We have no
evidence for which completes the task more often, because we have never measured task
completion. Every number in this repo is a proxy, and we have never validated a single
proxy against the outcome it is supposed to proxy for.

This document defines the metrics, states what each is expected to predict, and
specifies the three experiments that would turn the table above into a decision rule.

### What this document assumes (decided up front)

| Axis | Decision | Consequence |
|------|----------|-------------|
| Success ground truth | **Real SO-101 hardware only** | No simulator exists in this repo. Trial count is the binding constraint on everything. |
| System-metric targets | Hardware target × precision × model family | Sampled, not fully crossed (§7.1). |
| Task set | **Single task for v1** | Pick-and-place. Conclusions do not transfer across tasks — see §10. |
| Trial budget | **50 trials per configuration** | Resolves ~27-point differences between configs. Not 5-point ones. See §6. |

---

## 2) Where the clock starts and stops

Most confusion about latency metrics is really confusion about *which span* is being
measured. Define the control loop once and index every timing metric to it.

```
   ┌─ t0 ─────────────────────────────────────────────────────── t6 ─┐
   │                                                                 │
   │  [A] camera    [B] pre-    [C] policy   [D] post-   [E] serial  │
   │      capture  → process  →  forward   →  process  →  write      │  → [F] settle
   │      + sync                  pass                     to arm    │
   │                                                                 │
   └─────────────────────────────────────────────────────────────────┘
        t0        t1          t2           t3          t4        t5      t6

   inference latency        = t3 − t2        (span C only)   ← what we measure today
   end-to-end latency       = t5 − t0        (spans A..E)    ← not measured
   observation staleness    = t5 − t0 + age of frame at t0   ← not measured
   control period           = 1 / fps = 33.3 ms at 30 fps
   chunk deadline (RTC)     = execution_horizon / fps
```

**Our current `timing` block measures span C alone.** The timer in
[scripts/open_loop_eval.py:543-549](scripts/open_loop_eval.py#L543-L549) wraps only
`policy.predict_action_chunk`; preprocessing, postprocessing, camera capture and the
serial write all sit outside it. So `mean_ms_per_forward` is a *model* latency, and
calling it end-to-end latency would be wrong by an unknown margin.

That margin is not small. VLA-HWBench (arXiv:2610.34717) reports that once GR00T N1.7
is optimized, **CPU preprocessing grows from 12% to 39% of the call**. Optimizing span
C alone moves the bottleneck into span B and stops helping.

**Requirement:** every latency metric in this framework must name its span. A number
without a span is not a measurement.

---

## 3) Control rate: two estimands, not one rule

An earlier draft of this document mandated a single rule — pin the control rate across
every comparison. **That was wrong**, and the review comment below is the reason.

> **Review comment.** Pinning the control rate estimates policy fidelity under a
> standardized controller, but it suppresses a faster policy's deployable rate
> advantage. Report two estimands: performance under a matched controller and
> performance under each configuration's best safe deployment settings. Also state
> whether rate is pinned globally, per hardware target, or within each comparison
> block. Equal rate alone does not equalize execution horizon, prediction horizon,
> temporal ensembling, queue policy, smoothing, or observation age; these settings
> must also be fixed or modeled before differences can be attributed to policy quality.

### 3.1 Why pinning alone is the wrong primary

Speed is not a nuisance parameter. For a model family it is an **intrinsic property**,
and a policy that can replan three times more often is genuinely better to deploy, not
merely luckier. Suppressing that to make a "fair" comparison answers a question we did
not ask.

Our own numbers make the cost concrete. Taking p95 latency and the smallest execution
horizon that fits it at 30 fps:

| Policy | p95 ms | Min execution horizon | Chunk deadline | **Max replanning rate** | Headroom at a matched 3.75 Hz |
|--------|--------|----------------------|----------------|------------------------|-------------------------------|
| GR00T N1.7 | 71.2 | 3 steps | 100.0 ms | **10.00 Hz** | 73% |
| SmolVLA | 123.6 | 4 steps | 133.3 ms | **7.50 Hz** | 54% |
| Pi0.5 | 260.5 | 8 steps | 266.7 ms | **3.75 Hz** | 2% |

A matched-controller comparison must run at the slowest configuration's feasible rate —
**3.75 Hz, set by Pi0.5**. That discards GR00T's 2.7× replanning advantage, which is
one of the few things we currently know is real. It would also flatter Pi0.5 in a second
way: at its own maximum it has **2% p95 headroom**, so in deployment it will miss chunk
deadlines in the tail, while the matched comparison hides that by construction.

### 3.2 Why the matched estimand still has to exist

The confound that motivated the original rule is also real. OpenVLA's Appendix D.4 /
Table 11 ([arXiv:2406.09246](https://arxiv.org/html/2406.09246v3)) reports int8
quantization at **58.1% success** under their default controller; re-run under blocking
control that equalizes system dynamics, **the same weights score 74.4%**. Under matched
control bf16 / int8 / int4 are indistinguishable (70.0 / 74.4 / 68.8, all ±~5).

Note what that example is actually about: **precision**, where the explicit question is
"did the weights get worse?" and the speedup is the *intended benefit*, not a property
of the model's design. Reporting only as-deployed numbers there would let a 16-point
controller artifact masquerade as quantization damage.

So the two estimands answer two different questions, and the project needs both:

| Estimand | Question | Controller | Role |
|----------|----------|-----------|------|
| **As-deployed** | Which *system* completes the task more often? | Each configuration at its own best safe settings | **Primary** — this is the project's actual decision |
| **Matched** | Which *policy* is better, holding dynamics constant? | Common settings across the comparison block | **Secondary** — attribution and interpretation |

Their difference is itself a quantity worth naming: the **latency dividend**, the
success attributable purely to running faster. It is the cheap per-configuration
estimate of what E3 (§7.3) measures properly.

### 3.3 Which estimand governs which axis

Pinning is scoped **per comparison block**, never globally — the common feasible rate
differs by hardware target, so a global pin would drag the workstation down to Jetson
speed for no reason.

| E1 axis | Primary | Also report | Rationale |
|---------|---------|-------------|-----------|
| **Model family** (Stage 1) | As-deployed | Matched | Speed is intrinsic to the family. The reviewer's objection binds hardest here. |
| **Precision** (Stage 2) | **Matched** | As-deployed (= the dividend) | The question is literally whether the weights degraded. OpenVLA D.4 applies directly. |
| **Hardware target** (Stage 3) | As-deployed | — | Matching across hardware is meaningless; the slowness *is* the finding. |

### 3.4 Equal rate does not mean equal controller

The reviewer's third point is the one the original draft most under-specified, and it
matters more than the rate itself. "Control rate" is ambiguous in an RTC stack, which
has **two** rates:

- **Servo rate** — the executor replays chunk actions at dataset fps (30 Hz). Already
  identical across all our models; not the thing under discussion.
- **Replanning rate** — `fps / execution_horizon`, bounded by inference latency. This is
  what differs, and what the tables above refer to.

A claim of "matched control" is unverifiable unless the whole control stack is fixed
and recorded. Every trial record must carry these, and a matched block must hold all of
them constant:

| Setting | Why it confounds |
|---------|------------------|
| Execution horizon | Sets replanning rate *and* how far into the error-growing chunk tail you execute (§4.3) |
| Prediction horizon (chunk size) | Differs natively across our models — 16 for GR00T, 50 for SmolVLA/Pi0.5. **Not equalizable without retraining**, so it must be modeled, not matched. |
| Temporal ensembling (on/off, weight) | ACT reports +3.3%, π0 reports it *hurt* and dropped it, RTC reports hard failures under delay. Never leave it unstated. |
| Queue / go threshold `g` | LeRobot's async trigger; measured sweet spot ≈0.7, default 0.5 |
| Action smoothing / interpolation | Changes effective trajectory independent of the policy |
| Observation age policy | `async_read()` vs blocking capture changes staleness (§2) by up to a full period |
| Blocking vs non-blocking write | Determines whether a late chunk stalls the servo loop or is dropped |
| Episode timeout | 60 s, per the deploy guide |

**The prediction-horizon row is a genuine limitation, not a procedure.** GR00T's chunk
of 16 against Pi0.5's 50 cannot be equalized without retraining, so no comparison
between those two families is ever fully matched. Say so in the results rather than
implying a cleanliness we do not have.

### 3.5 What this costs

Both estimands are points on the same replanning-rate curve, so this is not two
experiments. E1 Stage 1 runs each family at **two horizons** — the common feasible one
and its own native maximum — which is 7 cells rather than 4, since Pi0.5 sets the
common point and so its two coincide. §8's deliverable was already an operating curve
over execution horizon; the matched and as-deployed numbers are simply two labelled
points on it.

**Before Stage 1 can be scheduled, ACT must be timed.** The table in §3.1 covers only
the three policies with recorded `timing` blocks in `artifacts/`; we have no latency
measurement for ACT in this repo. Published figures put it near 10 ms (which would make
its native maximum 1 step, i.e. per-tick replanning at 30 Hz), but that is not our
number on our hardware. Run the existing open-loop eval on the ACT checkpoint first; if
ACT is slower than expected it could displace Pi0.5 as the constraint and move the
common feasible point.

---

## 4) Metric definitions

Each metric: what it is, its unit, the span or scope it applies to, how it is recorded,
and what can corrupt it.

### 4.1 Model-intrinsic

#### Model parameters
**Definition.** Total and trainable parameter count of the loaded policy, reported
separately (they differ substantially for VLAs with frozen backbones — TinyVLA's 1.3B
variant has only 143M trainable).
**Unit.** Count.
**Recorded.** `sum(p.numel() for p in policy.parameters())` and the `requires_grad`
subset, at load time.
**Use it as a descriptor, not a predictor.** VLA-HWBench measured 18 VLAs on Jetson AGX
Thor and found latency spanning 82× while **parameter count explained at most 15% of
the variance** — the action-generation strategy (autoregressive vs flow-matching vs
diffusion, and the number of denoising steps) dominates. MINERVA (arXiv:2609.03715)
reaches 95.1% on LIBERO with **0.54M parameters**. Parameter count tells you roughly
what will fit in VRAM. It does not tell you speed, and it does not tell you capability.

#### Numeric precision
**Definition.** Weight and activation precision of the deployed model (fp32 / bf16 /
fp8 / int8 / int4 / W4A16), plus the compilation path (eager / `torch.compile` /
TensorRT).
**Unit.** Categorical.
**Confound.** Must be reported with the estimand and full control stack it ran under (§3), or the number is
not comparable. Also: quantization damage is **distribution-dependent** — QCRL
(arXiv:2610.15675, 4,050 real trials) found quantized models that match full precision
in-distribution degrade materially under visual and semantic shift. In-distribution-only
quantization benchmarks overstate fidelity.

#### Peak inference memory
**Definition.** Maximum device memory resident during a steady-state inference step,
excluding load-time transients.
**Unit.** MiB.
**Recorded.** `torch.cuda.reset_peak_memory_stats()` after warmup, then
`torch.cuda.max_memory_allocated()` and `max_memory_reserved()` — report both;
`allocated` is the model's true need, `reserved` is what the caching allocator holds and
is what actually causes OOM alongside other processes.
**Confound.** Batch size and resolution. Record at batch 1 at the deployed resolution;
anything else is a different measurement.

### 4.2 Timing

#### Inference latency
**Definition.** Wall-clock duration of the policy forward pass producing one action
chunk — **span C**.
**Unit.** ms.
**Recorded.** Already implemented
([open_loop_eval.py:99-144](scripts/open_loop_eval.py#L99-L144)): CUDA-synchronized both
sides, first `--warmup_batches` discarded to skip the CUDA JIT / cuDNN autotune spike.
Report mean, p50, p95, **p99**, min, max.
**Confound.** Batch size. `mean_ms_per_sample_batched` assumes perfect amortization and
is only meaningful when serving several robots from one GPU. A single robot is a
**batch-1** workload, which is outside the design point of most serving stacks
(arXiv:2610.05062, ASPLOS '27).

> **Review comment:** Add a sampling requirement for p99: minimum timed calls, run
> duration, repeated sessions, deployed contention condition, and an uncertainty bound.
> Tail estimates from a short idle run are unstable and should not later be used as a
> hard feasibility threshold without uncertainty.

#### Latency jitter
**Definition.** Dispersion of inference latency across steps. Report **three** figures,
because they capture different failure modes:
- `std_ms` — overall spread
- `iqr_ms` (p75 − p25) — spread robust to outliers
- `p99_minus_p50_ms` — **tail excursion, the one that actually breaks control loops**

**Unit.** ms.
**Why the tail and not the mean.** A loop that misses its deadline 1% of the time
produces a visible jerk roughly every 3 seconds at 30 Hz. The mean is unaffected; the
robot is not. Our current numbers are extremely tight (GR00T p95−p50 = 6.2 ms,
Pi0.5 = 4.0 ms) because open-loop evaluation runs a clean dataloader on an idle GPU.
**Jitter measured in open-loop evaluation is a lower bound and should not be trusted for
deployment planning** — camera timing, USB contention, and other GPU tenants are absent.
Jitter must be re-measured on the real loop (§9).

#### End-to-end latency
**Definition.** Sensor acquisition to command issuance — **span A→E** (t5 − t0).
**Unit.** ms.
**Recorded.** Per-stage timestamps in the rollout loop, reported as a breakdown, not a
single number. The breakdown is the actionable part: it says which stage to optimize.
**Related and worth logging separately: observation staleness**, the age of the camera
frame at the moment the action derived from it is written. With `async_read()` cameras
the frame may already be one period old at t0, so staleness exceeds end-to-end latency.
Staleness, not latency, is what the policy experiences as being out of date.

> **Review comment:** A→E ends at command issuance, not command receipt, servo response,
> or mechanical motion. Keep this useful software metric, but call it
> sensor-to-command latency rather than sensor-to-actuation latency. If timing claims
> are meant to explain physical behavior, add serial acknowledgement or actuator-onset
> timing where feasible.

#### Deadline-miss rate
**Definition.** Percentage of control updates that fail to complete before their
deadline. **Meaningless without stating the deadline**, and there are two:
- **Per-tick deadline** = `1 / fps` (33.3 ms at 30 fps). Applies to synchronous
  inference, where every tick needs a fresh forward pass.
- **Per-chunk deadline** = `execution_horizon / fps`. Applies under RTC/async, where the
  next chunk must be ready before the executor drains the current one. At
  `execution_horizon=10`, 30 fps, this is 333 ms.

**Under the RTC deployment described in
[docs/deploy_so101_hardware.md](../deploy_so101_hardware.md), the per-chunk deadline
governs.** Report it as the headline and the per-tick figure as context.
**Unit.** % of updates.
**Current status: ~0 for all three models on the workstation.** Pi0.5 at 256 ms against
a 333 ms chunk deadline has 23% headroom; GR00T at 65 ms has 80%. This metric is
non-discriminative on our current hardware and only earns its place on the edge target
(§7.1) or under contention.

> **Review comment:** “~0” deadline misses are not currently measured. Mean span-C
> latency cannot establish a miss rate because its tail and spans A, B, D, E, queueing,
> and contention are absent. Label the quoted headroom as a mean forward-pass estimate
> and defer the miss-rate claim until per-update computed-by timestamps exist. Also
> distinguish camera acquisition rate, action-execution rate, policy-call rate, and
> chunk-commit rate; using `fps` for all four makes deadlines and staleness ambiguous.

### 4.3 Control-coupling

#### Replanning rate
**Definition.** Frequency at which the executor commits to a newly computed chunk.
**Unit.** Hz.
**Two distinct quantities, and conflating them is a common error:**
- **Nominal replanning rate** = `fps / execution_horizon` — what you configured.
- **Achieved replanning rate** = measured from the rollout log — what happened. These
  diverge whenever inference overruns the chunk deadline.

LeRobot's async implementation exposes the same idea as a queue threshold `g = k/H`,
with a measured sweet spot near **g ≈ 0.7** and a recommended default of 0.5
([HF async-robot-inference](https://huggingface.co/blog/async-robot-inference)).

#### Execution horizon
**Definition.** Number of actions from each predicted chunk that are actually executed
before replanning. Distinct from the **prediction horizon** (chunk size). GR00T N1.7
renamed its rollout flag from `--action-horizon` to `--execution-horizon` precisely to
force this distinction.
**Unit.** Steps (and seconds, at a stated fps).
**This is the primary tuning knob of the whole system** — it trades latency headroom
against chunk-tail error, which is why §8's output is a curve over this variable rather
than a single configuration.

#### Chunk real-time factor (RTF)
**Definition.** `(chunk_size / fps) / (mean_inference_latency)`. Already implemented.
RTF > 1 means the policy computes a chunk faster than the robot consumes it.
**Caveat.** RTF uses *chunk size*, not *execution horizon*, so it overstates headroom
whenever you replan before the chunk is exhausted. At `execution_horizon=10` with
chunk 50, the effective factor is one-fifth of the reported RTF. Pi0.5's RTF of 6.51
becomes an effective **1.30** — much less comfortable. **Report both.**

#### Per-horizon error growth
**Definition.** Open-loop action error as a function of index within the predicted
chunk. Already implemented as `per_horizon[]`.
**Unit.** Degrees (MAE), plus a derived **tail-growth ratio** = `MAE[last] / MAE[0]`.
**Our measurements:** Pi0.5 2.98×, SmolVLA 2.85×, GR00T 2.58×. This is the quantitative
cost of raising `execution_horizon`, and it is the reason the deploy guide's advice to
"execute more of the chunk when the model is slow" is a real tradeoff and not a free fix.

> **Review comment:** Open-loop tail MAE under logged observations is evidence of a
> possible tradeoff, not yet the quantitative closed-loop cost of increasing execution
> horizon. Compare errors at matched elapsed horizons across models (rather than the
> last elements of 16- and 50-action chunks), and validate the relationship against E3
> before interpreting it causally.

### 4.4 Compute utilization
**Definition.** GPU/CPU resource consumption during a rollout: GPU SM occupancy, GPU
memory bandwidth, CPU load across the preprocessing threads, and power draw.
**Unit.** % utilization; watts.
**Recorded.** Sampled via NVML (`pynvml`) on a background thread at ~10 Hz during the
rollout, reported as mean and p95; `psutil` for CPU.
**Why it matters here.** Mostly as a **headroom and thermal** indicator rather than a
success predictor. Two specific uses: (a) it reveals whether a configuration leaves
room for a second camera or a co-located process; (b) sustained high utilization
predicts thermal throttling, which is a real drift source over a long trial session
(§6.4). Low GPU utilization with high CPU utilization is the signature of the
preprocessing bottleneck described in §2.

### 4.5 Task outcome

#### Graded progress score — *primary metric*
**Definition.** Task completion scored on an ordered rubric rather than a single bit.
For the pick-and-place task:

| Score | Condition |
|-------|-----------|
| 0 | No meaningful approach to the target |
| 1 | Approached and attempted grasp, failed to secure |
| 2 | Grasped and lifted, dropped before the flask |
| 3 | Transported over the flask, released outside |
| 4 | Object placed in flask |

Normalized to [0, 1] by dividing by 4.
**Why graded is primary.** At a fixed trial budget, graded scoring separates policies
faster than binary — arXiv:2603.13616 reports up to 70% trial reduction versus batch
binary testing. Given that trial count is our binding constraint (§6), this is the
cheapest available increase in statistical power. The field is already split on this:
OpenVLA and GR00T use 0/0.5/1 partial credit, π0 uses per-task normalized rubrics,
CALVIN uses chain completion, LIBERO and RoboCasa use binary.
**Confound.** Scorer subjectivity. Mitigated in §6.4.

> **Review comment:** The rubric is ordered, but dividing by four assumes the transitions
> from approach to grasp, transport, and placement are equally valuable. Preserve it as
> an ordinal outcome unless those utility weights are justified. Predefine scoring for
> timeouts, protective stops, human intervention, repeated grasps, accidental placement,
> and partial entry into the flask. Blinding should be supplemented by independent
> double-scoring of a subset, an ordinal agreement statistic, and an adjudication rule.

#### Binary success rate — *reported alongside*
**Definition.** Fraction of trials reaching score 4.
**Unit.** Proportion with a Wilson 95% interval, never a bare percentage.
**Why keep it.** It is the quantity the project's actual decision is phrased in ("hit a
specific success rate"), and it is comparable to external literature. It is simply too
coarse to be the primary statistical instrument at N=50.

> **Review comment:** The deployment decision is nevertheless binary: whether the
> score-4 success rate clears a target. Greater power for graded progress does not prove
> that this target is met. Pre-specify separate estimands and decision rules for ordinal
> progress and binary success, including which endpoint gates deployment.

#### Time to completion
**Definition.** Wall-clock seconds from start to score 4, for successful trials only.
**Unit.** Seconds; report median and IQR (the distribution is right-skewed and
truncated by the timeout, so the mean is misleading).
**Why.** It is the metric that most cleanly rewards low latency, and it is where async
inference shows its benefit even when success is flat — SmolVLA's async evaluation
improved completion time from 13.75 s to 9.70 s with success roughly unchanged
(78.3 vs 73.3). Reporting only success rate would have shown nothing.
**Requires a stated timeout.** Use 60 s, consistent with the deploy guide's
`--duration=60`.

> **Review comment:** Completion time among successful trials is selection-biased: a
> low-success policy can look fast because only its easiest trials remain. Analyze
> time-to-success with failures censored at 60 seconds, or define a joint success/time
> utility. The success-only median can remain as a descriptive secondary statistic.

---

## 5) Correlation hypotheses

The purpose of the framework is to test these, not assume them. Each is falsifiable,
with a stated expected sign and the evidence currently available.

| # | Hypothesis | Expected | Mechanism | Evidence for | Evidence against |
|---|-----------|----------|-----------|--------------|------------------|
| H1 | Open-loop MAE predicts success **within a model family** | Strong negative | Lower deviation from demonstrated trajectory | Our GR00T checkpoint sweep ranked sensibly by MAE and the lowest-MAE checkpoint behaved best | Not yet tested against success at all |
| H2 | Open-loop MAE predicts success **across families** | Weak / unreliable | — | — | Lin et al.: LoRA had *lower* val MSE (0.0049 vs 0.006) but *worse* real score (0.72 vs 0.9). AutoEval: validation MSE **negatively** correlates with real performance. SimplerEnv's val-MSE baseline is their worst predictor (MMRV 0.375 vs 0.056) |
| H3 | Deadline-miss rate reduces success | Strong negative, **causal** | Stale observations and chunk-boundary discontinuities | RTC: synchronous inference degrades linearly with injected latency; temporal ensembling failed outright at +100 ms, tripping protective stops | **Never measured for VLAs** (see note below) |
| H4 | Latency jitter reduces success independently of mean latency | Moderate negative | Irregular chunk boundaries produce jerk | RTC's jerky-boundary mechanism | Untested; jitter and mean are usually correlated, so separating them needs E3's injection design |
| H5 | Parameter count predicts success | Weak | — | Xiaomi-Robotics-1: 2.6B/5.1B/10.5B → 61%/75%/79% | SmolVLA 0.24/0.45/2.25B → 82.75/87.3/88.75 on LIBERO (strongly sublinear, non-monotone across benchmarks). MINERVA: 0.54M params → 95.1% |
| H6 | Parameter count predicts latency | Weak | — | — | VLA-HWBench: ≤15% of variance explained |
| H7 | Raising execution horizon reduces success | Negative, with a floor | Chunk-tail error growth (§4.3) | Our measured 2.4–3.0× tail growth; ACT's k-ablation shows reactivity loss at k=200–400 | Opposed at the low end: ACT k=1 → ~1%, k=100 → ~44%. **The relationship is non-monotone with an interior optimum**, which is why E3 sweeps rather than assumes |
| H8 | Demo count predicts success as a power law | **Weak at fixed diversity** | — | Sartor & Thompson's cross-paper fit, error-rate exponent ≈ −0.276 | Lin et al., holding env/object fixed: "no clear power-law relationship," r = −0.62/−0.79 |
| H9 | Env-object **diversity** predicts success more strongly than demo count | Strong positive | Coverage of the deployment distribution | Lin et al.: saturation at 400 demos for 8 pairs, 800 for 16, 1600 for 32 — the ceiling moves with diversity, not demos. RT-1 Table 7: dropping 25% of tasks while keeping 97% of data costs as much as dropping half the data | — |
| H10 | Quantization reduces success | Near zero **under the matched estimand** | — | OpenVLA D.4: bf16/int8/int4 = 70.0/74.4/68.8, indistinguishable. ActQuant: 95.0% retained at ≤3 bpw | QCRL: gaps reappear under distribution shift and on long-horizon tasks. So H10 is expected to hold in-distribution and fail OOD |

> **Review comment:** For each hypothesis, pre-specify the unit of analysis, endpoint,
> statistical measure, covariates/interactions, and multiplicity policy. Ten hypotheses
> tested over adaptively sampled configurations should otherwise be labeled exploratory,
> not confirmatory. H7 also mixes ACT's training/prediction chunk-size ablation with
> changing the executed horizon of a fixed trained policy; these are different
> interventions and should be presented as such.

**On H3 — the novel part.** A search of `cs.RO` for `"deadline miss" OR "weakly-hard"`
returns no paper that evaluates an imitation-learning or VLA policy, and none that
reports task success as a function of deadline-miss rate. The nearest work is
perception-level (a gait estimator missing a 10 ms deadline 6.6% of the time,
arXiv:2609.14984; a LiDAR BEV network at a 1.8% miss ratio, arXiv:2610.00355). RTC
establishes that *latency* hurts, but it does not frame or measure the result in
deadline terms. **E3 would be, as far as we can establish, the first measurement of VLA
task success as a function of deadline-miss rate.** That is the strongest argument for
spending robot time on it.

> **Review comment:** A `cs.RO` search over two phrases is not enough to establish a
> priority claim; relevant work may use “deadline overrun,” “timing fault,” “missed
> update,” “stale action,” or “control jitter,” or appear outside that category. State
> “we did not find a published measurement” unless the search strategy and screening
> process are documented as a systematic review.

**On H1/H2 — the practical consequence.** Until H1 is validated per family, open-loop
MAE may be used as a **screening gate only** (reject obviously broken checkpoints, rank
checkpoints within one training run, as the GR00T smoke-test routine already does). It
may not be used to choose between model families. Our own table is the cautionary case:
it would pick Pi0.5 on a 2.7× MAE advantage that has never been shown to mean anything
across architectures.

---

## 6) Statistical protocol

### 6.1 Intervals

**Wilson score intervals, always.** The normal-approximation (Wald) interval fails
exactly where robot evaluations live — near 0% and 100%. At 9/10 it returns an upper
bound of 1.086; at 50/50 it collapses to the degenerate [1.000, 1.000]. Wilson returns
[0.722, 1.000] and [0.929, 1.000] respectively. Reference: Brown, Cai & DasGupta,
"Interval Estimation for a Binomial Proportion," *Statistical Science* 16(2), 2001,
[doi:10.1214/ss/1009213286](https://doi.org/10.1214/ss/1009213286).

Computed for our budget:

| Observed | Rate | Wilson 95% | Half-width |
|----------|------|-----------|------------|
| 25/50 | 50.0% | [0.366, 0.634] | ±13.4 pp |
| 30/50 | 60.0% | [0.462, 0.724] | ±13.1 pp |
| 35/50 | 70.0% | [0.562, 0.809] | ±12.3 pp |
| 47/50 | 94.0% | [0.838, 0.979] | ±7.1 pp |
| 50/50 | 100% | [0.929, 1.000] | — |

### 6.2 What 50 trials can and cannot do

Two different questions with two different answers. **These were computed for this
document and are reproducible from the snippet in §9.5.**

Sample size per configuration, two-sided α=0.05, 80% power:

| Comparison | **vs a fixed threshold** (one-sample) | **vs another config** (two-sample, per arm) |
|-----------|--------------------------------------|--------------------------------------------|
| 50% vs 70% | 47 ✅ | 93 ❌ |
| 60% vs 80% | 43 ✅ | 82 ❌ |
| 70% vs 80% | 153 ❌ | 294 ❌ |
| 80% vs 90% | 108 ❌ | 199 ❌ |
| 90% vs 95% | 239 ❌ | 435 ❌ |

Minimum detectable difference at N=50:

| Baseline | vs fixed threshold | vs another config |
|----------|-------------------|-------------------|
| 50% | 19.3 pp | **26.7 pp** |
| 70% | 16.7 pp | **21.8 pp** |

> **Review comment:** Testing 50% versus an assumed 70% alternative is not the same as
> demonstrating that a configuration clears a 50% deployment target. Define “clear”
> explicitly, for example requiring the lower confidence bound to exceed the target or
> a pre-specified margin, and power that decision rule. These calculations also assume
> independent arms, while §6.4 requires paired bundles; paired power depends on
> within-bundle discordance/correlation and should be calculated separately.

**Read this honestly.** With 50 trials per configuration we can:
- ✅ Answer "does this configuration clear a 50% bar?" (one-sample, N=47 needed)
- ✅ Detect large differences between configurations (≥27 points)
- ❌ Rank configurations that differ by 5–20 points — which is where most of the
  interesting comparisons will land
- ❌ Distinguish anything once both configurations exceed ~85%

For context, published VLA evaluations are typically *worse*: GR00T N1 used 10 real
trials with no error bars (and selected the max over the last 5 checkpoints, an
optimistic estimator), π0 and OpenVLA used 10. At 10 trials the minimum detectable gap
is about 50 points. Our budget is above the field norm and still cannot do what we would
like it to.

### 6.3 Buying back power

Three levers, in order of cost:

1. **Graded scoring** (§4.5) — free, up to 70% trial reduction (arXiv:2603.13616).
2. **Sequential testing with near-optimal stopping** — arXiv:2503.10966 (RSS 2025)
   reports up to 32% fewer trials. **Pre-register the stopping rule.** That paper
   explicitly warns that adding trials to a fixed-batch test after seeing the result
   induces p-hacking; "run 50, look, run 20 more if it's close" is exactly the
   prohibited pattern.
3. **Paired comparison on shared test bundles** (§6.4) — removes between-trial variance
   from the comparison, which is the largest single win available.

For multi-configuration ranking, **AnyRank** (arXiv:2610.14603, CoRL 2026) reports up to
50% fewer hardware evaluations than independent pairwise testing.

> **Review comment:** Citing sequential stopping and adaptive ranking does not define a
> valid procedure. Before data collection, specify the endpoint, maximum sample size,
> stopping boundaries, pairing strategy, family-wise or false-discovery criterion, and
> handling of configurations selected in earlier stages. Repeated looks otherwise
> invalidate the nominal intervals and p-values.

### 6.4 Controlling the confounds

**Test bundles.** Fix a set of 50 initial conditions (object pose, distractor layout)
*before* running anything. Every configuration sees the identical 50. Compare paired.
This is TRI's protocol (arXiv:2507.05331, 1,800 controlled trials) and OpenVLA's A/B
practice. Without it, between-trial variance swamps a 10-point effect.

> **Review comment:** Manual resets cannot reproduce identical physical initial states.
> Specify pose tolerances or instrumented placement, record the realized initial state,
> and analyze bundle ID as a randomized block. Repeated adaptive selection on one fixed
> bundle can also overfit that bundle; define the deployment population and reserve an
> untouched confirmation bundle or draw bundles probabilistically from that population.

**Randomized ordering.** Interleave configurations rather than running all 50 trials of
config A then all 50 of config B. Otherwise drift (below) aliases perfectly onto
configuration.

> **Review comment:** Interleaving does not by itself control model-load warmup, GPU
> cache state, motor temperature, battery state, robot wear, object residue, or reset
> quality. Use randomized blocks with explicit warmup and reset/washout rules, and retain
> block and session identifiers for analysis.

**Drift control — this is a first-order effect, not a detail.**
- LIBERO-RIG (arXiv:2610.18843) varied *only* hardware — mounts, calibration, control
  rate, gripper pads — across 210 conditions and saw pooled success fall from
  **0.932 to 0.509**.
- AutoEval (arXiv:2503.24278) found motor overheating at **~8 hours** caused measurable
  drift, requiring a 20-minute cooldown every 6 hours, against a stated ±10% natural
  variance.
- Isaac-GR00T's own repository documents **5–6% run-to-run variance from
  non-deterministic image augmentations** — larger than many of the gaps we want to
  detect.

Our arithmetic: 50 trials × (11.5 s mean episode + reset) ≈ 25–40 minutes per
configuration. A session covering 12–16 configurations lands squarely in the 8-hour
window where AutoEval saw thermal drift. **Mandatory:** re-run one fixed reference
configuration at the start, middle and end of every session and report its three
scores. If they differ by more than the Wilson interval, the session is suspect and
gets repeated. Recalibrate between blocks; log calibration state with every trial.

> **Review comment:** “Differ by more than the Wilson interval” is not a defined drift
> test: each rate has its own interval, and the number and pairing of reference trials
> are unspecified. Predefine the reference sample size, comparison method, drift
> tolerance, repeat policy, and whether a detected drift invalidates the whole session
> or only affected blocks.

**Blinded scoring.** The operator scoring the rubric should not know which configuration
produced the rollout. If a single person must do both, score from recorded video in a
shuffled batch afterwards. TRI found a **2.31% grader discrepancy** on QA of ~27% of
their rollouts even with a rubric; expect worse without blinding.

**Log everything per trial.** Config ID, bundle index, timestamp, ambient temperature if
available, calibration hash, raw video, full timing trace, rubric score, free-text
failure mode. Qualitative failure-mode description is one of the four practices
recommended by Kress-Gazit et al. (arXiv:2409.09491) and is usually what actually tells
you what to fix.

---

## 7) Experiments

### 7.1 E1 — Fidelity sweep

**Question.** Which model family × precision × hardware target combinations clear a
target success rate?

**Governing constraint.** Two estimands per cell — as-deployed (primary) and matched
(secondary), with the full control stack recorded per trial (§3).

Three axes, deliberately **sampled rather than crossed** — the full grid is
4 × 4 × 3 = 48 cells ≈ 30 hours of pure trial time, before resets and drift control.

| Axis | Levels |
|------|--------|
| Model family | ACT, SmolVLA, Pi0.5, GR00T N1.7 |
| Precision | bf16 (reference), fp8, int8, int4 |
| Hardware target | Workstation GPU, workstation + TensorRT, Jetson-class edge |

> **Review comment:** Unless training budgets, augmentation, input resolution,
> hyperparameter tuning, checkpoint selection, and controller settings are made
> comparable, E1 estimates the performance of bundled trained systems, not an isolated
> “model family” effect. That operational comparison is valid, but it should be named
> accordingly. The adaptively sampled grid also cannot estimate independent main effects
> or interactions for family, precision, and hardware; limit conclusions to the tested
> configurations. “Workstation + TensorRT” is a software/runtime path, not a separate
> hardware target.

Sampling strategy — three stages, each gated on the previous:

- **Stage 1 (7 cells).** All four families at bf16 on the workstation, each run at the
  common feasible horizon (8 steps / 3.75 Hz) and at its own native maximum (§3.5);
  Pi0.5's two points coincide.
  Establishes the success baseline and tests H1/H2 directly against our existing MAE
  table. **This is the experiment that resolves the Pi0.5-vs-GR00T inversion, and it
  should be run first regardless of whether anything else proceeds.**
- **Stage 2 (≤6 cells).** Precision sweep on the two best families from Stage 1. Tests
  H10. Per QCRL, score both in-distribution bundles and a shifted bundle (altered
  lighting / novel distractor), since quantization damage is distribution-dependent.
- **Stage 3 (≤4 cells).** Best two configurations on the edge target. This is where the
  timing metrics finally become discriminative. Isaac-GR00T documents N1.7 at ~28 Hz on
  Jetson AGX Thor under TensorRT versus ~40 Hz on an RTX PRO 6000, so the common feasible
  rate on the edge target will be lower than on the workstation — recompute the matched
  point per hardware target (§3.3) rather than carrying the workstation's over.

> **Review comment:** Selecting the top two families from noisy N=50 Stage-1 outcomes
> creates winner's curse. Predefine the selection endpoint, tie/indifference rule,
> multiplicity handling, and whether Stage-1 observations will be reused for final
> inference; confirmation on a fresh bundle is preferable.

**Screening gate before any hardware time.** Run the existing open-loop eval on every
candidate. Reject any checkpoint whose overall MAE exceeds the family's best by >2×
(this is the established GR00T smoke-test routine generalized). This is a *within-family*
gate only, per H1/H2.

> **Review comment:** The 2× threshold has no validated sensitivity for hardware
> success, so it could reject the eventual best policy while relying on the proxy this
> document correctly calls unvalidated. Use it only as a safety/sanity check for broken
> checkpoints, or validate its false-rejection behavior before making it an outcome gate.

### 7.2 E2 — Data scaling

**Question.** How many demonstrations, and of what kind, to reach a target success rate?

**The design issue that must be confronted first.** Our dataset is 50 episodes of one
task, one object, one scene, one lighting condition. In Lin et al.'s terms that is
**one environment-object pair**. Their central finding is that with environment and
object held fixed there is **no clear power-law relationship between demonstration count
and generalization** (r = −0.62 / −0.79), and that performance saturates at roughly 400
demos for 8 pairs, 800 for 16, 1600 for 32 — *the ceiling moves with diversity, not with
demo count*. RT-1's Table 7 makes the same point in reverse: dropping 25% of tasks while
retaining 97% of the data cost as much generalization (73 → 54) as dropping half the data
(73 → 50).

**Therefore a demo-count-only sweep on the current dataset would measure the saturating
regime and conclude "more data doesn't help" — an artifact of fixed diversity, not a
finding.** The single-task decision for v1 does not prevent this: *single task is not
single env-object pair.* Diversity can be varied within the pick-and-place task.

**Arm A — demo count at fixed diversity (uses existing data).**
Subsample to 10 / 20 / 30 / 40 / 50 episodes, 3 seeds each, retrain, evaluate. 5 points
× 3 seeds = 15 training runs; evaluate the 3 seeds of each count as one pooled
configuration. **Expected result: early saturation.** That is a legitimate and useful
finding — it tells us collecting more of the same is wasted effort — but it must be
reported as "saturating at fixed diversity," not as "data doesn't help."

> **Review comment:** Random subsampling does not hold diversity or quality fixed: pose,
> trajectory, speed, and recovery coverage may change with count. Build stratified,
> nested subsets; distinguish subset seeds from training seeds; and report coverage
> statistics. Do not pool the three trained seeds into one configuration, because that
> hides training variance and treats rollouts sharing weights as independent. Retain
> seed identity and use a hierarchical analysis. Finally, the cited saturation points
> are in the hundreds of demonstrations and do not establish saturation by 50, so
> “early saturation” should remain a hypothesis.

**Arm B — diversity at fixed count (requires new recording).**
Hold total episodes at 50 and vary how they are distributed:

| Condition | Composition |
|-----------|-------------|
| D1 | 50 episodes, 1 object × 1 placement region × 1 lighting (current dataset) |
| D2 | 50 episodes, 2 objects × 2 placement regions |
| D3 | 50 episodes, 4 objects × 4 placement regions |
| D4 | 50 episodes, 4 objects × 4 regions × 2 lighting conditions |

> **Review comment:** D1–D4 do not isolate diversity. At fixed total count, broader
> coverage necessarily reduces examples per condition, so the estimand is a
> breadth-versus-density tradeoff. The conditions also add factors cumulatively rather
> than factorially. In addition, D1 is old data while D2–D4 are newly collected, which
> confounds diversity with operator practice, calibration, camera setup, and recording
> date. Re-record a matched D1 control in the same randomized collection campaign or
> explicitly model these limitations.

Evaluate each on both an in-distribution bundle and a held-out bundle (unseen object
instance and placement). **H9 predicts D1→D4 improves held-out success substantially
while in-distribution success is roughly flat.** If that holds, the project's data
strategy should shift from "record more episodes" to "record more conditions," which is
a materially different and considerably cheaper instruction.

> **Review comment:** Define each distribution shift separately and use multiple held-out
> instances with matched difficulty; one novel object-plus-placement bundle confounds
> generalization with intrinsic task difficulty. Also avoid calling diverse collection
> “considerably cheaper” until collection/setup cost per performance gain is measured.

**Arm C — the joint frontier (conditional on A and B).**
Having fixed the better axis, extend it: if diversity dominates, run 8 and 16
env-object pairs at ~50 demos each (Lin et al.'s recommended operating point is 32 pairs
× 50 demos, which is 1,600 episodes — well beyond v1, but the first two points of that
curve are affordable and establish its slope).

**Fitting.** Fit on **error rate** (1 − normalized progress score), not raw success, to
match the convention of the only cross-paper exponent source. Sartor & Thompson's
meta-analysis of 327 papers gives priors of α ≈ −0.276 for data and β ≈ −0.246 for model
size, with the crucial split of **−0.389 on seen tasks versus −0.155 on unseen** —
generalization scales about 2.5× more slowly. Report fits with confidence bands and
refuse 3-parameter fits (including an irreducible-error term) at this few points; Lin et
al. explicitly declined to do so with 6 points, and we will have fewer.

> **Review comment:** Five count levels and four diversity conditions provide weak
> support for a scaling law once seed and rollout uncertainty are included. Pre-specify
> the likelihood, treatment of zero error, and comparison against simpler saturation
> models. Normalized ordinal-progress error is not automatically equivalent to the
> binary error used in external scaling studies. If cross-paper exponents are used as
> priors, justify their transportability and report sensitivity to weak or no external
> priors so heterogeneous literature does not dominate this small experiment.

### 7.3 E3 — Latency sensitivity

**Question.** How much does timing cost us, independent of model quality? This is the
only experiment that can establish causality for the timing metrics, and the only
genuinely novel one (§5, H3).

**Design.** Fix the model (best Stage-1 configuration from E1). Inject artificial delay
before the action chunk is committed, following RTC's protocol
([arXiv:2506.07339](https://arxiv.org/abs/2506.07339), NeurIPS 2025):

| Factor | Levels |
|--------|--------|
| Injected delay | +0 ms, +100 ms, +200 ms |
| Injected jitter | 0, ±25 ms uniform, ±50 ms uniform (at fixed mean) |
| Execution horizon | 5, 10, 16, 25 |

> **Review comment:** Horizon 25 is infeasible for GR00T's 16-action prediction chunk if
> that model wins Stage 1. Define model-feasible levels or express execution horizon as
> a fraction of prediction horizon so the intervention is valid and comparable.

The jitter arm at **fixed mean delay** is what separates H4 from H3 — without it, jitter
and mean latency move together and no attribution is possible.

Full grid is 3 × 3 × 4 = 36 cells, far beyond budget. Run two slices:
- **Slice 1 (delay × horizon, 12 cells)** at zero added jitter — the primary
  deadline-miss curve.
- **Slice 2 (jitter × horizon at +100 ms, 9 cells)** — tests H4 where the effect should
  be largest.

> **Review comment:** Slice 2 has 3 jitter levels × 4 horizons = 12 cells, not 9. Four
> zero-jitter cells overlap Slice 1, so the two slices contain 20 unique cells. Correct
> the arithmetic and include these cells in the hardware-time budget.

**Instrument deadline misses directly:** for every control update, log computed-by time
against the per-chunk deadline (§4.2). The deliverable is **success rate as a function of
measured deadline-miss rate**, which is the relationship nobody has published.

> **Review comment:** Randomized delay, jitter, and horizon can identify the total effects
> of those assigned interventions, but measured deadline-miss rate is a post-treatment
> mediator. Delay also changes observation staleness, and horizon directly changes policy
> behavior, so regressing success on miss rate does not isolate a causal cost per miss.
> Frame causal conclusions around the randomized interventions unless a defensible
> mediation or instrumental-variable analysis is added.

**Expectations and a specific warning.** RTC found synchronous inference degrades
linearly with injected latency while RTC-style chunking held flat, and — importantly —
that **both temporal-ensembling variants failed outright at +100/+200 ms, producing
oscillations that tripped the robot's protective stop**. If temporal ensembling is
enabled anywhere in our stack, expect hard failures in the high-delay cells, and treat
protective stops as a recorded outcome rather than a discarded trial. Note also an
unresolved disagreement in the literature: ACT reports temporal ensembling helps
(+3.3%), π0 reports it *hurt* and was abandoned. Do not assume either; our stack should
measure it.

> **Review comment:** Sleeping before commit reproduces timing delay but not compute
> contention, preprocessing slowdown, thermal throttling, dropped frames, or altered
> acquisition. Limit external claims to artificial commit delay/jitter unless a
> representative contention intervention is added. Because some cells are expected to
> trigger oscillation, pre-specify per-cell and session-level safety stopping criteria;
> recording protective stops does not justify repeatedly running a hazardous condition.

**On H7's non-monotonicity.** ACT's chunk-size ablation found k=1 → ~1% and k=100 → ~44%
success, with decline only past k=200. Short horizons are not safe by default — they
destroy temporal consistency. The horizon sweep must therefore cover both sides of the
expected optimum, which is why it starts at 5 rather than 1 and extends to 25.

---

## 8) Turning the results into a decision rule

The deliverable is not a table; it is a function:

```
inputs:  target_success_rate, hardware_target, latency_budget
output:  cheapest sufficient configuration + required demo count + uncertainty
```

Built in three pieces:

1. **Feasibility filter (deterministic).** From E1/E3 timing: discard configurations
   whose p99 end-to-end latency exceeds the chunk deadline at the required execution
   horizon on the target hardware. This is a hard constraint and needs no statistics.

> **Review comment:** Estimated p99 is uncertain and workload-dependent, so this filter
> is not deterministic. Rejecting any configuration whose point estimate exceeds the
> deadline also assumes every tail violation is unacceptable, which conflicts with E3's
> purpose of measuring the outcome effect of misses. Define an allowable miss-rate or
> risk criterion and propagate uncertainty in the tail estimate.

2. **Success model.** Logistic regression of per-trial graded outcome on
   `model_family + precision + log(demos) + diversity_conditions + deadline_miss_rate`,
   with the E2 power-law fit supplying the data term. Report posterior predictive
   intervals, not point estimates — with ~27-point resolution per cell, a point estimate
   is false precision.

> **Review comment:** Ordinary logistic regression is not valid for a five-level graded
> response without discarding or misrepresenting its ordering. Use an ordinal or
> stage-transition model and test its assumptions, plus a separate binomial model for
> score-4 success. A single additive fit also cannot safely pool these selected,
> structurally incomplete experiments: account for seed, bundle, session, hardware,
> distribution shift, execution horizon, and key interactions such as model×precision
> and horizon×delay. E2 does not name which families are retrained and E3 uses only one
> winner, so narrow the promised per-configuration output unless those experiments are
> repeated across candidates.

3. **Operating curve.** For each surviving configuration, success as a function of
   execution horizon, so the user sees the latency/accuracy tradeoff rather than one
   pre-chosen operating point.

**Extrapolation limits, stated in the output.** The model may not extrapolate beyond the
measured demo range, to unmeasured hardware, or to other tasks. Given generalization's
much shallower scaling exponent (−0.155 vs −0.389), out-of-distribution predictions from
in-distribution fits will be optimistic. The predictive model should refuse rather than
extrapolate, and say so.

---

## 9) Implementation roadmap

Ordered by value per unit of effort. Steps 1–3 are cheap and unblock everything.

### 9.1 Extend the open-loop timing block *(hours)*
Both [scripts/open_loop_eval.py](scripts/open_loop_eval.py) and
[scripts/open_loop_eval_groot.py](scripts/open_loop_eval_groot.py) already share an
output schema — keep them in lockstep. Add to `TimingAggregate.metrics()`:
`p99_ms_per_forward`, `std_ms`, `iqr_ms`, `p99_minus_p50_ms`. Add a new `resource`
block: `total_parameters`, `trainable_parameters`, `peak_memory_allocated_mib`,
`peak_memory_reserved_mib`, `dtype`, `device_name`. Add
`effective_real_time_factor` (RTF recomputed against execution horizon, §4.3).

### 9.2 Closed-loop success harness *(the critical piece)*
New `scripts/closed_loop_eval.py` wrapping `lerobot-rollout`. Per trial it must record:
bundle index, config ID, per-stage timing trace (spans A–E, §2), achieved replanning
rate, deadline misses against both deadlines, NVML utilization samples, rubric score,
free-text failure mode, and video path. Emits one JSON per session in a schema that
extends the existing eval JSON rather than inventing a new one.

### 9.3 Trial-management tooling *(small, prevents protocol violations)*
A bundle generator (fixed, seeded initial conditions), a randomized interleaved run
scheduler, a blinded scoring UI that replays video in shuffled order, and the reference-
configuration drift check (§6.4).

### 9.4 Latency injection *(small)*
A configurable delay + jitter wrapper around the policy call, for E3. Must inject before
chunk commit so the executor genuinely experiences the deadline pressure.

### 9.5 Analysis *(small)*
Wilson intervals, sequential stopping rule, paired comparison, power-law fit with bands.
The power and interval figures in §6 are reproducible with:

```bash
python3 -I -c "
import math
za, zb = 1.959963985, 0.8416212336
def wilson(k, n, z=za):
    p = k/n; d = 1 + z*z/n
    c = (p + z*z/(2*n))/d
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return c-h, c+h
def n_one(p0, p1):   # vs a fixed threshold
    return ((za*math.sqrt(p0*(1-p0)) + zb*math.sqrt(p1*(1-p1)))**2)/((p1-p0)**2)
def n_two(p1, p2):   # config vs config, per arm
    pb = (p1+p2)/2
    return ((za*math.sqrt(2*pb*(1-pb)) + zb*math.sqrt(p1*(1-p1)+p2*(1-p2)))**2)/((p1-p2)**2)
print(wilson(35, 50), n_one(.5,.7), n_two(.5,.7))
"
```

### 9.6 Run order
E1 Stage 1 → E2 Arm A (reuses existing data, no new recording) → E3 Slice 1 →
E1 Stages 2–3 → E2 Arms B/C. E1 Stage 1 alone resolves the question that motivated this
document and should not wait for the rest.

> **Review comment:** Stage 1 resolves only the bf16 workstation closed-loop baseline;
> it cannot determine target-hardware feasibility, precision tradeoffs, required data,
> or the cheapest configuration. Add an explicit budget for training runs, data
> collection, hardware trials, resets, drift references, confirmation bundles, and
> repeats. After correcting E3, the proposed program already includes 20 unique E3 cells
> in addition to E1 and E2, so value-based stopping priorities are needed. The analysis
> roadmap should also name the paired ordinal/binomial methods and hierarchical effects
> required by the protocol rather than only listing generic fits.

---

## 10) Limitations

Stated so that results are not over-read later.

- **Single task, single embodiment.** Nothing here transfers to another task or robot
  without re-measurement. The field's evidence is that transfer is poor: LIBERO-Plus
  drops aggregate success from 95% to below 30% under perturbation; LIBERO-PRO sees
  >90% models collapse to 0.0% when the target object is swapped.
- **Hardware-only, no simulator cross-check.** We cannot run the thousands of rollouts
  that would make the scaling fits tight. Prediction-powered approaches that blend sim
  and real (SureSim, arXiv:2510.04354) are unavailable to us.
- **Trial-count ceiling.** ~27-point resolution between configurations (§6.2). Several
  comparisons we would like to make are simply not resolvable at this budget, and the
  honest output for those is "indistinguishable," not a ranking.

> **Review comment:** The ~27-point figure comes from an independent, binary two-arm
> calculation, whereas the planned design uses paired bundles and graded outcomes.
> Resolution is endpoint- and design-specific; report separate detectable effects for
> the binary paired decision and ordinal analysis rather than carrying one number into
> every conclusion.

- **Scorer subjectivity** remains even with a rubric and blinding (TRI measured 2.31%
  grader discrepancy).
- **Drift** is partially but not fully controlled; the reference-configuration check
  detects it rather than preventing it.
- **GR00T run-to-run variance of 5–6%** from non-deterministic augmentation is
  documented by NVIDIA and is of the same order as effects we care about. GR00T
  configurations may need repeated training seeds to be compared fairly.

> **Review comment:** Training stochasticity is not unique to GR00T. All families can
> vary with initialization, data order, augmentation, and checkpoint selection. Either
> define the fixed deployed checkpoint as the estimand or repeat training consistently
> across families and model seed effects; otherwise E1 and E2 use inconsistent notions
> of a “configuration.”

- **The predictive model is interpolation only** (§8).

---

## 11) References

Verified directly against arXiv/HuggingFace/GitHub.

> **Review comment:** This statement conflicts with the later note that several sources
> supplying central numerical claims were not independently re-read. Verify those claims
> before they justify design choices or quoted effect sizes, especially VLA-HWBench,
> QCRL, Beyond Binary Success, LIBERO-RIG, AnyRank, and MINERVA; otherwise qualify the
> opening statement and mark the affected rationale as provisional.

**Benchmarks and protocol**
- OpenVLA — https://arxiv.org/html/2406.09246v3 (**Appendix D.4 / Table 11** is the key citation for §3)
- OpenVLA-OFT — https://arxiv.org/abs/2502.19645
- π0 — https://arxiv.org/html/2410.24164v4
- GR00T N1 — https://arxiv.org/html/2503.14734v2
- Isaac-GR00T (N1.7 TensorRT figures; 5–6% variance note) — https://github.com/NVIDIA/Isaac-GR00T
- SmolVLA (**only published SO-101 numbers**: Pick-Place-Lego ACT 70/40 vs SmolVLA 90/50) — https://arxiv.org/abs/2506.01844
- LIBERO — https://arxiv.org/abs/2306.03310 · CALVIN — https://arxiv.org/abs/2112.03227 · RoboCasa — https://arxiv.org/abs/2406.02523
- SimplerEnv (MMRV) — https://arxiv.org/abs/2405.05941 · RoboArena — https://arxiv.org/abs/2506.18123

**Latency and real-time**
- Real-Time Chunking (**E3's template**) — https://arxiv.org/abs/2506.07339
- LeRobot async inference — https://huggingface.co/blog/async-robot-inference
- ACT — https://arxiv.org/abs/2304.13705 · Diffusion Policy — https://arxiv.org/abs/2303.04137

**Scaling**
- Lin et al., Data Scaling Laws in Imitation Learning — https://arxiv.org/abs/2410.18647
- Sartor & Thompson, Neural Scaling Laws in Robotics — https://arxiv.org/abs/2405.14005
- RT-1 (Table 7 diversity ablation) — https://arxiv.org/abs/2212.06817 · RT-2 — https://arxiv.org/abs/2307.15818
- Open X-Embodiment — https://arxiv.org/abs/2310.08864 · DROID — https://arxiv.org/abs/2403.12945

**Evaluation methodology**
- Kress-Gazit et al., Robot Learning as an Empirical Science — https://arxiv.org/abs/2409.09491
- TRI, A Careful Examination of Large Behavior Models — https://arxiv.org/abs/2507.05331
- Policy Comparison with Near-Optimal Stopping (RSS 2025) — https://arxiv.org/abs/2503.10966
- AutoEval — https://arxiv.org/abs/2503.24278
- Brown, Cai & DasGupta, Interval Estimation for a Binomial Proportion — https://doi.org/10.1214/ss/1009213286

**Secondary — resolved via the arXiv API but not independently re-read.** Treat the
specific figures as indicative: VLA-HWBench (arXiv:2610.34717), VLA workload
characterization (arXiv:2610.05062), QCRL (arXiv:2610.15675), ActQuant
(arXiv:2605.24011), MINERVA (arXiv:2609.03715), TinyVLA (arXiv:2409.12514),
LIBERO-Plus (arXiv:2510.13626), LIBERO-PRO (arXiv:2510.03827), LIBERO-RIG
(arXiv:2610.18843), Beyond Binary Success (arXiv:2603.13616), AnyRank
(arXiv:2610.14603), SureSim (arXiv:2510.04354), Xiaomi-Robotics-1 (arXiv:2607.15330).

> **Do not cite** the following — searched and confirmed not to exist: "Latency is all
> you need"; "How to Train Your Robot Generalist"; "Towards Reproducible Robot Learning
> Evaluation"; "Just Enough Trials?"; "A Statistical Guide to Robot Evaluation".
> Several figure-only values (Lin et al.'s fitted exponents, RTC's throughput curves,
> π0.5's location sweep, OpenVLA's per-GPU throughput chart) are described qualitatively
> here on purpose and must not be converted into quoted numbers without reading the
> source figures.

---

## 12) Related docs

- [docs/open_loop_eval_smolvla_pi05.md](../open_loop_eval_smolvla_pi05.md) — the proxy metrics this document seeks to validate
- [docs/deploy_so101_hardware.md](../deploy_so101_hardware.md) — the rollout path the closed-loop harness wraps
- [docs/groot_finetune_lessons.md](../groot_finetune_lessons.md) — checkpoint-selection practice the screening gate generalizes
