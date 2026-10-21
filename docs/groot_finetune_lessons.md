# Lessons learned: finetuning Isaac-GR00T N1.7 on a new embodiment

**Audience:** engineers finetuning NVIDIA Isaac-GR00T N1.7 on a custom embodiment (new robot not in the pre-registered list — e.g. SO-101, a custom arm, etc.) using the Isaac-GR00T training stack. Assumes you've already read Isaac-GR00T's `getting_started/finetune_new_embodiment.md` and gotten `examples/finetune.sh` to run once.

This is a writeup of what *actually* works on a small (~17 k frame) single-arm pick-and-drop dataset, after three failed training iterations taught us what the stock recipe gets wrong.

---

## TL;DR

The stock Isaac-GR00T recipe (`MAX_STEPS=10000`, `LR=1e-4`, LLM fully frozen) **does not learn a new embodiment on a small dataset**. Loss plateaus at ~0.95; eval MAE lands at ~23° — unusable.

Fixing it is a three-change recipe:

1. **Unfreeze the top 4 LLM layers** of the Qwen3-VL backbone. Fully frozen = not enough trainable surface; fully unfrozen = OOM. Top-4 is the sweet spot.
2. **Lower the learning rate** (3e-5 instead of the hardcoded 1e-4) once you've unfrozen LLM layers. The default LR is fine for the first ~15 k steps but then diverges because LLM layers are more LR-sensitive than the DiT head.
3. **Use `BASE_MODEL_PATH` to resume from the trough, not `--resume_from_checkpoint`.** Resume restores the diverging optimizer/scheduler state; what you want is a fresh optimizer + fresh LR schedule starting from good weights.

Final result on our dataset: open-loop MAE **4.8°** (down from 23° with the stock recipe), 2× lower than SmolVLA was ever going to be beaten but within shouting distance.

---

## The three iterations and what each taught us

### v1 — stock Isaac defaults (DO NOT USE)

```bash
MAX_STEPS=10000
LEARNING_RATE=1e-4            # Isaac hardcodes this
TUNE_TOP_LLM_LAYERS=0         # LLM fully frozen (Isaac default)
```

- Loss plateaued at **0.95** by step 1000 and never dropped.
- Open-loop MAE on checkpoint-10000: **23°**.
- Model essentially produces noise around the mean action; `per_horizon[0]` ≈ 17° (should be ≤ 3° for a usable policy).

**Why it fails:** with the entire Qwen3-VL backbone frozen (`tune_llm=False`, `tune_visual=False`), only the ~1.3 B DiT head + ~200 M projectors + VLLN get updates. For an embodiment Gr00t has never seen before, that trainable surface isn't enough to adapt the model to a new state/action distribution. The stock Isaac recipe assumes you're finetuning on one of the pre-registered embodiments (DROID, Agibot, Franka+RobotiQ, UR, etc.) which share enough structure with pretraining that the DiT head alone can map them.

**Lesson:** for a genuinely new embodiment, you need more trainable surface than the stock recipe provides.

### v2 — unfreeze top-4 LLM layers, but LR too hot

```bash
MAX_STEPS=80000
LEARNING_RATE=1e-4            # still stock
TUNE_TOP_LLM_LAYERS=4         # NEW — requires Isaac patch, see below
```

- Loss dropped from 1.17 → **0.157 at step ~15 000** (healthy monotonic descent).
- Open-loop MAE at step 15 000: **7.15°**. Dramatic improvement over v1.
- Then, between step 18 000 and 24 000:
  - Loss started climbing (0.17 → 0.31).
  - Grad norm spiked 5–10× (0.3 → 2.85).
  - Open-loop MAE regressed to ~10°.

Classic LR-too-high divergence after the model has done its initial learning. The newly-unfrozen top-4 Qwen3-VL layers are more LR-sensitive than the DiT head; a peak LR of 1e-4 that was fine for 15 k steps eventually pushes those layers out of their trough.

**Lesson:** when you unfreeze any portion of the LLM, you must either (a) lower the peak LR, (b) use a shorter LR schedule, or (c) actively monitor and stop at the trough. You cannot keep the stock 1e-4 and run for 80 k steps.

### v3 — resume from the trough at lower LR (THE KEEPER)

The adjustment that made it work:

```bash
# Resume from v2's TROUGH (step 15 000), not its latest (step 20 000)
BASE_MODEL_PATH=<path>/gr00t-n1.7-...v2.../checkpoint-15000

# Fresh output dir (new timestamp)
OUTPUT_DIR=<path>/gr00t-n1.7-...-lowlr

# Fresh optimizer, fresh LR schedule
MAX_STEPS=15000               # 15 k new steps with a fresh schedule
LEARNING_RATE=3e-5            # 3× lower than the one that caused divergence
SAVE_STEPS=2500               # finer checkpointing to find the next trough
TUNE_TOP_LLM_LAYERS=4         # same as v2

# Same effective batch as v2 (bs=2 × 2 GPU × grad_accum=16 = 32)
GLOBAL_BATCH_SIZE=2 NUM_GPUS=2
# ... + --gradient_accumulation_steps 16 as an extra arg
```

- Loss dropped **monotonically** from 0.164 (= checkpoint-15000's level) down to **0.072** at step 15 000.
- Grad norm stayed between 0.03–0.18 throughout — well below even v2's healthy baseline.
- Open-loop MAE on final checkpoint: **4.82°** (closed-loop effective MAE: 3.37°).

Compared to v2's trough: another 1.5× improvement for 15 k more steps of compute.

---

## Progression summary

| Config | Loss trough | Overall MAE | Why |
|---|---|---|---|
| v1 — frozen LLM, LR = 1e-4 | 0.95 | 23.5° | Not enough trainable surface |
| v2 — top-4 LLM unfrozen, LR = 1e-4 | 0.157 | 7.15° | Right surface, LR too hot for full schedule |
| **v3 — resumed at LR = 3e-5** | **0.072** | **4.82°** | Lower LR let it keep learning without diverging |

---

## Nine lessons for a colleague doing the same thing

### Architecture / recipe

1. **Unfreeze some LLM layers.** `TUNE_TOP_LLM_LAYERS=4` is the right starting point for a new embodiment. Fully frozen is useless; fully unfrozen (`tune_llm=True`) is memory-prohibitive on consumer GPUs.
2. **Lower the LR when you unfreeze.** 1e-4 is fine for the first ~15 k steps but will diverge in a longer run. 3e-5 is a safe default once you have LLM layers in the mix.
3. **Watch grad norm, not just loss.** Grad norm leads divergence by a few hundred steps. Threshold: healthy ≤ 0.5, warning ≥ 1.0, divergence likely ≥ 2.0. The run is still "learning" (loss stable) while grad norm climbs — then suddenly loss turns up.

### Checkpointing and model selection

4. **The best checkpoint is the trough, not the latest.** `SAVE_STEPS=2500` gives you enough granularity. Smoke-test every saved checkpoint afterward (see item 8) to pick the actual winner. Don't assume the last checkpoint wins — divergence can erase gains invisibly.
5. **To resume from a specific checkpoint with a fresh LR schedule, use `BASE_MODEL_PATH=<path>` — not `--resume_from_checkpoint`.** The latter restores the optimizer momentum/variance and scheduler state from the diverging run; you'll just resume divergence. `BASE_MODEL_PATH` treats the checkpoint as a new base model: fresh optimizer, fresh LR schedule.

### Infrastructure / Isaac-GR00T specifics

6. **Isaac's `examples/finetune.sh` hardcodes `--learning_rate 1e-4`.** No env override. Patch to `--learning_rate "${LEARNING_RATE:-1e-4}"` to make it configurable.
7. **Isaac's `FinetuneConfig` doesn't expose `tune_top_llm_layers`.** The underlying model code at `gr00t/model/modules/qwen3_backbone.py` already supports it, but you need two one-line patches to wire it through:
   - Add `tune_top_llm_layers: int = 0` field to `gr00t/configs/finetune_config.py`.
   - Add `config.model.tune_top_llm_layers = ft_config.tune_top_llm_layers` to `gr00t/experiment/launch_finetune.py` next to the other `config.model.tune_*` lines.

### Evaluation / workflow

8. **One-off smoke-test routine for picking the trough:** 100 steps across 5 episode-starts (`--max_episodes 5 --max_steps_per_episode 20`) takes ~2 min per checkpoint and gives a MAE number good enough to rank candidates. Only run the full 500-step eval on the winner.
9. **Dataset epoch math is misleading in Isaac.** `MAX_STEPS=10000` at `effective_batch=32` ≈ 1 "shard epoch" on a ~17 k frame dataset — not "a lot of training." For comparison, SmolVLA and Pi0.5 trained 8 real epochs. If you want parity against other VLAs, budget accordingly (expect ~80 k steps total across v2 + v3 at effective batch 32).

### Housekeeping

- **HF auth is required.** `nvidia/Cosmos-Reason2-2B` (the Qwen3-VL backbone that Gr00t loads at init time) is gated. `hf auth login` once per machine. Token expires every few weeks — if training suddenly fails to load the processor, that's probably it.

---

## The command that worked

After the two Isaac patches in lesson 6–7:

### Stage A (initial training, ~24 h on 2× 32 GB GPUs)

```bash
cd <repo-root>
DATASET_SRC=/path/to/so101_overhead/dataset \
OUTPUT_DIR=/path/to/output/gr00t-n1.7-so101-pickanddrop \
GLOBAL_BATCH_SIZE=2 NUM_GPUS=2 \
MAX_STEPS=15000 \
SAVE_STEPS=2500 \
TUNE_TOP_LLM_LAYERS=4 \
./scripts/finetune_groot_isaac_so101.sh --gradient_accumulation_steps 16
```

Stop when the loss trough is reached around step 15 k and grad norm starts climbing. (It will if you let it keep going past step 18 k.)

### Stage B (resume at lower LR, ~25 h)

```bash
cd <repo-root>
DATASET_SRC=/path/to/so101_overhead/dataset \
OUTPUT_DIR=/path/to/output/gr00t-n1.7-so101-pickanddrop-lowlr \
BASE_MODEL_PATH=/path/to/output/gr00t-n1.7-so101-pickanddrop_<stage_a_TS>/checkpoint-15000 \
GLOBAL_BATCH_SIZE=2 NUM_GPUS=2 \
MAX_STEPS=15000 \
SAVE_STEPS=2500 \
LEARNING_RATE=3e-5 \
TUNE_TOP_LLM_LAYERS=4 \
./scripts/finetune_groot_isaac_so101.sh --gradient_accumulation_steps 16
```

Pick the best checkpoint via smoke test (should be the final one — loss drops monotonically at this LR). Expect open-loop MAE ~5°.

---

## What's probably different for your embodiment

- **DOF count** — SO-101 is 5-DOF arm + gripper (6 action dims total). Your embodiment's action/state dims will differ; you'll need your own modality config (see Isaac-GR00T's `getting_started/finetune_new_embodiment.md`).
- **Dataset size** — if yours is much larger (say 100 k frames), the stock recipe might actually work because the DiT head sees more variety per epoch. The "unfreeze top-4 LLM" trick matters most for small datasets where the DiT head alone starves for signal.
- **Chunk size** — if you override Isaac's default action horizon of 16, the per-horizon curve shape changes and the "trough comes at ~0.15 loss" rule of thumb won't translate directly. Watch grad norm instead; it's embodiment-agnostic.
- **GPU count** — the recipe uses effective batch 32 (2 × 2 × 16). If you have more GPUs, decrease `--gradient_accumulation_steps` proportionally. If you have less VRAM, you may need to drop batch to 1 and increase accumulation.

---

## Related docs

- [`docs/groot_isaac_so101_overhead.md`](./groot_isaac_so101_overhead.md) — the full launch guide (not the lessons-learned, this file is).
- [`scripts/finetune_groot_isaac_so101.sh`](../scripts/finetune_groot_isaac_so101.sh) — the orchestrator wrapper.
- [`scripts/open_loop_eval_groot.py`](../scripts/open_loop_eval_groot.py) — the eval script with per-horizon + timing output.
