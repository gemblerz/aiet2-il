# Finetune Isaac-GR00T N1.7 on SO101 overhead dataset

Direct finetune using the NVIDIA [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) repo (not LeRobot's `groot` wrapper), targeting the local `so101_overhead` dataset.

## Inputs assumed

| Item | Env var | Default |
|------|---------|---------|
| Isaac-GR00T repo | `ISAAC_GR00T_DIR` | `$REPO_ROOT/../Isaac-GR00T` (sibling checkout) |
| Dataset (read-only source) | `DATASET_SRC` | *(required — must be set)* |
| Base model | `BASE_MODEL_PATH` | `nvidia/GR00T-N1.7-3B` |
| Embodiment tag | `EMBODIMENT_TAG` | `NEW_EMBODIMENT` |

Override any of these via the env vars shown above.

## Dataset facts

- LeRobot **v3.0** format (needs conversion to v2.1).
- 5 action/state dims: `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, gripper` (no `wrist_roll`, unlike the stock SO100).
- 2 cameras: `observation.images.top`, `observation.images.side` (mapped to `top`/`side` in GR00T).
- 50 episodes, 17 187 frames, 30 fps, single task `"Pick up the target and place it in the flask"`.
- Videos encoded as **AV1** — `torchcodec` requires H.264, so they are re-encoded in the prep step.

## 0) One-time setup

```bash
# Isaac-GR00T uv env (GPU deps included)
cd "$ISAAC_GR00T_DIR"       # or wherever you cloned Isaac-GR00T
uv sync --python 3.12

# Hugging Face login — nvidia/Cosmos-Reason2-2B (loaded by every GR00T ckpt) is gated
uv run hf auth login
```

ffmpeg and ffprobe must be on `PATH` (FFmpeg 4-7). On Ubuntu 25.10+/26.04 install the FFmpeg<8 runtime per the Isaac-GR00T README.

## 1) Launch finetune

```bash
cd <repo-root>
chmod +x scripts/finetune_groot_isaac_so101.sh

# single GPU, defaults — point DATASET_SRC at your v3.0 so101_overhead copy
DATASET_SRC=/path/to/so101_overhead/dataset \
CUDA_VISIBLE_DEVICES=0 \
  ./scripts/finetune_groot_isaac_so101.sh
```

The script will, on first run:

1. Copy the dataset to `artifacts/datasets/so101_overhead_groot/dataset/` (shared source is never modified).
2. Install the `scripts/lerobot_conversion` subenv under the Isaac-GR00T repo (uv venv + editable install).
3. Convert the local copy from v3.0 → v2.1 (`convert_v3_to_v2.py` leaves the v3 copy under `..._v3.0/`).
4. Re-encode per-episode AV1 videos to H.264 via `examples/SimplerEnv/convert_av1_to_h264.py`.
5. Install our `scripts/groot_isaac/so101_overhead_modality.json` into `meta/`.
6. Invoke Isaac-GR00T's `examples/finetune.sh` with our modality config.

Subsequent runs detect the prepared dataset and skip prep.

Pass extra `launch_finetune.py` args after `--`:

```bash
./scripts/finetune_groot_isaac_so101.sh -- --learning_rate 5e-5
```

## 2) Multi-GPU

```bash
CUDA_VISIBLE_DEVICES=0,1 NUM_GPUS=2 GLOBAL_BATCH_SIZE=32 \
  ./scripts/finetune_groot_isaac_so101.sh
```

`examples/finetune.sh` runs `torchrun` when `NUM_GPUS > 1`, otherwise plain `python`.

## 3) Common overrides

| Env var | Default | Effect |
|---------|---------|--------|
| `NUM_GPUS` | `1` | GPUs for torchrun |
| `GLOBAL_BATCH_SIZE` | `32` | Global batch size across GPUs |
| `MAX_STEPS` | `80000` | Total optimizer steps |
| `SAVE_STEPS` | `5000` | Checkpoint interval |
| `DATALOADER_NUM_WORKERS` | `4` | DataLoader workers per rank |
| `USE_WANDB` | `0` | `1` to enable W&B logging |
| `OUTPUT_DIR` | `artifacts/train/groot_isaac_so101_overhead` | Checkpoint root (a `_<timestamp>` suffix is appended) |
| `SKIP_PREP` | `0` | `1` to skip dataset prep (use when the local copy is already prepared) |
| `FORCE_REPREP` | `0` | `1` to wipe and redo prep (and the `_v3.0` backup) |
| `LEARNING_RATE` | `1e-4` | Peak LR for the AdamW cosine schedule. Requires upstream Isaac-GR00T patch — see note below. |
| `TUNE_TOP_LLM_LAYERS` | `4` | Number of top Qwen3-VL LLM layers to unfreeze. `0` keeps the LLM fully frozen (default upstream behavior). Requires upstream Isaac-GR00T patch — see note below. |

> **Note on `LEARNING_RATE` and `TUNE_TOP_LLM_LAYERS`:** stock Isaac-GR00T hardcodes LR to `1e-4` in `examples/finetune.sh` and does not expose `tune_top_llm_layers` through `FinetuneConfig`. The wrapper assumes two small upstream patches: (1) change `--learning_rate 1e-4` in `examples/finetune.sh` to `--learning_rate "${LEARNING_RATE:-1e-4}"`, and (2) add a `tune_top_llm_layers: int = 0` field to `gr00t/configs/finetune_config.py` with a corresponding `config.model.tune_top_llm_layers = ft_config.tune_top_llm_layers` line in `gr00t/experiment/launch_finetune.py`. Without those patches, these two env vars have no effect and training uses the stock LR/freeze defaults.

## 4) Output paths

```text
Prepared dataset:  artifacts/datasets/so101_overhead_groot/dataset/
                   (v3 backup at artifacts/datasets/so101_overhead_groot/dataset_v3.0/)
Checkpoints:       artifacts/train/groot_isaac_so101_overhead_<timestamp>/checkpoint-<step>/
Train log:         artifacts/logs/groot_isaac_so101_overhead_<timestamp>.log
```

## 5) Open-loop evaluation

After a checkpoint lands, compare predicted vs ground-truth actions on a training trajectory:

```bash
cd "$ISAAC_GR00T_DIR"
uv run python gr00t/eval/open_loop_eval.py \
  --dataset-path <repo-root>/artifacts/datasets/so101_overhead_groot/dataset \
  --embodiment-tag NEW_EMBODIMENT \
  --model-path <repo-root>/artifacts/train/groot_isaac_so101_overhead_<ts>/checkpoint-10000 \
  --traj-ids 0 \
  --execution-horizon 16 \
  --steps 400 \
  --modality-keys single_arm gripper
```

See `getting_started/finetune_new_embodiment.md` in the Isaac-GR00T repo for how to read the resulting MSE/MAE trend.

For a repo-local comparison that mirrors the output schema used by [scripts/open_loop_eval.py](../scripts/open_loop_eval.py) (so smolvla / pi05 / gr00t results slot into the same tables), use [scripts/open_loop_eval_groot.py](../scripts/open_loop_eval_groot.py).

## 6) Files added by this guide

- [scripts/finetune_groot_isaac_so101.sh](../scripts/finetune_groot_isaac_so101.sh) — orchestrator
- [scripts/groot_isaac/so101_overhead_modality.json](../scripts/groot_isaac/so101_overhead_modality.json) — installed into `meta/modality.json`
- [scripts/groot_isaac/so101_overhead_config.py](../scripts/groot_isaac/so101_overhead_config.py) — modality config registered against `NEW_EMBODIMENT`
