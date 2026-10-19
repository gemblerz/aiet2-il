#!/usr/bin/env bash
# Finetune NVIDIA Isaac-GR00T N1.7 (3B) on the SO101 overhead dataset.
#
# Pipeline:
#   1. Copy the shared v3.0 dataset into a repo-local workspace (shared source
#      is never modified).
#   2. Convert the local copy from LeRobot v3.0 to v2.1 (Isaac-GR00T requires
#      v2.1) using the Isaac-GR00T lerobot_conversion subenv.
#   3. Re-encode the per-episode videos from AV1 to H.264 (torchcodec cannot
#      decode AV1 reliably).
#   4. Install our modality.json into meta/ (describes the state/action layout
#      and camera key renaming for GR00T).
#   5. Launch Isaac-GR00T's examples/finetune.sh with our modality config and
#      the NEW_EMBODIMENT tag.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

ISAAC_GR00T_DIR="${ISAAC_GR00T_DIR:-$REPO_ROOT/../Isaac-GR00T}"
DATASET_SRC="${DATASET_SRC:-}"
DATASET_WORK_ROOT="${DATASET_WORK_ROOT:-$REPO_ROOT/artifacts/datasets/so101_overhead_groot}"
DATASET_WORK_NAME="${DATASET_WORK_NAME:-dataset}"
DATASET_WORK_PATH="$DATASET_WORK_ROOT/$DATASET_WORK_NAME"

MODALITY_JSON="${MODALITY_JSON:-$SCRIPT_DIR/groot_isaac/so101_overhead_modality.json}"
MODALITY_CONFIG_PY="${MODALITY_CONFIG_PY:-$SCRIPT_DIR/groot_isaac/so101_overhead_config.py}"

BASE_MODEL_PATH="${BASE_MODEL_PATH:-nvidia/GR00T-N1.7-3B}"
EMBODIMENT_TAG="${EMBODIMENT_TAG:-NEW_EMBODIMENT}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/artifacts/train/groot_isaac_so101_overhead}"
LOG_DIR="${LOG_DIR:-$REPO_ROOT/artifacts/logs}"

export NUM_GPUS="${NUM_GPUS:-1}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-32}"
export MAX_STEPS="${MAX_STEPS:-80000}"
export SAVE_STEPS="${SAVE_STEPS:-5000}"
export DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-4}"
export USE_WANDB="${USE_WANDB:-0}"
export LEARNING_RATE="${LEARNING_RATE:-1e-4}"
TUNE_TOP_LLM_LAYERS="${TUNE_TOP_LLM_LAYERS:-4}"

SKIP_PREP="${SKIP_PREP:-0}"
FORCE_REPREP="${FORCE_REPREP:-0}"

if [ ! -d "$ISAAC_GR00T_DIR" ]; then
  echo "Isaac-GR00T repo not found at: $ISAAC_GR00T_DIR" >&2
  echo "Set ISAAC_GR00T_DIR=... to override." >&2
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "'uv' is required (https://github.com/astral-sh/uv)." >&2
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  echo "ffmpeg and ffprobe are required (torchcodec needs FFmpeg 4-7)." >&2
  exit 1
fi

mkdir -p "$DATASET_WORK_ROOT" "$LOG_DIR" "$(dirname "$OUTPUT_DIR")"

prepare_dataset() {
  if [ "$FORCE_REPREP" = "1" ] && [ -d "$DATASET_WORK_PATH" ]; then
    echo "FORCE_REPREP=1: wiping $DATASET_WORK_PATH"
    rm -rf "$DATASET_WORK_PATH" "${DATASET_WORK_PATH}_v3.0"
  fi

  local info_json="$DATASET_WORK_PATH/meta/info.json"
  local modality_dst="$DATASET_WORK_PATH/meta/modality.json"

  if [ -f "$info_json" ] && [ -f "$modality_dst" ]; then
    local version
    version="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('codebase_version',''))" "$info_json")"
    if [ "$version" = "v2.1" ]; then
      echo "Dataset already prepared at $DATASET_WORK_PATH (v2.1, modality.json present). Skipping prep."
      return
    fi
  fi

  if [ -z "$DATASET_SRC" ]; then
    echo "DATASET_SRC is required (path to the LeRobot v3.0 so101_overhead dataset)." >&2
    echo "  export DATASET_SRC=/path/to/so101_overhead/dataset" >&2
    exit 1
  fi
  if [ ! -d "$DATASET_SRC" ]; then
    echo "Source dataset not found at: $DATASET_SRC" >&2
    exit 1
  fi

  if [ ! -d "$DATASET_WORK_PATH" ]; then
    echo "Copying dataset: $DATASET_SRC -> $DATASET_WORK_PATH"
    mkdir -p "$(dirname "$DATASET_WORK_PATH")"
    cp -r "$DATASET_SRC" "$DATASET_WORK_PATH"
  fi

  # Install the lerobot_conversion subenv on first use.
  pushd "$ISAAC_GR00T_DIR/scripts/lerobot_conversion" >/dev/null
  if [ ! -d ".venv" ]; then
    echo "Creating lerobot_conversion uv venv (one-time)."
    uv venv
    # shellcheck disable=SC1091
    source .venv/bin/activate
    uv pip install -e . --verbose
    deactivate
  fi
  # shellcheck disable=SC1091
  source .venv/bin/activate
  echo "Converting $DATASET_WORK_PATH from v3.0 to v2.1"
  python convert_v3_to_v2.py \
    --repo-id "$DATASET_WORK_NAME" \
    --root "$DATASET_WORK_ROOT"
  deactivate
  popd >/dev/null

  # torchcodec cannot decode the dataset's AV1 videos; re-encode to H.264 in place.
  echo "Re-encoding AV1 videos to H.264 (lossless): $DATASET_WORK_PATH/videos"
  pushd "$ISAAC_GR00T_DIR" >/dev/null
  uv run python examples/SimplerEnv/convert_av1_to_h264.py "$DATASET_WORK_PATH/videos"
  popd >/dev/null

  echo "Installing modality.json into $DATASET_WORK_PATH/meta/"
  cp "$MODALITY_JSON" "$DATASET_WORK_PATH/meta/modality.json"
}

if [ "$SKIP_PREP" = "0" ]; then
  prepare_dataset
else
  echo "SKIP_PREP=1: skipping dataset preparation."
fi

if [ ! -f "$DATASET_WORK_PATH/meta/modality.json" ]; then
  echo "modality.json missing at $DATASET_WORK_PATH/meta/ — prep did not run?" >&2
  exit 1
fi

TS="$(date +%Y%m%d_%H%M%S)"
RUN_OUTPUT_DIR="${OUTPUT_DIR}_${TS}"
LOG_FILE="$LOG_DIR/groot_isaac_so101_overhead_${TS}.log"

echo "Launching Isaac-GR00T finetune"
echo "  dataset:       $DATASET_WORK_PATH"
echo "  base model:    $BASE_MODEL_PATH"
echo "  embodiment:    $EMBODIMENT_TAG"
echo "  output dir:    $RUN_OUTPUT_DIR"
echo "  log file:      $LOG_FILE"
echo "  num_gpus:      $NUM_GPUS"
echo "  global_bs:     $GLOBAL_BATCH_SIZE"
echo "  max_steps:     $MAX_STEPS"
echo "  save_steps:    $SAVE_STEPS"
echo "  tune_top_llm:  $TUNE_TOP_LLM_LAYERS"
echo "  learning_rate: $LEARNING_RATE"

EXTRA_LAUNCH_ARGS=()
if [ -n "$TUNE_TOP_LLM_LAYERS" ] && [ "$TUNE_TOP_LLM_LAYERS" != "0" ]; then
  EXTRA_LAUNCH_ARGS+=(--tune_top_llm_layers "$TUNE_TOP_LLM_LAYERS")
fi

cd "$ISAAC_GR00T_DIR"
set -o pipefail
uv run bash examples/finetune.sh \
  --base-model-path "$BASE_MODEL_PATH" \
  --dataset-path "$DATASET_WORK_PATH" \
  --modality-config-path "$MODALITY_CONFIG_PY" \
  --embodiment-tag "$EMBODIMENT_TAG" \
  --output-dir "$RUN_OUTPUT_DIR" \
  -- \
  "${EXTRA_LAUNCH_ARGS[@]}" \
  "$@" 2>&1 | tee "$LOG_FILE"
