#!/usr/bin/env bash
# Launch 8-GPU SFT.
#
# Usage:
#   ./launch_sft.sh {llama|qwen|llama32|olmo2|phi} [--extra args]
set -euo pipefail

MODEL_TYPE="${1:?'usage: launch_sft.sh {llama|qwen|llama32|olmo2|phi} [--extra args]'}"
shift || true

case "${MODEL_TYPE}" in
  llama|qwen|llama32|olmo2|phi) ;;
  *)
    echo "model_type must be 'llama', 'qwen', 'llama32', 'olmo2', or 'phi', got: ${MODEL_TYPE}" >&2
    exit 1
    ;;
esac

OUT_DIR="${OUT_DIR:-logs_train/lora_sft_${MODEL_TYPE}}"
DATA_DIR="${DATA_DIR:-data/_sft}"
NPROC="${NPROC:-8}"
MASTER_PORT="${MASTER_PORT:-29501}"

mkdir -p "${OUT_DIR}"

torchrun \
  --nproc_per_node="${NPROC}" \
  --master_port="${MASTER_PORT}" \
  train_sft.py \
  --model_type "${MODEL_TYPE}" \
  --data_dir "${DATA_DIR}" \
  --output_dir "${OUT_DIR}" \
  "$@"
