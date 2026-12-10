#!/usr/bin/env bash
# Launch 8-GPU VASD on top of an SFT LoRA checkpoint.
#
# Usage:
#   SFT_ADAPTER=/path/to/lora_ckpt \
#     ./launch_vasd.sh {llama|qwen|llama32|olmo2|phi} [--extra args]
set -euo pipefail

MODEL_TYPE="${1:?'usage: launch_vasd.sh {llama|qwen|llama32|olmo2|phi} [--extra args]'}"
shift || true

case "${MODEL_TYPE}" in
  llama|qwen|llama32|olmo2|phi) ;;
  *)
    echo "model_type must be 'llama', 'qwen', 'llama32', 'olmo2', or 'phi', got: ${MODEL_TYPE}" >&2
    exit 1
    ;;
esac

: "${SFT_ADAPTER:?'set SFT_ADAPTER=/path/to/lora_ckpt, e.g., logs_train/lora_sft_llama/checkpoint-XXXX'}"

OUT_DIR="${OUT_DIR:-logs_train/lora_distill_${MODEL_TYPE}}"
DATA_FILE="${DATA_FILE:-data/_sft/sft_train_ordered_${MODEL_TYPE}.jsonl}"
NPROC="${NPROC:-8}"
MASTER_PORT="${MASTER_PORT:-29502}"
LOSS="${LOSS:-jsd}"

mkdir -p "${OUT_DIR}"

torchrun \
  --nproc_per_node="${NPROC}" \
  --master_port="${MASTER_PORT}" \
  train_vasd.py \
  --model_type "${MODEL_TYPE}" \
  --sft_adapter "${SFT_ADAPTER}" \
  --data_file "${DATA_FILE}" \
  --output_dir "${OUT_DIR}" \
  --loss "${LOSS}" \
  "$@"
