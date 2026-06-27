#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH=/usr/local/cuda/bin:${PATH}
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}

EXTRA_ARGS=()
if [[ "${QWEN_OUTPUT_HIDDEN:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--output-hidden)
fi

python3 "${ROOT_DIR}/engine/build_prefill_engine.py" \
  --model-config "${ROOT_DIR}/configs/model_config.json" \
  --build-config "${ROOT_DIR}/configs/build_config.json" \
  --output "${ROOT_DIR}/plans/qwen2_5_1_5b_awq_prefill.plan" \
  --seq-len "${PREFILL_SEQ_LEN:-0}" \
  --num-layers "${QWEN_NUM_LAYERS:-0}" \
  --weight-source "${QWEN_WEIGHT_SOURCE:-awq_plugin}" \
  --plugin-library "${ROOT_DIR}/build/plugins/libqwen_trt_plugins.so" \
  "${EXTRA_ARGS[@]}"
