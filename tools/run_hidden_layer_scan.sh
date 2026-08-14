#!/usr/bin/env bash
set -euo pipefail

LAYERS=("${@}")
if [[ ${#LAYERS[@]} -eq 0 ]]; then
  LAYERS=(1 2 4 8 12 16 20 24 28)
fi

for n in "${LAYERS[@]}"; do
  echo "===== HIDDEN_LAYERS:${n} BUILD ====="
  python3 engine/build_prefill_engine.py \
    --model-config configs/model_config.json \
    --build-config configs/build_config.json \
    --output "plans/debug_hidden_${n}layer.plan" \
    --seq-len 256 \
    --num-layers "${n}" \
    --weight-source awq_plugin \
    --plugin-library build/plugins/libqwen_trt_plugins.so \
    --output-hidden >"/tmp/build_hidden_${n}.log" 2>&1
  tail -n 5 "/tmp/build_hidden_${n}.log"

  echo "===== HIDDEN_LAYERS:${n} RUN ====="
  python3 tools/debug_trt_logits.py \
    --prefill-engine "plans/debug_hidden_${n}layer.plan" \
    --skip-decode \
    --topk 3 >"/tmp/run_hidden_${n}.log" 2>"/tmp/run_hidden_${n}.err"
  grep -E '^\[prefill_output\]' "/tmp/run_hidden_${n}.log" || true
  tail -n 2 "/tmp/run_hidden_${n}.err" || true
done
