#!/usr/bin/env bash
set -euo pipefail

STAGES=("${@}")
if [[ ${#STAGES[@]} -eq 0 ]]; then
  STAGES=(embedding input_norm q_proj q_rope attention attention_residual mlp_down)
fi
WEIGHT_SOURCE="${WEIGHT_SOURCE:-awq_plugin}"
SEQ_LEN="${SEQ_LEN:-256}"

for stage in "${STAGES[@]}"; do
  echo "===== STAGE:${stage} WEIGHT_SOURCE:${WEIGHT_SOURCE} BUILD ====="
  python3 tools/build_prefill_debug_stage.py \
    --output "plans/debug_${WEIGHT_SOURCE}_${stage}.plan" \
    --debug-stage "${stage}" \
    --num-layers 1 \
    --seq-len "${SEQ_LEN}" \
    --weight-source "${WEIGHT_SOURCE}" >"/tmp/build_${WEIGHT_SOURCE}_${stage}.log" 2>&1
  tail -n 5 "/tmp/build_${WEIGHT_SOURCE}_${stage}.log"

  echo "===== STAGE:${stage} WEIGHT_SOURCE:${WEIGHT_SOURCE} RUN ====="
  python3 tools/debug_trt_logits.py \
    --prefill-engine "plans/debug_${WEIGHT_SOURCE}_${stage}.plan" \
    --skip-decode \
    --topk 3 >"/tmp/run_${WEIGHT_SOURCE}_${stage}.log" 2>"/tmp/run_${WEIGHT_SOURCE}_${stage}.err"
  grep -E '^(\[prompt\] raw|\[prefill\]|\[prefill_output\]|\[sample\])' "/tmp/run_${WEIGHT_SOURCE}_${stage}.log" || true
  tail -n 2 "/tmp/run_${WEIGHT_SOURCE}_${stage}.err" || true
done
