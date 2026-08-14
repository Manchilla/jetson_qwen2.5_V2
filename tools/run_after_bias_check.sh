#!/usr/bin/env bash
set -euo pipefail

WEIGHT_SOURCE=awq_plugin bash tools/run_prefill_stage_debug.sh q_proj attention attention_residual \
  >/tmp/stage_after_bias.log 2>&1
grep -E "^=====|^\\[prefill_output\\]" /tmp/stage_after_bias.log || true

python3 engine/build_prefill_engine.py \
  --model-config configs/model_config.json \
  --build-config configs/build_config.json \
  --output plans/debug_prefill_s37_fixed.plan \
  --seq-len 37 \
  --weight-source awq_plugin >/tmp/build_prefill_s37_bias.log 2>&1
tail -10 /tmp/build_prefill_s37_bias.log

python3 tools/debug_trt_logits.py \
  --prefill-engine plans/debug_prefill_s37_fixed.plan \
  --max-new-tokens 4 \
  --topk 8 >/tmp/debug_logits_s37_bias.log 2>/tmp/debug_logits_s37_bias.err
cat /tmp/debug_logits_s37_bias.log
tail -5 /tmp/debug_logits_s37_bias.err
