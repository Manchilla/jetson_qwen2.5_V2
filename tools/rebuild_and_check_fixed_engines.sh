#!/usr/bin/env bash
set -euo pipefail

python3 engine/build_prefill_engine.py \
  --model-config configs/model_config.json \
  --build-config configs/build_config.json \
  --output plans/qwen2_5_1_5b_awq_prefill.plan \
  --seq-len 256 \
  --weight-source awq_plugin >/tmp/rebuild_prefill_after_bias.log 2>&1
tail -10 /tmp/rebuild_prefill_after_bias.log

python3 engine/build_decode_engine.py \
  --model-config configs/model_config.json \
  --build-config configs/build_config.json \
  --output plans/qwen2_5_1_5b_awq_decode.plan \
  --past-len 255 \
  --weight-source awq_plugin >/tmp/rebuild_decode_after_bias.log 2>&1
tail -10 /tmp/rebuild_decode_after_bias.log

python3 tools/debug_trt_logits.py \
  --max-new-tokens 2 \
  --topk 5 >/tmp/debug_logits_after_bias_256.log 2>/tmp/debug_logits_after_bias_256.err
grep -E "^\\[prefill\\] (shape|nan|min)|^\\[decode_step1\\] (shape|nan|min)|^\\[generated\\]" \
  /tmp/debug_logits_after_bias_256.log || true
tail -5 /tmp/debug_logits_after_bias_256.err
