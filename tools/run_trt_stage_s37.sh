#!/usr/bin/env bash
set -euo pipefail

SEQ_LEN=37 WEIGHT_SOURCE="${WEIGHT_SOURCE:-awq_plugin}" bash tools/run_prefill_stage_debug.sh \
  input_norm q_proj k_rope v_heads attention attention_out attention_residual \
  post_attention_norm mlp_gate mlp_hidden_fp32 mlp_down >/tmp/trt_stage_s37.log 2>&1

grep -E "^=====|^\\[prefill_output\\]" /tmp/trt_stage_s37.log || true
