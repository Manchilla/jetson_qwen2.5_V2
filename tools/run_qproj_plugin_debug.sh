#!/usr/bin/env bash
set -euo pipefail

QWEN_PLUGIN_DEBUG=1 python3 tools/build_prefill_debug_stage.py \
  --output plans/debug_awq_plugin_q_proj_dbg.plan \
  --debug-stage q_proj \
  --num-layers 1 \
  --seq-len 256 \
  --weight-source awq_plugin >/tmp/qproj_dbg_build.log 2>&1

QWEN_PLUGIN_DEBUG=1 python3 tools/debug_trt_logits.py \
  --prefill-engine plans/debug_awq_plugin_q_proj_dbg.plan \
  --skip-decode \
  --topk 3 >/tmp/qproj_dbg_run.log 2>/tmp/qproj_dbg_run.err

echo "BUILD"
grep -E "AWQLinearPluginCreator|AWQLinearPluginDeserialize" /tmp/qproj_dbg_build.log | head -20 || true
echo "RUNERR"
grep -E "AWQLinearPluginDeserialize|AWQLinearPluginEnqueue" /tmp/qproj_dbg_run.err | head -80 || true
echo "RUN"
grep -E "^\\[prefill_output\\]|^\\[prompt\\]" /tmp/qproj_dbg_run.log || true
