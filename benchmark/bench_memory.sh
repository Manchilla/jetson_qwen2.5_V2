#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-docs/benchmark_report.md}"
mkdir -p "$(dirname "${OUT}")"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFILL_PLAN="${ROOT_DIR}/plans/qwen2_5_1_5b_awq_prefill.plan"
DECODE_PLAN="${ROOT_DIR}/plans/qwen2_5_1_5b_awq_decode.plan"
PREFILL_JSON="${ROOT_DIR}/reference/outputs/jetson_prefill_benchmark.json"
DECODE_JSON="${ROOT_DIR}/reference/outputs/jetson_decode_benchmark.json"
TEGR_LOG="/tmp/qwen_tegrastats_benchmark.txt"

run_with_tegrastats() {
  local label="$1"
  local stdout="$2"
  shift
  shift
  : > "${TEGR_LOG}"
  tegrastats --interval 200 > "${TEGR_LOG}" 2>&1 &
  local pid=$!
  "$@" >"${stdout}" 2>&1
  local status=$?
  kill "${pid}" 2>/dev/null || true
  wait "${pid}" 2>/dev/null || true
  return "${status}"
}

peak_ram_mb() {
  python3 - "${TEGR_LOG}" <<'PY' 2>/dev/null || true
import re
import sys
peak = None
total = None
for line in open(sys.argv[1], "r", encoding="utf-8", errors="ignore"):
    m = re.search(r"RAM (\d+)/(\d+)MB", line)
    if m:
        used = int(m.group(1))
        peak = used if peak is None else max(peak, used)
        total = int(m.group(2))
print("unknown" if peak is None else f"{peak}/{total}")
PY
}

{
  echo "# Benchmark Report"
  echo
  echo "生成时间：$(date -Is)"
  echo
  echo "## 验收配置"
  echo
  echo "- batch_size: 1"
  echo "- context: 使用 plan metadata 中的 context_tokens"
  echo "- weight: AWQ INT4 W4A16 plugin"
  echo "- activation: FP16"
  echo
  echo "## KV Cache Smoke"
  echo
  if [[ -x build/benchmark/bench_memory_smoke ]]; then
    echo '```text'
    build/benchmark/bench_memory_smoke
    echo '```'
  else
    echo "bench_memory_smoke 尚未构建。"
  fi
  echo

  echo "## Prefill Benchmark"
  echo
  if [[ -f "${PREFILL_PLAN}" ]]; then
    if run_with_tegrastats prefill /tmp/qwen_prefill_benchmark_stdout.txt python3 "${ROOT_DIR}/benchmark/run_trt_benchmark.py" \
      --engine "${PREFILL_PLAN}" --kind prefill --iterations 10 --warmup 3 --output "${PREFILL_JSON}"; then
      echo '```json'
      cat "${PREFILL_JSON}"
      echo '```'
      echo
      echo "- tegrastats peak RAM: $(peak_ram_mb) MB"
    else
      echo "prefill benchmark failed."
    fi
  else
    echo "missing plan: ${PREFILL_PLAN}"
  fi
  echo

  echo "## Decode Benchmark"
  echo
  if [[ -f "${DECODE_PLAN}" ]]; then
    if run_with_tegrastats decode /tmp/qwen_decode_benchmark_stdout.txt python3 "${ROOT_DIR}/benchmark/run_trt_benchmark.py" \
      --engine "${DECODE_PLAN}" --kind decode --iterations 50 --warmup 10 --output "${DECODE_JSON}"; then
      echo '```json'
      cat "${DECODE_JSON}"
      echo '```'
      echo
      echo "- tegrastats peak RAM: $(peak_ram_mb) MB"
    else
      echo "decode benchmark failed."
    fi
  else
    echo "missing plan: ${DECODE_PLAN}"
  fi
  rm -f "${TEGR_LOG}" /tmp/qwen_prefill_benchmark_stdout.txt /tmp/qwen_decode_benchmark_stdout.txt
} > "${OUT}"

echo "[bench] wrote ${OUT}"
