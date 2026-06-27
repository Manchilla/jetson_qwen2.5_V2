#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH=/usr/local/cuda/bin:${PATH}
export LD_LIBRARY_PATH="${ROOT_DIR}/build/plugins:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"

"${ROOT_DIR}/build/app/qwen_trt_cli" \
  --runtime-config "${ROOT_DIR}/configs/runtime_config.json" \
  --prompt "${1:-简单介绍一下 Jetson Orin Nano。}"
