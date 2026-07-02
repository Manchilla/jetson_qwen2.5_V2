#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH=/usr/local/cuda/bin:${PATH}
export LD_LIBRARY_PATH="${ROOT_DIR}/build/plugins:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"

INPUT_IDS="${1:-}"
if [[ -z "${INPUT_IDS}" ]]; then
  INPUT_IDS="$(python3 - <<'PY'
print(",".join(["151643"] * 256))
PY
)"
fi

"${ROOT_DIR}/build/app/qwen_trt_cli" \
  --runtime-config "${ROOT_DIR}/configs/runtime_config.json" \
  --input-ids "${INPUT_IDS}" \
  --max-new-tokens "${2:-4}"
