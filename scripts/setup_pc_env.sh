#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source /home/manchill/trt_env/bin/activate

echo "[pc-env] root=${ROOT_DIR}"
echo "[pc-env] python=$(command -v python)"
python -V

python - <<'PY'
import importlib.util
mods = [
    "torch",
    "transformers",
    "tokenizers",
    "safetensors",
    "awq",
    "tensorrt",
    "numpy",
]
for name in mods:
    spec = importlib.util.find_spec(name)
    print(f"[pc-env] {name}: {'OK' if spec else 'MISSING'}")
PY

echo "[pc-env] done"
