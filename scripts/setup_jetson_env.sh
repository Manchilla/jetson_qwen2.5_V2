#!/usr/bin/env bash
set -euo pipefail

export PATH=/usr/local/cuda/bin:${PATH}
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}

echo "[jetson-env] hostname=$(hostname)"
echo "[jetson-env] kernel=$(uname -a)"
if [[ -f /etc/nv_tegra_release ]]; then
  echo "[jetson-env] l4t=$(cat /etc/nv_tegra_release | head -n 1)"
fi

echo "[jetson-env] python=$(command -v python3)"
python3 -V

echo "[jetson-env] nvcc=$(command -v nvcc || true)"
nvcc --version | sed -n '1,4p'

echo "[jetson-env] cmake=$(command -v cmake)"
cmake --version | head -n 1
echo "[jetson-env] g++=$(command -v g++)"
g++ --version | head -n 1

python3 - <<'PY'
import importlib.util
mods = ["tensorrt", "torch", "numpy", "onnx"]
for name in mods:
    spec = importlib.util.find_spec(name)
    print(f"[jetson-env] {name}: {'OK' if spec else 'MISSING'}")
PY

echo "[jetson-env] done"
