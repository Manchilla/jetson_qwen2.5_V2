#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JETSON_USER="${JETSON_USER:-ubuntu}"
JETSON_HOST="${JETSON_HOST:-192.168.10.50}"
JETSON_DIR="${JETSON_DIR:-/home/ubuntu/deploy/jetson_qwen25_trt_awq}"
REMOTE="${JETSON_USER}@${JETSON_HOST}"
STAGE_DIR="$(mktemp -d /tmp/qwen_jetson_sync.XXXXXX)"

cleanup() {
  rm -rf "${STAGE_DIR}"
}
trap cleanup EXIT

echo "[sync] root=${ROOT_DIR}"
echo "[sync] remote=${REMOTE}:${JETSON_DIR}"
echo "[sync] stage=${STAGE_DIR}"

ssh "${REMOTE}" "mkdir -p '${JETSON_DIR}'"

# The task book separates PC/WSL-only assets from Jetson deployment assets.
# Build a white-list staging tree first so rsync --delete cannot accidentally
# push the full workspace, reference outputs, raw HF model, PDFs, or dev caches.
copy_dir_if_exists() {
  local src="$1"
  local dst="$2"
  if [[ -d "${ROOT_DIR}/${src}" ]]; then
    mkdir -p "${STAGE_DIR}/${dst}"
    rsync -a \
      --exclude '__pycache__/' \
      --exclude '*.pyc' \
      --exclude '.pytest_cache/' \
      "${ROOT_DIR}/${src}/" "${STAGE_DIR}/${dst}/"
  fi
}

copy_file_if_exists() {
  local src="$1"
  local dst="$2"
  if [[ -f "${ROOT_DIR}/${src}" ]]; then
    mkdir -p "$(dirname "${STAGE_DIR}/${dst}")"
    cp -a "${ROOT_DIR}/${src}" "${STAGE_DIR}/${dst}"
  fi
}

copy_dir_if_exists "configs" "configs"
copy_dir_if_exists "models/awq_qwen2.5_1.5b" "models/awq_qwen2.5_1.5b"
copy_dir_if_exists "models/tokenizer" "models/tokenizer"
copy_dir_if_exists "engine" "engine"
copy_dir_if_exists "plugins" "plugins"
copy_dir_if_exists "runtime" "runtime"
copy_dir_if_exists "benchmark" "benchmark"
copy_dir_if_exists "tests/fixtures" "tests/fixtures"

copy_file_if_exists "app/CMakeLists.txt" "app/CMakeLists.txt"
copy_file_if_exists "app/main.cpp" "app/main.cpp"
copy_file_if_exists "CMakeLists.txt" "CMakeLists.txt"
copy_file_if_exists "README.md" "README.md"

copy_file_if_exists "scripts/setup_jetson_env.sh" "scripts/setup_jetson_env.sh"
copy_file_if_exists "scripts/build_plugins_jetson.sh" "scripts/build_plugins_jetson.sh"
copy_file_if_exists "scripts/build_runtime_jetson.sh" "scripts/build_runtime_jetson.sh"
copy_file_if_exists "scripts/build_prefill_engine_jetson.sh" "scripts/build_prefill_engine_jetson.sh"
copy_file_if_exists "scripts/build_decode_engine_jetson.sh" "scripts/build_decode_engine_jetson.sh"
copy_file_if_exists "scripts/run_cli_jetson.sh" "scripts/run_cli_jetson.sh"
copy_file_if_exists "scripts/run_bench_jetson.sh" "scripts/run_bench_jetson.sh"

find "${STAGE_DIR}" -type f | sort

rsync -av --delete "${STAGE_DIR}/" "${REMOTE}:${JETSON_DIR}/"

echo "[sync] done"
