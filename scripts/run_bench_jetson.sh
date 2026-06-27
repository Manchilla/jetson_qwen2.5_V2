#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH=/usr/local/cuda/bin:${PATH}

bash "${ROOT_DIR}/benchmark/bench_memory.sh" "${ROOT_DIR}/docs/benchmark_report.md"
