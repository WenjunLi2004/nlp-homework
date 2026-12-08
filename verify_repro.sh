#!/usr/bin/env bash
# 新进程及全新实验目录运行全部默认实验；失败时立即退出。
set -euo pipefail
cd "$(dirname "$0")"
REPRO_DIR="${1:-runs/repro-$(date +%Y%m%d-%H%M%S)}"
export PYTHONHASHSEED=42
./.venv/bin/python src/run_clean.py --output "$REPRO_DIR"
NLP_OUTPUT_DIR="$REPRO_DIR" ./.venv/bin/python tools/validate_run.py "$REPRO_DIR"
