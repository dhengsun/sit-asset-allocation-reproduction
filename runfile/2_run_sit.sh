#!/usr/bin/env bash
# 入口 2：运行最终定稿 SIT 主实验（30 / 40 / 50 资产池，支持多卡并行）
# 用法示例：
#   bash runfile/2_run_sit.sh
#   bash runfile/2_run_sit.sh --pools 30 40 50 --gpus 2 3 4
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
exec "$PYTHON_BIN" -u scripts/run_sit_main.py "$@"
