#!/usr/bin/env bash
# 入口 1：生成向量化加速版作者口径签名缓存（默认 30 / 40 / 50 池 -> data/signature_cache_6020）
# 用法示例：
#   bash runfile/1_prepare_data.sh
#   bash runfile/1_prepare_data.sh --pools 40 50 --out-root data/signature_cache_6020
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
exec "$PYTHON_BIN" -u 0_get_sig_data_all.py "$@"
