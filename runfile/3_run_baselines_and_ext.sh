#!/usr/bin/env bash
# 入口 3：基线与全部附加实验统一分派入口
# 支持 --task:
#   traditional  -> scripts/run_traditional.py        (EW / GMV / HRP / CVaR)
#   forecast     -> scripts/run_forecast_baselines.py (8 深度两阶段 + Eq. 55)
#   dfl          -> scripts/run_dfl_baselines.py      (8 深度端到端 CVaR, Fig. 4)
#   ablation     -> scripts/run_ablation.py           (Table 2 四项消融)
#   sensitivity  -> scripts/run_sensitivity.py        (Fig. 5 & 6 温度与交易成本)
#   fig3         -> scripts/run_interpretability.py --mode fig3  (签名-注意力相关性)
#   fig7         -> scripts/run_interpretability.py --mode fig7  (门控-回撤分析)
#   course       -> scripts/run_course_baselines.py   (课程基础模型: ARIMA/SARIMA/MLP/CNN/LSTM/GRU)
#   summarize    -> scripts/summarize_final_exp.py    (汇总全部表与 6 张高清图)
#   all          -> 依次运行全部基线、附加实验与最终汇总
#
# 用法示例：
#   bash runfile/3_run_baselines_and_ext.sh --task ablation --pools 40 50 --variants wo_cvar wo_gate --gpus 2 3
#   bash runfile/3_run_baselines_and_ext.sh --task forecast --models PatchTST iTransformer --pools 40 50 --gpus 2 3
#   bash runfile/3_run_baselines_and_ext.sh --task sensitivity --pools 40 50 --taus 0.8 1.0 1.3 1.4 --gpus 2 3 4 5
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
TASK=""
PASS_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --task)
      TASK="$2"
      shift 2
      ;;
    --help|-h)
      sed -n '2,18p' "$0"
      exit 0
      ;;
    *)
      PASS_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$TASK" ]]; then
  echo "Error: --task is required (traditional|forecast|dfl|ablation|sensitivity|fig3|fig7|course|summarize|all)" >&2
  exit 2
fi

case "$TASK" in
  traditional)
    exec "$PYTHON_BIN" -u scripts/run_traditional.py "${PASS_ARGS[@]}"
    ;;
  forecast)
    exec "$PYTHON_BIN" -u scripts/run_forecast_baselines.py "${PASS_ARGS[@]}"
    ;;
  dfl)
    exec "$PYTHON_BIN" -u scripts/run_dfl_baselines.py "${PASS_ARGS[@]}"
    ;;
  ablation)
    exec "$PYTHON_BIN" -u scripts/run_ablation.py "${PASS_ARGS[@]}"
    ;;
  sensitivity)
    exec "$PYTHON_BIN" -u scripts/run_sensitivity.py "${PASS_ARGS[@]}"
    ;;
  fig3)
    exec "$PYTHON_BIN" -u scripts/run_interpretability.py --mode fig3 "${PASS_ARGS[@]}"
    ;;
  fig7)
    exec "$PYTHON_BIN" -u scripts/run_interpretability.py --mode fig7 "${PASS_ARGS[@]}"
    ;;
  course)
    exec "$PYTHON_BIN" -u scripts/run_course_baselines.py "${PASS_ARGS[@]}"
    ;;
  summarize)
    exec "$PYTHON_BIN" -u scripts/summarize_final_exp.py "${PASS_ARGS[@]}"
    ;;
  all)
    "$PYTHON_BIN" -u scripts/run_traditional.py "${PASS_ARGS[@]}"
    "$PYTHON_BIN" -u scripts/run_forecast_baselines.py "${PASS_ARGS[@]}"
    "$PYTHON_BIN" -u scripts/run_dfl_baselines.py "${PASS_ARGS[@]}"
    "$PYTHON_BIN" -u scripts/run_ablation.py "${PASS_ARGS[@]}"
    "$PYTHON_BIN" -u scripts/run_sensitivity.py "${PASS_ARGS[@]}"
    "$PYTHON_BIN" -u scripts/run_interpretability.py --mode fig3 "${PASS_ARGS[@]}"
    "$PYTHON_BIN" -u scripts/run_interpretability.py --mode fig7 "${PASS_ARGS[@]}"
    "$PYTHON_BIN" -u scripts/summarize_final_exp.py "${PASS_ARGS[@]}"
    ;;
  *)
    echo "Error: Unknown --task '$TASK'" >&2
    exit 2
    ;;
esac
