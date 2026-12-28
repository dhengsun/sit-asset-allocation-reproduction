# Final Experiment Results (`results/final_exp/`)

本目录汇总 2026-12-25 最终定稿口径（作者原版 `34e9c5a` 切分与 63 调仓日 + 论文 Appendix F Eq. 55 `eq55_q75` 两阶段基线）的全部正式实验产物与训练日志。历史探索与旧 1,256 天审计产物已统一归档至 `results/2026-12-25-exp/`。

## 目录结构

- `tables/`：全部最终汇总表格（CSV / JSON）
  - `table5_pool30_main.csv`：30 池 13 方法主表（SIT `0.5496 ± 0.0552`，与论文 Table 5 四位小数一致）
  - `table1_pool40_main.csv`：40 池 13 方法主表（SIT `0.6457 ± 0.0739`，配置 `dm=32, nh=8, nl=2, hc=16, ff=16`）
  - `table1_pool50_main.csv`：50 池 13 方法主表（SIT `0.7634 ± 0.0648`，配置 `dm=8, nh=8, nl=2, hc=64, ff=8`）
  - `table2_ablation_summary.csv`：40/50 池 4 项消融（两池 4/4 全部显著下跌）
  - `fig4_mse_vs_dfl_summary.csv`：8 深度骨干 MSE 两阶段 (Eq. 55) vs DFL 端到端 CVaR（16/16 全部改善）
  - `fig5_sensitivity_summary.csv` / `fig6_diversification_summary.csv`：温度 $\tau \in [0.5, 2.0]$ × `0/5/10 bps` 与分散度
  - `fig3_sig_attn_summary.json` / `fig7_summary.json`：空间签名-注意力相关性（100% 为正）与动态门控 $\gamma_t$ 回撤分析
- `figures/`：全部 6 张 300 DPI 高清论文图（`fig3`、`fig4`、`fig5`、`fig6`、`fig7`、`table2`）
- `logs/`：全部最终定稿实验运行日志（含主实验、消融、敏感性与动态门控单组日志）

## 复现入口

```bash
# 1. 生成向量化加速版签名缓存
bash runfile/1_prepare_data.sh

# 2. 运行三池定稿 SIT 主实验
bash runfile/2_run_sit.sh --pools 30 40 50 --gpus 2 3 4

# 3. 运行基线与任意附加实验（支持按需传参）
bash runfile/3_run_baselines_and_ext.sh --task traditional --pools 30 40 50
bash runfile/3_run_baselines_and_ext.sh --task forecast --pools 40 50 --gpus 2 3 4 5
bash runfile/3_run_baselines_and_ext.sh --task dfl --pools 40 50 --gpus 2 3 4 5
bash runfile/3_run_baselines_and_ext.sh --task ablation --pools 40 50 --gpus 2 3 4 5
bash runfile/3_run_baselines_and_ext.sh --task sensitivity --pools 40 50 --gpus 2 3 4 5
bash runfile/3_run_baselines_and_ext.sh --task fig3 --pools 40 50 --gpus 2
bash runfile/3_run_baselines_and_ext.sh --task fig7 --pools 40 50 --gpus 2
bash runfile/3_run_baselines_and_ext.sh --task summarize
```
