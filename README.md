# Signature-Informed Transformer (SIT) & 时序课程大作业

本作业代码仓库：https://github.com/dhengsun/sit-asset-allocation-reproduction

本项目基于 S&P 100 日频股票数据（30 / 40 / 50 资产池），在统一回测与组合优化口径下复现了论文 *Signature-Informed Transformer for Asset Allocation* 的全部实验，并实现了课程基础时序模型（ARIMA、SARIMA、MLP、CNN、LSTM、GRU）的横向对比。

## 目录结构

```text
.
├── 0_get_sig_data_all.py             # 预计算 SIT 单资产与跨资产二阶路径签名缓存
├── run.py                            # SIT 训练、消融、敏感性与动态门控统一入口
├── run_main.py                       # 8 个前沿深度预测基线（两阶段 MSE / 端到端 DFL）统一入口
├── asset_data/
│   └── full_dataset.csv              # S&P 100 日频价格数据（2000-2024）
├── data_provider/
│   ├── benchmark_data.py             # MarketData / ReturnDataset（统一切分与训练集标准化）
│   ├── data_loader.py                # 向量化路径签名提取与预计算缓存读取
│   └── data_factory.py               # SIT DataLoader 工厂
├── model/
│   ├── SIT.py                        # SIT 模型（内置消融与动态门控开关）
│   ├── course_baselines.py           # 课程基础模型（ARIMA / SARIMA / MLP / CNN / LSTM / GRU）
│   ├── forecast_baselines.py         # 8 个前沿深度基线统一封装
│   ├── rformer_reference.py          # RFormer 参考实现
│   └── tslib/                        # Time-Series-Library 骨干实现
├── exp/
│   ├── exp_basic.py                  # 实验基类
│   ├── exp_main.py                   # SIT 训练与 63 调仓日回测引擎
│   └── main_experiment.py            # 8 个前沿基线搜索、训练与回测流程
├── utils/
│   ├── portfolio.py                  # EW / GMV / HRP / CVaR / Eq.55 Mean-CVaR 求解与回测
│   ├── sit_metrics.py                # 共享绩效指标（Sharpe / Sortino / MDD / Wealth）
│   ├── sit_run.py                    # SIT 定稿超参配置与公共常量
│   ├── traditional_eval.py           # 63 调仓日定义与传统量化基线评估
│   ├── timefeatures.py               # 时间特征编码
│   └── tools.py                      # 早停与学习率调度
├── scripts/
│   ├── run_sit_main.py               # SIT 主实验（30/40/50 池多卡调度）
│   ├── run_course_baselines.py       # 课程基础模型训练、评估与合并汇总
│   ├── run_traditional.py            # 传统量化基线（EW / GMV / HRP / CVaR）
│   ├── run_forecast_baselines.py     # 8 个前沿基线两阶段（Predict-then-Optimize, MSE）
│   ├── run_dfl_baselines.py          # 8 个前沿基线端到端（Decision-Focused Learning, DFL）
│   ├── run_ablation.py               # 四项模块消融实验
│   ├── run_sensitivity.py            # 温度 τ 与交易成本敏感性
│   ├── run_interpretability.py       # 签名-注意力相关性与门控-回撤分析
│   └── summarize_final_exp.py        # 汇总表格与高清图表生成
├── runfile/
│   ├── 1_prepare_data.sh             # 入口 1：生成路径签名缓存
│   ├── 2_run_sit.sh                  # 入口 2：运行 SIT 主实验
│   └── 3_run_baselines_and_ext.sh    # 入口 3：按 --task 分派所有基线、课程模型与扩展实验
└── results/
    ├── EXPERIMENTS_RESULTS.md        # 完整实验结果汇总文档
    ├── final_exp/                    # SIT、传统基线与 8 个前沿模型定稿表格与高清图
    └── course_exp/                   # 课程基础模型汇总与全量合并对比总表
```

## 数据与实验环境

### 数据获取

出于仓库体积控制，原始数据 `full_dataset.csv` 不随本仓库提交。请先从原论文开源页面下载：

- 下载地址：https://anonymous.4open.science/r/Signature-Informed-Transformer-For-Asset-Allocation-DB88/asset_data/full_dataset.csv
- 放置路径：在项目根目录新建 `asset_data/` 文件夹，将文件保存为 `asset_data/full_dataset.csv` 后即可直接运行全部脚本。

### 实验环境

本项目全部实验在以下软硬件环境下完成：

- GPU：`NVIDIA GeForce RTX 4090 (24 GB)`
- Python：`3.12.16`
- PyTorch：`2.11.0`（CUDA `12.8`）
- 核心依赖：`numpy`、`pandas`、`scipy`、`scikit-learn`、`cvxpy`（`CLARABEL` 求解器）、`joblib`、`matplotlib`、`tqdm`

## 实验协议

- **数据切分**：训练集 `2000-01-01 ~ 2016-12-31`，验证集 `2017-01-01 ~ 2019-12-31`，测试集 `2020-01-01 ~ 2024-12-31`（前导回补 60 日），`StandardScaler` 仅在训练集拟合。
- **回测口径**：回看窗口 $W=60$、持有期 $H=20$，纯多头满仓约束，沿用作者 63 个调仓日与固定目标权重，有效评估区间 `2020-01-31 ~ 2024-12-30`（1,237 个交易日）。
- **两阶段与端到端**：两阶段预测-优化（Predict-then-Optimize，简称 MSE 两阶段）模型预测收益后采用论文 Appendix F Eq. (55) 约束 Mean-CVaR（$w^\top \hat{\mu} \ge Q_{0.75}(\hat{\mu})$，CLARABEL 求解）；决策导向学习（Decision-Focused Learning，简称 DFL）模型直接最小化 20 步经验 $\text{CVaR}_{0.95}$（Softmax 温度 $\tau=1.3$）。

## 运行方式

### 1. 生成路径签名缓存

```bash
bash runfile/1_prepare_data.sh
```

### 2. 运行 SIT 主实验（30 / 40 / 50 资产池）

```bash
bash runfile/2_run_sit.sh --pools 30 40 50 --gpus 2 3 4
```

### 3. 运行课程基础模型（ARIMA / SARIMA / MLP / CNN / LSTM / GRU）

```bash
# 运行全部课程模型（统计两阶段 + 深度两阶段 MSE + 深度端到端 DFL + 合并汇总）
bash runfile/3_run_baselines_and_ext.sh \
  --task course --stage all --pools 30 40 50 --gpus 7 --workers 16

# 也可按阶段单独运行：stat / deep_mse / deep_dfl / summarize
bash runfile/3_run_baselines_and_ext.sh \
  --task course --stage stat --pools 30 40 50 --workers 16
```

### 4. 运行传统基线、前沿基线与扩展实验

```bash
bash runfile/3_run_baselines_and_ext.sh --task traditional
bash runfile/3_run_baselines_and_ext.sh --task forecast --pools 30 40 50 --gpus 2 3 4 5
bash runfile/3_run_baselines_and_ext.sh --task dfl --pools 40 50 --gpus 2 3 4 5
bash runfile/3_run_baselines_and_ext.sh --task ablation --pools 40 50 --gpus 2 3 4 5
bash runfile/3_run_baselines_and_ext.sh --task sensitivity --pools 40 50 --gpus 2 3 4 5
bash runfile/3_run_baselines_and_ext.sh --task fig3 --pools 40 50 --gpus 2 3
bash runfile/3_run_baselines_and_ext.sh --task fig7 --pools 40 50 --gpus 2 3
bash runfile/3_run_baselines_and_ext.sh --task summarize
```

## 主要实验结果概览

完整指标表格、消融实验、签名-注意力相关性、门控-回撤分析与交易成本敏感性见 [results/EXPERIMENTS_RESULTS.md](results/EXPERIMENTS_RESULTS.md)。

| 模型类别 / 代表方法                         |       Pool 30 Sharpe       |       Pool 40 Sharpe       |       Pool 50 Sharpe       |
| :------------------------------------------ | :------------------------: | :------------------------: | :------------------------: |
| 传统基线：EW（等权组合）                    |           0.5268           |           0.5759           |           0.6008           |
| 课程统计：ARIMA / SARIMA（两阶段）          |      0.0912 / 0.0780      |      0.1291 / 0.2494      |      0.1290 / 0.2219      |
| 课程深度两阶段 MSE 均值（MLP/CNN/LSTM/GRU） |           0.2175           |           0.1824           |           0.4139           |
| 课程深度端到端 DFL 均值（MLP/CNN/LSTM/GRU） |           0.5017           |           0.5042           |           0.5143           |
| 前沿深度两阶段 MSE 均值（8 模型）           |           0.2947           |           0.2573           |           0.4266           |
| 前沿深度端到端 DFL 均值（8 模型）           |             —             |           0.4969           |           0.5223           |
| **SIT（复现）**                       | **0.5496 ± 0.0552** | **0.6457 ± 0.0739** | **0.7634 ± 0.0648** |
| SIT（论文报告）                             |      0.5496 ± 0.0552      |      0.6717 ± 0.0628      |      0.7715 ± 0.0627      |

主要结论：

1. **SIT 在三个资产池的 Sharpe、Sortino 与 Final Wealth Factor 上均居第一**，30 池与原论文四位小数完全一致，40/50 池贴近原论文水平且 4 项模块消融全部显著下降。
2. **DFL 端到端优化显著缓解两阶段目标错配（Objective Mismatch）**：无论 8 个前沿预测骨干（16/16 全部提升）还是 4 个课程基础深度模型（11/12 提升、1 持平），从 MSE 两阶段切换至端到端 DFL 后夏普比率均大幅跃升、跨种子方差明显收敛。
3. **路径签名先验带来额外结构增益**：即使所有基础与前沿骨干均切换至 DFL，表现仍低于 SIT；签名-注意力机制验证显示资产签名强度与入站注意力份额稳定正相关（两池均值均为 $r = 0.664$，正相关占比 100%）。
4. **交易成本下保持稳健**：默认 Softmax 温度 $\tau = 1.3$ 下施加 10 bps 单边比例交易成本后，SIT 在 40/50 池的 Sharpe 仍达 `0.6043` / `0.7280`，高于各自无成本等权组合。

## 引用

本项目基于以下论文进行复现与对比实验：

- **Signature-Informed Transformer for Asset Allocation**, Under review as a conference paper at ICLR 2026.
  官方匿名代码库：https://anonymous.4open.science/r/Signature-Informed-Transformer-For-Asset-Allocation-DB88

```bibtex
@inproceedings{sit2026asset,
  title     = {Signature-Informed Transformer for Asset Allocation},
  author    = {Anonymous},
  booktitle = {Under review at International Conference on Learning Representations (ICLR)},
  year      = {2026},
  url       = {https://anonymous.4open.science/r/Signature-Informed-Transformer-For-Asset-Allocation-DB88}
}
```
