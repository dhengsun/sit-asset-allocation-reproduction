"""Runner for course foundational models (ARIMA / SARIMA / MLP / CNN / LSTM / GRU).

Follows the unified S&P 100 protocol: pools 30/40/50, lookback W=60, horizon H=20,
63 author rebalance dates (1,237 effective evaluation days: 2020-01-31..2024-12-30),
Appendix F Eq. (55) constrained Mean-CVaR for two-stage MSE, and 20-step empirical CVaR_95 for DFL.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import queue
import random
import subprocess
import sys
import threading
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_provider.benchmark_data import MarketData, ReturnDataset
from model.course_baselines import (
    ARIMAForecaster,
    CourseDeepModel,
    DEEP_COURSE_MODELS,
    SARIMAForecaster,
    STAT_MODELS,
)
from utils.portfolio import optimize_weights, valid_weights
from utils.sit_metrics import perf_metrics
from utils.traditional_eval import REBAL_DATES_AUTHOR

EVAL_START, EVAL_END = "2020-01-31", "2024-12-30"
PRICE_CSV = ROOT / "asset_data" / "full_dataset.csv"


def evaluate_policy_1237(market: MarketData, policy_fn) -> tuple[pd.DataFrame, dict]:
    """Run fixed-target-weight backtest over the 63 rebalance dates and score the 1,237-day window."""
    rebal_set = set(REBAL_DATES_AUTHOR)
    capital, weights, rows = 10_000.0, None, []

    for origin in market.test_origins():
        date_str = market.dates[origin].strftime("%Y-%m-%d")
        real_str = market.dates[origin + 1].strftime("%Y-%m-%d")
        is_rebal = weights is None or date_str in rebal_set	# Rebalance on first test day + 63 schedule dates
        turnover = 0.0
        if is_rebal:
            target = valid_weights(policy_fn(int(origin)), market.assets)	# Enforce long-only fully-invested simplex
            old_w = np.zeros(market.assets) if weights is None else weights
            turnover = float(np.abs(target - old_w).sum())
            weights = target
        daily_ret = float(weights @ market.returns[origin].astype(np.float64))
        capital *= 1.0 + daily_ret
        rows.append(dict(Date=date_str, RealizationDate=real_str, DailyReturn=daily_ret,
                         Turnover=turnover, Rebalanced=is_rebal, CumulativeCapital=capital))

    df = pd.DataFrame(rows)
    sub = df[(df["RealizationDate"] >= EVAL_START) & (df["RealizationDate"] <= EVAL_END)]
    if len(sub) != 1237:
        raise RuntimeError(f"Expected 1,237 evaluation days, got {len(sub)}")
    rets = sub["DailyReturn"].to_numpy(dtype=np.float64)
    equity = np.concatenate([[1.0], np.cumprod(1.0 + rets)])
    metrics = perf_metrics(equity, rets)	# Shared Sharpe / Sortino / MDD / Wealth (rf=0, ann=252)
    metrics.update(TestDays=len(rets), FirstDate=sub["RealizationDate"].iloc[0], LastDate=sub["RealizationDate"].iloc[-1])
    return df, metrics


# Statistical baselines (rolling ARIMA / SARIMA + constrained Mean-CVaR)

def _stat_rebalance_weight(task: tuple[str, int, np.ndarray, int]) -> tuple[int, np.ndarray]:
    """Forecast 20-day returns for one rebalance date and solve Eq. (55) Mean-CVaR weights."""
    model_name, origin, hist, horizon = task
    forecaster = ARIMAForecaster(2, 0, 1) if model_name == "ARIMA" else SARIMAForecaster(1, 0, 1, 1, 0, 0, 5)
    pred = forecaster.predict_panel(hist, horizon)	# Rolling univariate forecast [20, D]
    return origin, optimize_weights("MeanCVaR", hist, alpha=0.95, expected=pred)	# Paper Eq. (55) solver


def run_stat_model(model_name: str, pool: int, out_root: Path, workers: int) -> dict:
    """Evaluate rolling ARIMA or SARIMA on one asset pool using multi-process CPU parallelism."""
    t0 = time.time()
    market = MarketData(str(PRICE_CSV), assets=pool, window=60, horizon=20)
    rebal_set = set(REBAL_DATES_AUTHOR)
    rebal_origins = [
        int(o) for i, o in enumerate(market.test_origins())
        if i == 0 or market.dates[o].strftime("%Y-%m-%d") in rebal_set
    ]

    tasks = [(model_name, o, market.history(o).copy(), market.horizon) for o in rebal_origins]
    if workers > 1:	# Distribute 63 rebalance dates across CPU workers
        with ProcessPoolExecutor(max_workers=workers) as ex:
            weight_map = dict(ex.map(_stat_rebalance_weight, tasks))
    else:
        weight_map = dict(_stat_rebalance_weight(t) for t in tasks)

    df, metrics = evaluate_policy_1237(market, lambda o: weight_map[o])
    save_dir = out_root / "stat" / f"pool_{pool}" / model_name
    save_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_dir / "test_positions.csv", index=False)
    pd.DataFrame([metrics]).to_csv(save_dir / "test_metrics.csv", index=False)
    (save_dir / "config.json").write_text(
        json.dumps({"model": model_name, "pool": pool, "elapsed_sec": round(time.time() - t0, 2), "metrics": metrics}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[STAT] P{pool} {model_name:6s} | Sharpe={metrics['Sharpe']:.4f} MDD={metrics['MaxDrawdown']:.4f} Wealth={metrics['FinalWealthFactor']:.4f} ({time.time() - t0:.1f}s)", flush=True)
    return metrics


# Deep course baselines (MLP / CNN / LSTM / GRU in two-stage MSE & DFL modes)

def train_and_eval_deep_one(
    model_name: str, pool: int, mode: str, seed: int, out_root: Path,
    epochs: int = 30, patience: int = 3, batch_size: int = 64, lr: float = 1e-3,
    temperature: float = 1.3, cvar_alpha: float = 0.95,
) -> dict:
    """Train one deep course baseline for one seed and evaluate on the 1,237-day test window."""
    import torch
    from torch.utils.data import DataLoader

    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    market = MarketData(str(PRICE_CSV), assets=pool, window=60, horizon=20)
    train_loader = DataLoader(ReturnDataset(market, "train"), batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(ReturnDataset(market, "val"), batch_size=batch_size, shuffle=False, drop_last=True)	# Match author val drop_last=True

    model = CourseDeepModel(
        name=model_name, assets=pool, window=market.window, horizon=market.horizon,
        mean=market.mean, std=market.std, hidden_dim=64, num_layers=2, dropout=0.1,
        raw_logits=(mode == "dfl"),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    def batch_loss(out, future):
        if mode == "mse":	# Two-stage (predict-then-optimize): raw-return MSE
            return torch.nn.functional.mse_loss(out, future)
        weights = torch.softmax(out / temperature, dim=-1)	# DFL end-to-end: empirical 20-step CVaR_95
        losses = -(weights * future).sum(dim=-1)
        var = torch.quantile(losses, cvar_alpha, dim=1, keepdim=True)
        return (var.squeeze(1) + torch.relu(losses - var).mean(dim=1) / (1.0 - cvar_alpha)).mean()

    best_val, best_state, bad_epochs = float("inf"), None, 0
    for epoch in range(epochs):
        for pg in optimizer.param_groups:
            pg["lr"] = lr * (0.5 ** epoch)	# Author type1 learning-rate schedule

        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            loss = batch_loss(model(batch["x"].to(device)), batch["returns"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)	# Prevent gradient spikes on volatile windows
            optimizer.step()

        model.eval()
        with torch.no_grad():	# Evaluate validation loss for early stopping
            val_mean = float(np.mean([batch_loss(model(b["x"].to(device)), b["returns"].to(device)).item() for b in val_loader]))
        if val_mean < best_val:
            best_val, bad_epochs = val_mean, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}	# Keep best validation weights in memory
        else:
            bad_epochs += 1
            if bad_epochs >= patience:	# Early stopping (patience=3)
                break

    if best_state is None:
        raise RuntimeError(f"No valid checkpoint for {model_name} pool={pool} seed={seed}")
    model.load_state_dict(best_state)
    model.eval()

    def policy_fn(origin: int) -> np.ndarray:
        x_t = torch.from_numpy(market.features(origin)["x"]).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(x_t)[0].detach().cpu().numpy()	# [20, D]
        if mode == "mse":	# Two-stage: solve Eq. (55) Mean-CVaR using forecasted returns
            return optimize_weights("MeanCVaR", market.history(origin), alpha=cvar_alpha, expected=out)
        logits = out[0]	# DFL: softmax over first-step allocation logits
        w = np.exp((logits - logits.max()) / temperature)
        return w / w.sum()

    df, metrics = evaluate_policy_1237(market, policy_fn)
    save_dir = out_root / f"deep_{mode}" / f"pool_{pool}" / model_name / f"seed_{seed}"
    save_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_dir / "test_positions.csv", index=False)
    pd.DataFrame([metrics]).to_csv(save_dir / "test_metrics.csv", index=False)
    (save_dir / "config.json").write_text(
        json.dumps({"model": model_name, "mode": mode, "pool": pool, "seed": seed,
                    "best_val_loss": best_val, "elapsed_sec": round(time.time() - t0, 2), "metrics": metrics}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[{mode.upper()}] P{pool} {model_name:4s} s{seed} | Sharpe={metrics['Sharpe']:.4f} MDD={metrics['MaxDrawdown']:.4f} Wealth={metrics['FinalWealthFactor']:.4f} ({time.time() - t0:.1f}s)", flush=True)
    return metrics


def dispatch_deep_jobs(models: list[str], pools: list[int], mode: str, seeds: list[int],
                       gpus: list[int], out_root: Path) -> None:
    """Schedule (pool, model, seed) training jobs across the specified GPU IDs."""
    q: queue.Queue[tuple[int, str, int]] = queue.Queue()
    for pool in pools:
        for model in models:
            for seed in seeds:
                q.put((pool, model, seed))

    errors: list[BaseException] = []

    def worker(gpu_id: int) -> None:
        while True:
            try:
                pool, model, seed = q.get_nowait()
            except queue.Empty:
                return
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--stage", "_single_deep",
                   "--models", model, "--pools", str(pool), "--mode", mode, "--seeds", str(seed), "--out-root", str(out_root)]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_id))
            if subprocess.run(cmd, cwd=str(ROOT), env=env).returncode != 0:
                errors.append(RuntimeError(f"Failed: pool={pool} model={model} mode={mode} seed={seed}"))
            q.task_done()

    threads = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]


# Summary and cross-benchmark aggregation

def summarize_course_results(pools: list[int], out_root: Path) -> None:
    """Aggregate course baselines into CSV tables and merge with results/final_exp/tables/."""
    tables_dir = out_root / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    final_tables = ROOT / "results" / "final_exp" / "tables"

    for pool in pools:
        rows = []
        for m in STAT_MODELS:
            mfile = out_root / "stat" / f"pool_{pool}" / m / "test_metrics.csv"
            if mfile.exists():
                r = pd.read_csv(mfile).iloc[0]
                rows.append(dict(Category="Course_Stat_PFL", Model=m,
                                 Sharpe_mean=float(r["Sharpe"]), Sharpe_std=0.0,
                                 Sortino_mean=float(r["Sortino"]), Sortino_std=0.0,
                                 MDD_mean=float(r["MaxDrawdown"]), MDD_std=0.0,
                                 Wealth_mean=float(r["FinalWealthFactor"]), Wealth_std=0.0))
        for mode, cat in (("mse", "Course_Deep_PFL"), ("dfl", "Course_Deep_DFL")):
            for m in DEEP_COURSE_MODELS:
                seed_files = sorted((out_root / f"deep_{mode}" / f"pool_{pool}" / m).glob("seed_*/test_metrics.csv"))
                if not seed_files:
                    continue
                dfs = pd.concat([pd.read_csv(f) for f in seed_files], ignore_index=True)
                ddof = 1 if len(dfs) > 1 else 0
                rows.append(dict(Category=cat, Model=f"{m} ({mode.upper()})",
                                 Sharpe_mean=float(dfs["Sharpe"].mean()), Sharpe_std=float(dfs["Sharpe"].std(ddof=ddof)),
                                 Sortino_mean=float(dfs["Sortino"].mean()), Sortino_std=float(dfs["Sortino"].std(ddof=ddof)),
                                 MDD_mean=float(dfs["MaxDrawdown"].mean()), MDD_std=float(dfs["MaxDrawdown"].std(ddof=ddof)),
                                 Wealth_mean=float(dfs["FinalWealthFactor"].mean()), Wealth_std=float(dfs["FinalWealthFactor"].std(ddof=ddof))))

        course_df = pd.DataFrame(rows)
        course_df.to_csv(tables_dir / f"course_summary_pool{pool}.csv", index=False)

        main_csv = final_tables / ("table5_pool30_main.csv" if pool == 30 else f"table1_pool{pool}_main.csv")
        if main_csv.exists() and not course_df.empty:	# Merge with traditional + 8 frontier baselines + SIT
            main_df = pd.read_csv(main_csv)
            cats = ["Traditional" if x in ("EW", "GMV", "HRP", "CVaR") else ("Proposed_SIT" if "SIT" in x else "Frontier_PFL")
                    for x in main_df["Model"]]
            main_norm = main_df[["Model", "Sharpe_mean", "Sharpe_std", "Sortino_mean", "Sortino_std",
                                 "MDD_mean", "MDD_std", "Wealth_mean", "Wealth_std"]].copy()
            main_norm.insert(0, "Category", cats)
            pd.concat([main_norm, course_df], ignore_index=True).to_csv(
                tables_dir / f"course_vs_frontier_pool{pool}.csv", index=False
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("stat", "deep_mse", "deep_dfl", "summarize", "all", "_single_deep"), default="all")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--pools", nargs="+", type=int, choices=(30, 40, 50), default=[30, 40, 50])
    parser.add_argument("--gpus", nargs="+", type=int, default=[0])
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seeds", nargs="+", type=int, default=[2023, 2024, 2025])
    parser.add_argument("--mode", choices=("mse", "dfl"), default="mse")
    parser.add_argument("--out-root", type=Path, default=Path("results/course_exp"))
    args = parser.parse_args()

    out_root = args.out_root if args.out_root.is_absolute() else (ROOT / args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.stage == "_single_deep":
        train_and_eval_deep_one(args.models[0], args.pools[0], args.mode, args.seeds[0], out_root)
        return
    if args.stage in ("stat", "all"):
        for pool in args.pools:
            for m in (args.models if args.stage == "stat" and args.models else STAT_MODELS):
                run_stat_model(m, pool, out_root, workers=args.workers)
    if args.stage in ("deep_mse", "all"):
        models = args.models if args.stage == "deep_mse" and args.models else list(DEEP_COURSE_MODELS)
        dispatch_deep_jobs(models, args.pools, "mse", args.seeds, args.gpus, out_root)
    if args.stage in ("deep_dfl", "all"):
        models = args.models if args.stage == "deep_dfl" and args.models else list(DEEP_COURSE_MODELS)
        dispatch_deep_jobs(models, args.pools, "dfl", args.seeds, args.gpus, out_root)
    if args.stage in ("summarize", "all"):
        summarize_course_results(args.pools, out_root)


if __name__ == "__main__":
    main()
