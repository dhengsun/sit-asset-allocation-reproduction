"""Verify zero-training traditional baselines (EW, GMV, HRP, CVaR) on S&P 30/40/50.

Runs two clean protocols side-by-side:
1. author_1237: exact author TS_Traditional/run_benchmark.ipynb interval (2020-01-31..2024-12-30,
   1,237 days, author rebalance dates) to cross-check Paper Table 1 & Table 5.
2. paper_1256: unified paper full test period (2020-01-02..2024-12-27, 1,256 days, 20-day
   rebalancing from the first test day, fixed target weights) for fair comparison with SIT.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from utils.portfolio import TRADITIONAL, optimize_weights
from utils.sit_metrics import PRIMARY_METRICS, perf_metrics
from utils.sit_run import json_file, new_run_id, now, validate_run_id

REBAL_DATES_AUTHOR = [
    "2020-01-03", "2020-01-31", "2020-03-02", "2020-03-30", "2020-04-28",
    "2020-05-27", "2020-06-24", "2020-07-23", "2020-08-20", "2020-09-18",
    "2020-10-16", "2020-11-13", "2020-12-14", "2021-01-13", "2021-02-11",
    "2021-03-12", "2021-04-12", "2021-05-10", "2021-06-08", "2021-07-07",
    "2021-08-04", "2021-09-01", "2021-09-30", "2021-10-28", "2021-11-26",
    "2021-12-27", "2022-01-25", "2022-02-23", "2022-03-23", "2022-04-21",
    "2022-05-19", "2022-06-17", "2022-07-19", "2022-08-16", "2022-09-14",
    "2022-10-12", "2022-11-09", "2022-12-08", "2023-01-09", "2023-02-07",
    "2023-03-08", "2023-04-05", "2023-05-04", "2023-06-02", "2023-07-03",
    "2023-08-01", "2023-08-29", "2023-09-27", "2023-10-25", "2023-11-22",
    "2023-12-21", "2024-01-23", "2024-02-21", "2024-03-20", "2024-04-18",
    "2024-05-16", "2024-06-14", "2024-07-16", "2024-08-13", "2024-09-11",
    "2024-10-09", "2024-11-06", "2024-12-05",
]

PAPER_TRADITIONAL = {
    (30, "EW"): (0.5268, 0.6569, 0.3724, 1.5648),
    (30, "GMV"): (0.1690, 0.2177, 0.2853, 1.0723),
    (30, "HRP"): (0.4609, 0.5711, 0.3287, 1.4099),
    (30, "CVaR"): (0.2883, 0.3707, 0.3499, 1.1915),
    (40, "EW"): (0.5759, 0.7153, 0.3688, 1.6439),
    (40, "GMV"): (0.4148, 0.5337, 0.2743, 1.3258),
    (40, "HRP"): (0.4958, 0.6171, 0.3185, 1.4561),
    (40, "CVaR"): (0.1531, 0.2001, 0.3516, 1.0569),
    (50, "EW"): (0.6008, 0.7399, 0.3604, 1.6683),
    (50, "GMV"): (0.3947, 0.4992, 0.2678, 1.2845),
    (50, "HRP"): (0.4637, 0.5620, 0.3258, 1.4021),
    (50, "CVaR"): (0.2165, 0.2858, 0.3086, 1.1170),
}


def load_returns_from_prices(price_csv: Path, assets: int) -> pd.DataFrame:
    df = pd.read_csv(price_csv, parse_dates=["Date"]).set_index("Date").iloc[:, :assets]
    if not df.index.is_unique or not df.index.is_monotonic_increasing:
        raise ValueError("Prices require unique ascending dates")
    prices = df.to_numpy(dtype=np.float64)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Non-finite or non-positive prices")
    rets = (prices[1:] - prices[:-1]) / prices[:-1]
    return pd.DataFrame(rets, index=df.index[1:], columns=df.columns)


def run_fixed_weight_backtest(returns_df: pd.DataFrame, rebal_locs: list[int],
                              eval_end_loc: int, strategy: str, lookback: int, alpha: float):
    capital = 10_000.0
    equity = [capital]
    daily = []
    values = returns_df.to_numpy(dtype=float)
    for idx, t0 in enumerate(rebal_locs):
        if t0 < lookback:
            raise ValueError(f"Insufficient lookback at index {t0}")
        t1 = rebal_locs[idx + 1] if idx + 1 < len(rebal_locs) else eval_end_loc
        hist = values[t0 - lookback:t0]
        w = optimize_weights(strategy, hist, alpha=alpha)
        for t in range(t0, t1):
            r = float(np.dot(w, values[t]))
            pnl = r * capital
            capital += pnl
            equity.append(capital)
            daily.append(pnl / (capital - pnl + 1e-12))
    metrics = perf_metrics(equity, daily)
    metrics["TestDays"] = len(daily)
    metrics["FirstDate"] = returns_df.index[rebal_locs[0]].strftime("%Y-%m-%d")
    metrics["LastDate"] = returns_df.index[eval_end_loc - 1].strftime("%Y-%m-%d")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--price-csv", type=Path, default=Path("asset_data/full_dataset.csv"))
    parser.add_argument("--pools", nargs="+", type=int, choices=(30, 40, 50), default=[30, 40, 50])
    parser.add_argument("--lookback", type=int, default=60)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--cvar-alpha", type=float, default=0.95)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-root", type=Path, default=Path("results/traditional"))
    args = parser.parse_args()

    run_id = validate_run_id(args.run_id or new_run_id().replace("author_", "trad_"))
    out_dir = (args.output_root / run_id).resolve()
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)

    author_rows, paper_rows = [], []
    for pool in args.pools:
        ret_df = load_returns_from_prices(args.price_csv, pool)
        # Protocol 1: Author 1237-day (2020-01-31..2024-12-30) matching TS_Traditional/run_benchmark.ipynb
        sub_author = ret_df.loc["2019-10-09":"2024-12-30"]
        rebal_dt = pd.to_datetime(REBAL_DATES_AUTHOR)
        author_locs = [sub_author.index.get_loc(d) for d in rebal_dt
                       if d in sub_author.index and sub_author.index.get_loc(d) >= args.lookback]
        # Protocol 2: Paper full test period (2020-01-01..2024-12-27), 20-day rebalancing from first test day
        test_mask = (ret_df.index >= "2020-01-01") & (ret_df.index <= "2024-12-27")
        test_pos = np.flatnonzero(test_mask)
        paper_locs = list(range(int(test_pos[0]), int(test_pos[-1]) + 1, args.horizon))
        paper_end = int(test_pos[-1]) + 1

        for strat in TRADITIONAL:
            m_auth = run_fixed_weight_backtest(sub_author, author_locs, len(sub_author),
                                               strat, args.lookback, args.cvar_alpha)
            paper_ref = dict(zip(PRIMARY_METRICS, PAPER_TRADITIONAL[(pool, strat)]))
            author_rows.append({
                "pool": pool, "strategy": strat,
                **{k: m_auth[k] for k in (*PRIMARY_METRICS, "TestDays", "FirstDate", "LastDate")},
                **{f"paper_{k}": paper_ref[k] for k in PRIMARY_METRICS},
                **{f"delta_{k}": m_auth[k] - paper_ref[k] for k in PRIMARY_METRICS},
            })

            m_pap = run_fixed_weight_backtest(ret_df, paper_locs, paper_end,
                                              strat, args.lookback, args.cvar_alpha)
            paper_rows.append({
                "pool": pool, "strategy": strat,
                **{k: m_pap[k] for k in (*PRIMARY_METRICS, "TestDays", "FirstDate", "LastDate")},
                **{f"paper_{k}": paper_ref[k] for k in PRIMARY_METRICS},
            })

    for name, rows in (("author_1237_comparison.csv", author_rows), ("paper_1256_summary.csv", paper_rows)):
        with (out_dir / name).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    lines = [f"# Traditional Baselines Verification ({run_id})", f"Created at: {now()}", ""]
    lines.append("## 1. Author 1,237-day protocol (2020-01-31..2024-12-30) vs Paper Table 1/5")
    lines.append("| Pool | Method | Sharpe (Paper / Δ) | Sortino (Paper / Δ) | MDD (Paper / Δ) | Wealth (Paper / Δ) | Days |")
    lines.append("| ---: | --- | --- | --- | --- | --- | ---: |")
    for r in author_rows:
        lines.append(
            f"| {r['pool']} | {r['strategy']} "
            f"| {r['Sharpe']:.4f} ({r['paper_Sharpe']:.4f} / {r['delta_Sharpe']:+.4f}) "
            f"| {r['Sortino']:.4f} ({r['paper_Sortino']:.4f} / {r['delta_Sortino']:+.4f}) "
            f"| {r['MaxDrawdown']:.4f} ({r['paper_MaxDrawdown']:.4f} / {r['delta_MaxDrawdown']:+.4f}) "
            f"| {r['FinalWealthFactor']:.4f} ({r['paper_FinalWealthFactor']:.4f} / {r['delta_FinalWealthFactor']:+.4f}) "
            f"| {r['TestDays']} |"
        )
    lines += ["", "## 2. Unified Paper Test Period (2020-01-02..2024-12-27, 20-day rebalancing)"]
    lines.append("| Pool | Method | Sharpe | Sortino | MDD | Wealth | Days |")
    lines.append("| ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for r in paper_rows:
        lines.append(
            f"| {r['pool']} | {r['strategy']} | {r['Sharpe']:.4f} | {r['Sortino']:.4f} "
            f"| {r['MaxDrawdown']:.4f} | {r['FinalWealthFactor']:.4f} | {r['TestDays']} |"
        )
    summary_text = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(summary_text)
    json_file(out_dir / "manifest.json", {
        "run_id": run_id, "created_at": now(), "price_csv": str(args.price_csv),
        "pools": args.pools, "lookback": args.lookback, "horizon": args.horizon,
        "cvar_alpha": args.cvar_alpha, "solver": "CLARABEL (strict feasible)",
    })
    print(summary_text)
    print(f"SAVED -> {out_dir}")


if __name__ == "__main__":
    main()
