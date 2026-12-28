from pathlib import Path

import numpy as np
import pandas as pd


from utils.sit_metrics import perf_metrics


TRADITIONAL = ("EW", "GMV", "HRP", "CVaR")


def valid_weights(values: np.ndarray, assets: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if (values.shape != (assets,) or not np.isfinite(values).all()
            or values.min() < -1e-7 or abs(values.sum() - 1) > 1e-6):
        raise ValueError(f"Invalid fully-invested long-only weights: {values}")
    values = np.maximum(values, 0)
    return values / values.sum()


def optimize_weights(strategy: str, history: np.ndarray, alpha: float = 0.95,
                     expected: np.ndarray | None = None, cvar_lambda: float | None = None) -> np.ndarray:
    history = np.asarray(history, dtype=float)
    if history.ndim != 2 or len(history) < 2 or not np.isfinite(history).all():
        raise ValueError("Require finite historical return scenarios [T,D]")
    t, d = history.shape
    if strategy == "EW":
        return np.full(d, 1 / d)
    covariance = np.cov(history, rowvar=False) + 1e-8 * np.eye(d)
    if strategy == "HRP":
        from scipy.cluster.hierarchy import leaves_list, linkage
        from scipy.spatial.distance import squareform

        std = np.sqrt(np.diag(covariance))
        corr = np.clip(covariance / np.outer(std, std), -1, 1)
        distance = np.sqrt(np.maximum(0, (1 - corr) / 2))
        np.fill_diagonal(distance, 0)
        order = leaves_list(linkage(squareform(distance, checks=True), method="single")).tolist()
        weights = np.ones(d)
        clusters = [order]
        while clusters:
            children = []
            for cluster in clusters:
                if len(cluster) <= 1:
                    continue
                left, right = cluster[:len(cluster) // 2], cluster[len(cluster) // 2:]
                variances = []
                for child in (left, right):
                    cov = covariance[np.ix_(child, child)]
                    ivp = 1 / np.diag(cov)
                    ivp /= ivp.sum()
                    variances.append(float(ivp @ cov @ ivp))
                allocation = variances[1] / sum(variances)
                weights[left] *= allocation
                weights[right] *= 1 - allocation
                children.extend((left, right))
            clusters = children
        return valid_weights(weights / weights.sum(), d)
    if strategy not in ("GMV", "CVaR", "MeanCVaR") or not 0 < alpha < 1:
        raise ValueError(f"Invalid optimizer or alpha: {strategy}, {alpha}")
    import cvxpy as cp

    if "CLARABEL" not in cp.installed_solvers():
        raise RuntimeError("CLARABEL is required; no optimizer fallback is allowed")
    w = cp.Variable(d)
    constraints = [w >= 0, cp.sum(w) == 1]
    if strategy == "GMV":
        objective = cp.quad_form(w, cp.psd_wrap(covariance * 10_000))
    elif strategy == "CVaR":
        zeta, excess = cp.Variable(), cp.Variable(t, nonneg=True)
        # Scaling improves solver conditioning without changing the optimum.
        losses = -(history * 100.0) @ w
        constraints += [excess >= losses - zeta]
        objective = zeta + cp.sum(excess) / ((1.0 - alpha) * t)
    else:
        # Paper Appendix F Eq. 55 constrained CVaR:
        # min_w CVaR_alpha(history @ w)  s.t.  w^T mu >= Q_0.75(mu)  (default when cvar_lambda is None)
        # Or Lagrangian form when cvar_lambda > 0 is explicitly requested.
        pred = np.asarray(expected, dtype=float)
        if pred.ndim == 2 and pred.shape[1] == d and len(pred) >= 1:
            mu = pred.mean(axis=0)
        elif pred.ndim == 1 and pred.shape == (d,):
            mu = pred
        else:
            raise ValueError("MeanCVaR needs finite predicted returns [K,D] or [D]")
        if not np.isfinite(mu).all():
            raise ValueError("Non-finite predicted expected returns")
        zeta, excess = cp.Variable(), cp.Variable(t, nonneg=True)
        losses = -(history * 100.0) @ w
        constraints += [excess >= losses - zeta]
        cvar_term = zeta + cp.sum(excess) / ((1.0 - alpha) * t)
        if cvar_lambda is None or cvar_lambda <= 0:
            constraints += [(mu * 100.0) @ w >= float(np.quantile(mu, 0.75) * 100.0)]
            objective = cvar_term
        else:
            objective = -(mu * 100.0) @ w + cvar_lambda * cvar_term
    problem = cp.Problem(cp.Minimize(objective), constraints)
    problem.solve(solver="CLARABEL", tol_gap_abs=1e-9, tol_feas=1e-9, tol_gap_rel=1e-9)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or w.value is None:
        raise RuntimeError(f"{strategy} solver failed: {problem.status}")
    return valid_weights(w.value, d)


def performance_metrics(returns: np.ndarray, equity: np.ndarray) -> dict:
    metrics = perf_metrics(equity, returns)
    metrics["TestDays"] = len(returns)
    return metrics


def backtest(market, policy, rebal_dates, trade_cost_bps: float = 0) -> tuple:
    if not 0 <= trade_cost_bps < 10_000:
        raise ValueError("Require 0 <= trade_cost_bps < 10000")
    rebal_dates = set(rebal_dates)
    origins = market.test_origins()
    capital, weights, equity, rows, daily = 10_000.0, None, [10_000.0], [], []
    for origin in origins:
        date = market.dates[origin].strftime("%Y-%m-%d")
        turnover = 0.0
        is_rebal = weights is None or date in rebal_dates
        if is_rebal:
            target = valid_weights(policy(int(origin)), market.assets)
            old_weights = np.zeros(market.assets) if weights is None else weights
            turnover = float(np.abs(target - old_weights).sum())
            weights = target
        cost_fraction = turnover * trade_cost_bps * 1e-4
        if cost_fraction >= 1:
            raise ValueError("Trading costs exhaust capital")
        realized = market.returns[origin].astype(float)
        gross_return = float(weights @ realized)
        net_return = (1 - cost_fraction) * (1 + gross_return) - 1
        row = dict(Date=date, RealizationDate=market.dates[origin + 1].strftime("%Y-%m-%d"),
                   DailyReturn=net_return, DailyPnL=capital * net_return,
                   Cost=capital * cost_fraction, Turnover=turnover, Rebalanced=is_rebal)
        row.update({f"Weight_{name}": float(w) for name, w in zip(market.asset_names, weights)})
        capital *= 1 + net_return
        row["CumulativeCapital"] = capital
        rows.append(row)
        equity.append(capital)
        daily.append(net_return)
        # Unified fixed-target-weight convention between rebalance decisions.
    return pd.DataFrame(rows), performance_metrics(np.array(daily), np.array(equity)), np.array(equity)


def save_backtest(directory: Path, market, policy, rebal_dates, trade_cost_bps: float = 0):
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(f"Refusing to overwrite backtest: {directory}")
    rows, metrics, equity = backtest(market, policy, rebal_dates, trade_cost_bps)
    directory.mkdir(parents=True)
    rows.to_csv(directory / "test_positions.csv", index=False)
    pd.DataFrame([metrics]).to_csv(directory / "test_metrics.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(market.dates[market.test_origins() + 1], equity[1:])
    axis.set(xlabel="Realization date", ylabel="Capital", title="S&P main experiment")
    axis.grid(True)
    figure.tight_layout()
    figure.savefig(directory / "test_equity_curve.png")
    plt.close(figure)
    return metrics
