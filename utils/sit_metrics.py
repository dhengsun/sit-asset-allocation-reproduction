"""Shared portfolio performance metrics (aligned with paper Sec. 3.1 and author code)."""

import math
import numpy as np


PRIMARY_METRICS = ('Sharpe', 'Sortino', 'MaxDrawdown', 'FinalWealthFactor')
DIAGNOSTIC_METRICS = ('TestVaR95', 'TestCVaR95', 'Calmar', 'TotalTurnover',
                      'AverageDailyTurnover', 'AverageRebalanceTurnover', 'AverageHHI',
                      'AverageEffectiveAssets', 'AverageEntropy', 'AverageMaxWeight',
                      'TestDays', 'RebalanceCount')
PAPER_METRICS = {
    30: dict(zip(PRIMARY_METRICS, (0.5496, 0.6797, 0.3415, 1.5678))),
    40: dict(zip(PRIMARY_METRICS, (0.6717, 0.8232, 0.3611, 1.7903))),
    50: dict(zip(PRIMARY_METRICS, (0.7715, 0.9743, 0.3271, 1.9215))),
}


def perf_metrics(equity, returns, ann=252):
    """Zero risk-free rate, ann=252, Sortino downside std over negative returns only."""
    eq = np.asarray(equity, dtype=float)
    rets = np.asarray(returns, dtype=float)
    if len(rets) == 0 or len(eq) != len(rets) + 1:
        raise ValueError('Need daily returns and equity including initial capital')
    if not np.isfinite(rets).all() or not np.isfinite(eq).all() or (eq <= 0).any():
        raise ValueError('Non-finite or non-positive equity/returns')
    neg = rets[rets < 0]
    neg_std = float(neg.std()) if len(neg) else 0.0
    peak = np.maximum.accumulate(eq)
    max_dd = float(np.max((peak - eq) / (peak + 1e-12)))
    fin_wf = float(eq[-1] / eq[0])
    ann_ret = float(fin_wf ** (ann / len(rets)) - 1.0)
    ann_vol = float(rets.std() * math.sqrt(ann))
    sharpe = float((rets.mean() / (rets.std() + 1e-12)) * math.sqrt(ann))
    sortino = float((rets.mean() / (neg_std + 1e-12)) * math.sqrt(ann))
    win_rate = float((rets > 0).mean())
    return dict(Sharpe=sharpe, Sortino=sortino, MaxDrawdown=max_dd,
                AnnualReturn=ann_ret, AnnualVol=ann_vol,
                FinalWealthFactor=fin_wf, WinRate=win_rate)


def test_diagnostics(returns, weights, turnovers, rebalanced, annual_return, max_drawdown):
    returns = [float(value) for value in returns]
    weights = [[float(value) for value in row] for row in weights]
    turnovers = [float(value) for value in turnovers]
    n = len(returns)
    if not n or not (len(weights) == len(turnovers) == len(rebalanced) == n):
        raise ValueError('Daily returns, weights and turnover must have equal nonzero lengths')
    width = len(weights[0])
    if not width or any(len(row) != width for row in weights):
        raise ValueError('Inconsistent asset dimensions')
    if any(not math.isfinite(x) for x in [*returns, *turnovers, annual_return, max_drawdown]):
        raise ValueError('Non-finite diagnostic input')
    if any(t < 0 for t in turnovers) or max_drawdown < 0:
        raise ValueError('Negative turnover or drawdown')
    for row in weights:
        if any(not math.isfinite(w) or w < 0 for w in row) or abs(sum(row) - 1) > 1e-5:
            raise ValueError('Expected long-only fully-invested weights')
    losses = sorted((-r for r in returns), reverse=True)
    mass = 0.05 * n
    full = int(mass)
    fraction = mass - full
    cvar = (sum(losses[:full]) + (fraction * losses[full] if fraction else 0)) / mass
    ascending = list(reversed(losses))
    var = ascending[math.ceil(0.95 * n) - 1]
    hhi = [sum(w * w for w in row) for row in weights]
    entropy = [-sum(w * math.log(w) for w in row if w > 0) for row in weights]
    decisions = sum(bool(value) for value in rebalanced)
    if not decisions:
        raise ValueError('No portfolio decisions recorded')
    if any(t and not flag for t, flag in zip(turnovers, rebalanced)):
        raise ValueError('Turnover recorded outside a decision date')
    return dict(TestVaR95=var, TestCVaR95=cvar,
                Calmar=annual_return / max_drawdown if max_drawdown else None,
                TotalTurnover=sum(turnovers), AverageDailyTurnover=sum(turnovers) / n,
                AverageRebalanceTurnover=sum(turnovers) / decisions,
                AverageHHI=sum(hhi) / n,
                AverageEffectiveAssets=sum(1 / value for value in hhi) / n,
                AverageEntropy=sum(entropy) / n,
                AverageMaxWeight=sum(max(row) for row in weights) / n,
                TestDays=n, RebalanceCount=decisions)
