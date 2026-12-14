"""Long/flat backtest of a probabilistic signal, with costs and honest metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TRADING_DAYS = 252


@dataclass(frozen=True)
class BacktestResult:
    equity: np.ndarray
    positions: np.ndarray
    strategy_ret: np.ndarray
    metrics: dict


def run_backtest(
    forward_ret: np.ndarray,
    prob_up: np.ndarray,
    entry: float = 0.55,
    exit_: float = 0.45,
    cost_bps: float = 2.0,
) -> BacktestResult:
    """Long when ``p > entry``, flat when ``p < exit_``, hold in between.

    The hysteresis band is what stops the position from churning on every small
    probability wiggle, which matters more than the raw hit rate once 2 bps per
    side enters the picture.
    """
    r = np.asarray(forward_ret, dtype=float)
    p = np.asarray(prob_up, dtype=float)
    if r.shape != p.shape:
        raise ValueError("forward_ret and prob_up must have the same shape")

    pos = np.zeros(len(p))
    state = 0.0
    for i, pi in enumerate(p):
        if np.isnan(pi):
            pos[i] = 0.0
            state = 0.0
            continue
        if state == 0.0 and pi > entry:
            state = 1.0
        elif state == 1.0 and pi < exit_:
            state = 0.0
        pos[i] = state

    turnover = np.abs(np.diff(np.concatenate([[0.0], pos])))
    cost = turnover * (cost_bps / 1e4)
    strat = pos * r - cost
    equity = np.cumprod(1.0 + strat)

    return BacktestResult(
        equity=equity,
        positions=pos,
        strategy_ret=strat,
        metrics={
            "hit_rate": _hit_rate(pos, r),
            "exposure": float(np.mean(pos)),
            "trades": float(turnover.sum()),
            "cost_drag_bps_per_year": float(cost.mean() * TRADING_DAYS * 1e4),
        },
    )


def _hit_rate(pos: np.ndarray, r: np.ndarray) -> float:
    active = pos > 0
    if not np.any(active):
        return float("nan")
    return float(np.mean(r[active] > 0))


def summarize(result: BacktestResult, benchmark_ret: np.ndarray | None = None) -> dict:
    """Return CAGR, volatility, Sharpe, max drawdown, and optional excess stats."""
    ret = result.strategy_ret
    equity = result.equity
    ann_ret = float(equity[-1] ** (TRADING_DAYS / len(ret)) - 1.0) if len(ret) else 0.0
    vol = float(np.std(ret, ddof=1) * np.sqrt(TRADING_DAYS)) if len(ret) > 1 else 0.0
    sharpe = float(np.mean(ret) / np.std(ret, ddof=1) * np.sqrt(TRADING_DAYS)) if vol > 0 else 0.0

    peak = np.maximum.accumulate(equity)
    max_dd = float(np.min(equity / peak - 1.0)) if len(equity) else 0.0

    out = {
        "cagr": ann_ret,
        "ann_vol": vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "total_return": float(equity[-1] - 1.0) if len(equity) else 0.0,
        "days": int(len(ret)),
        **result.metrics,
    }
    if benchmark_ret is not None:
        b = np.asarray(benchmark_ret, dtype=float)
        be = np.cumprod(1.0 + b)
        out["benchmark_cagr"] = float(be[-1] ** (TRADING_DAYS / len(b)) - 1.0)
        out["benchmark_sharpe"] = float(np.mean(b) / np.std(b, ddof=1) * np.sqrt(TRADING_DAYS))
        out["excess_cagr"] = out["cagr"] - out["benchmark_cagr"]
    return out

def timing_alpha(strategy_ret: np.ndarray, bench_ret: np.ndarray,
                 exposure: float, periods: int = TRADING_DAYS) -> dict:
    """Separate timing skill from market beta.

    A long/flat overlay on a rising index inherits the index drift, so its Sharpe
    is not evidence of skill. The honest decomposition is

        strategy = exposure * benchmark + timing

    and this function measures the residual: annualised mean, t-stat, and the
    information ratio of the timing component.
    """
    s = np.asarray(strategy_ret, dtype=float)
    b = np.asarray(bench_ret, dtype=float)
    diff = s - exposure * b
    n = len(diff)
    if n < 2:
        return {"alpha_ann": 0.0, "alpha_tstat": 0.0, "info_ratio": 0.0, "n": n}
    mu = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    tstat = mu / (sd / np.sqrt(n)) if sd > 0 else 0.0
    return {
        "alpha_ann": mu * periods,
        "alpha_tstat": float(tstat),
        "info_ratio": float(mu / sd * np.sqrt(periods)) if sd > 0 else 0.0,
        "n": n,
    }
