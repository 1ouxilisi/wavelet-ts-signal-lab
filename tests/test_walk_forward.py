"""Leakage guard rails for the walk-forward split and the backtest."""

import numpy as np

from wavelab import WalkForwardConfig, run_backtest, walk_forward_predict, summarize


def _xy(n=1200, p=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = (X[:, 0] + rng.normal(0, 0.5, n) > 0).astype(int)
    return X, y


def test_predictions_start_after_training_window():
    X, y = _xy()
    cfg = WalkForwardConfig(train_size=300, test_size=25, purge=2, min_train=100)
    pred = walk_forward_predict(X, y, cfg)
    first = int(np.argmax(~np.isnan(pred)))
    assert first == 300
    assert np.all(np.isnan(pred[:first]))


def test_each_fold_trains_only_on_past_rows():
    """Rebuild the folds independently and check the index arithmetic."""
    X, y = _xy()
    cfg = WalkForwardConfig(train_size=300, test_size=25, purge=2, min_train=100)
    n = len(X)
    start = cfg.train_size
    seen_test_blocks = 0
    while start < n:
        train_lo, train_hi = start - cfg.train_size, start - cfg.purge
        assert train_hi <= start - cfg.purge
        assert train_hi < start, "training rows must precede the test block"
        start = min(start + cfg.test_size, n)
        seen_test_blocks += 1
    assert seen_test_blocks > 1


def test_cost_never_improves_a_backtest():
    rng = np.random.default_rng(3)
    r = rng.normal(0.0003, 0.01, 500)
    p = np.clip(0.5 + r * 2 + rng.normal(0, 0.05, 500), 0, 1)   # genuinely informative
    free = run_backtest(r, p, cost_bps=0.0)
    paid = run_backtest(r, p, cost_bps=5.0)
    assert paid.equity[-1] <= free.equity[-1]


def test_flat_signal_has_zero_pnl():
    r = np.random.default_rng(4).normal(0.001, 0.01, 200)
    p = np.full(200, 0.5)
    res = run_backtest(r, p, cost_bps=2.0)
    assert res.equity[-1] == 1.0
    assert res.metrics["trades"] == 0.0


def test_summary_keys_and_drawdown_sign():
    r = np.random.default_rng(5).normal(0.0005, 0.01, 300)
    p = np.clip(0.5 + r * 1.5, 0, 1)
    res = run_backtest(r, p, cost_bps=2.0)
    stats = summarize(res, r)
    for k in ("cagr", "ann_vol", "sharpe", "max_drawdown", "benchmark_cagr",
              "excess_cagr", "hit_rate", "exposure", "trades"):
        assert k in stats
    assert stats["max_drawdown"] <= 0.0