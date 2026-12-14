"""Meta-labeling: a second model decides whether to act on the wavelet trend signal.

Primary signal  : sign of the low-pass (approximation-only) wavelet slope, computed on
                  a trailing window so it stays causal.
Events          : every 5th bar; barriers are 2-sigma profit / 2-sigma stop with a
                  20-bar vertical cap (TripleBarrierConfig).
Secondary model : logistic regression on the same 12 features, predicting whether the
                  primary side was right. Walk-forward with a purge equal to the label
                  horizon expressed in events (20 bars / 5 = 4 events).

Writes ``results/meta.md``, ``results/meta.json`` and ``results/figures/meta.png``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore", message="'C' was deprecated")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wavelab import (  # noqa: E402
    TripleBarrierConfig,
    WalkForwardConfig,
    load_fred_csv,
    meta_labels,
    price_features,
    triple_barrier_labels,
    walk_forward_predict,
    wave_features,
    wavelet_trend,
)

WAVELET = "sym8"
LEVEL = 4
WINDOW = 256
EVENT_STEP = 5
TB = TripleBarrierConfig(pt_mult=2.0, sl_mult=2.0, vol_window=50, max_hold=20)
# label horizon (20 bars) / event step (5 bars) = 4 events of purge
CFG = WalkForwardConfig(train_size=200, test_size=20, purge=TB.max_hold // EVENT_STEP,
                        min_train=120)
COST_BPS = 2.0


def _gbm():
    """Gradient-boosted trees for the secondary model.

    HistGradientBoostingClassifier is sklearn's LightGBM-style implementation; the
    pipeline swaps to LightGBM or XGBoost by changing this factory only.
    """
    return HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=150,
        l2_regularization=1.0, random_state=0)


def main() -> None:
    figs = ROOT / "results" / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    series = load_fred_csv(ROOT / "data" / "SP500.csv")
    log_price = np.log(series.close)
    r = series.log_ret

    events = np.arange(WINDOW, len(series.close) - TB.max_hold - 1, EVENT_STEP)
    ev = triple_barrier_labels(series.close, r, events=events, cfg=TB).reset_index(drop=True)

    sides = np.array([1 if wavelet_trend(log_price, int(t), window=WINDOW,
                                         wavelet=WAVELET, level=LEVEL) > 0 else -1
                      for t in ev["t"]])
    y = meta_labels(ev, sides)

    X = np.array([
        price_features(r[t - WINDOW + 1: t + 1]) + wave_features(r[t - WINDOW + 1: t + 1],
                                                                wavelet=WAVELET, level=LEVEL)
        for t in ev["t"]
    ])

    prob_logit = walk_forward_predict(X, y, CFG)
    prob = walk_forward_predict(X, y, CFG, model_factory=_gbm)
    mask = ~np.isnan(prob)
    ret = ev["ret"].to_numpy()[mask]
    side = sides[mask]
    y_oos = y[mask]
    p = prob[mask]

    auc = float(roc_auc_score(y_oos, p))
    auc_logit = float(roc_auc_score(y_oos, prob_logit[mask]))
    base_prec = float(np.mean(y_oos))

    rows = []
    for thr in (0.50, 0.55, 0.60, 0.65):
        take = p >= thr
        if take.sum() == 0:
            rows.append({"threshold": thr, "coverage": 0.0, "precision": float("nan"),
                         "bps_per_event": float("nan"), "n": 0})
            continue
        rows.append({
            "threshold": thr,
            "coverage": float(take.mean()),
            "precision": float(np.mean(y_oos[take])),
            "bps_per_event": float(np.mean(side[take] * ret[take]) * 1e4),
            "n": int(take.sum()),
        })

    # equity: position = side when taken, flat otherwise, cost on position changes
    pos = np.where(p >= 0.55, side, 0.0)
    turnover = np.abs(np.diff(np.concatenate([[0.0], pos])))
    pnl = pos * ret - turnover * (COST_BPS / 1e4)
    equity = np.cumprod(1.0 + pnl)
    always = np.cumprod(1.0 + side * ret)
    n_years = len(pnl) * EVENT_STEP / 252
    cagr = equity[-1] ** (1 / max(n_years, 1e-9)) - 1
    sharpe = float(np.mean(pnl) / np.std(pnl, ddof=1) * np.sqrt(252 / EVENT_STEP))

    out = {
        "events": int(len(ev)),
        "oos_events": int(mask.sum()),
        "label_mix": {str(k): int(v) for k, v in ev["label"].value_counts().items()},
        "mean_hold_bars": float(ev["hold"].mean()),
        "primary_precision": float(np.mean(y)),
        "meta_auc": auc,
        "meta_auc_logistic": auc_logit,
        "base_precision": base_prec,
        "thresholds": rows,
        "portfolio": {"cagr": float(cagr), "sharpe": sharpe,
                      "always_in_cagr": float(always[-1] ** (1 / max(n_years, 1e-9)) - 1)},
    }

    _fig(figs / "meta.png", p, y_oos, equity, always)
    _report(out, TB, CFG)
    (ROOT / "results" / "meta.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"events={out['events']} oos={out['oos_events']} "
          f"labels={out['label_mix']} mean_hold={out['mean_hold_bars']:.1f}")
    print(f"primary precision={out['primary_precision']:.3f} "
          f"meta AUC gbm={auc:.3f} logistic={auc_logit:.3f}")
    for row in rows:
        print(f"  p>={row['threshold']:.2f} coverage={row['coverage']:.0%} "
              f"precision={row['precision']:.3f} bps={row['bps_per_event']:.1f} n={row['n']}")
    print(f"filtered CAGR={cagr:.2%} sharpe={sharpe:.2f} | always-in CAGR="
          f"{out['portfolio']['always_in_cagr']:.2%}")


def _fig(path: Path, p: np.ndarray, y: np.ndarray, equity: np.ndarray,
         always: np.ndarray) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0),
                                   gridspec_kw={"width_ratios": [1, 1.3]})
    thrs = np.linspace(0.45, 0.7, 40)
    prec = [np.mean(y[p >= t]) if (p >= t).sum() > 20 else np.nan for t in thrs]
    cov = [(p >= t).mean() for t in thrs]
    ax1.plot(thrs, prec, color="#1f4e79", lw=1.6)
    ax1.axhline(np.mean(y), color="#c8553d", ls="--", lw=1, label="primary precision")
    ax1.set_xlabel("meta probability threshold")
    ax1.set_ylabel("precision of taken events")
    ax1.set_title("Meta-labeling filter")
    ax1.legend(frameon=False)
    ax1.grid(alpha=0.25)

    ax2.plot(equity, color="#1f4e79", lw=1.6, label="meta-filtered (p>=0.55)")
    ax2.plot(always, color="#9aa5b1", lw=1.2, ls="--", label="always take primary")
    ax2.set_title("Out-of-sample growth of 1.0, 2 bps per side")
    ax2.set_xlabel("events")
    ax2.legend(frameon=False)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _report(out: dict, tb: TripleBarrierConfig, cfg: WalkForwardConfig) -> None:
    rows = "\n".join(
        f"| {r['threshold']:.2f} | {r['coverage']:.0%} | {r['precision']:.3f} | "
        f"{r['bps_per_event']:+.1f} | {r['n']} |"
        for r in out["thresholds"]
    )
    text = f"""# Triple-barrier labeling and meta-labeling

Primary signal: sign of the low-pass wavelet slope (approximation-only reconstruction of
a {WINDOW}-bar trailing window, {WAVELET} level {LEVEL}), which is causal by construction.
Labels: {tb.pt_mult:.0f}-sigma profit barrier, {tb.sl_mult:.0f}-sigma stop, {tb.max_hold}-bar
vertical cap, sigma from a {tb.vol_window}-bar trailing window. Events every {EVENT_STEP} bars.

| quantity | value |
| --- | --- |
| events | {out['events']} |
| label mix (+1 / 0 / -1) | {out['label_mix'].get('1', 0)} / {out['label_mix'].get('0', 0)} / {out['label_mix'].get('-1', 0)} |
| mean hold (bars) | {out['mean_hold_bars']:.1f} |
| primary precision (all events) | {out['primary_precision']:.3f} |
| meta model OOS AUC (gradient boosting) | {out['meta_auc']:.3f} |
| meta model OOS AUC (logistic baseline) | {out['meta_auc_logistic']:.3f} |
| OOS events | {out['oos_events']} |

Walk-forward: {cfg.train_size} events train, {cfg.test_size} test, purge {cfg.purge} events
(= the {tb.max_hold}-bar label horizon at {EVENT_STEP}-bar spacing).

| threshold | coverage | precision | bps / taken event | n |
| --- | --- | --- | --- | --- |
{rows}

Filtered portfolio: CAGR {out['portfolio']['cagr']:.2%}, Sharpe {out['portfolio']['sharpe']:.2f}
vs always-take-primary CAGR {out['portfolio']['always_in_cagr']:.2%}.

Read this as a framework demonstration rather than an alpha claim: the secondary model is
a shallow gradient-boosted tree ensemble on twelve features, the sample is one asset, and
the primary signal barely beats a coin flip on it. What it does
show is the part the brief asks for - a primary signal, a secondary filter, barrier
labels with a volatility-scaled horizon, and a purge that matches the label horizon
instead of a convenient fixed number.
"""
    (ROOT / "results" / "meta.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()