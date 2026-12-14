"""Robustness sweep + a label-permutation control.

A single backtest number is not evidence. This script answers two questions:

1. Does the wavelet block still help when the window, the mother wavelet, and the
   entry threshold move?
2. Can the same pipeline manufacture a Sharpe ratio out of pure noise? The
   permutation control shuffles the labels, keeps every other step identical, and
   must collapse to ~0.

Writes ``results/sensitivity.md`` and ``results/sensitivity.csv``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wavelab import (  # noqa: E402
    WalkForwardConfig,
    build_matrix,
    load_fred_csv,
    run_backtest,
    summarize,
    walk_forward_predict,
)

CFG = WalkForwardConfig(train_size=750, test_size=21, purge=1, min_train=250)
WINDOWS = (128, 256)
WAVELETS = ("sym8", "db4")
ENTRIES = (0.55, 0.60)
MAX_LEVEL = 4


def evaluate(r: np.ndarray, kind: str, window: int, wavelet: str, y_perm_seed=None):
    X, y, idx = build_matrix(r, window=window, kind=kind, wavelet=wavelet, level=MAX_LEVEL)
    if y_perm_seed is not None:
        y = np.random.default_rng(y_perm_seed).permutation(y)
    prob = walk_forward_predict(X, y, CFG)
    mask = ~np.isnan(prob)
    fwd = r[idx + 1][mask]
    out = {}
    for entry in ENTRIES:
        bt = run_backtest(fwd, prob[mask], entry=entry, exit_=1.0 - entry, cost_bps=2.0)
        out[entry] = summarize(bt, fwd)
    return out


def main() -> None:
    series = load_fred_csv(ROOT / "data" / "SP500.csv")
    r = series.log_ret

    rows = []
    for kind in ("wavelet", "baseline"):
        for window in WINDOWS:
            # the baseline feature set does not use a mother wavelet, so it is
            # reported once per window instead of duplicated per wavelet
            for wavelet in (WAVELETS if kind == "wavelet" else ("n/a",)):
                stats = evaluate(r, kind, window, wavelet)
                for entry, s in stats.items():
                    rows.append({
                        "feature_set": kind, "window": window, "wavelet": wavelet,
                        "entry": entry, "cagr": s["cagr"], "sharpe": s["sharpe"],
                        "max_drawdown": s["max_drawdown"], "exposure": s["exposure"],
                        "trades": s["trades"], "hit_rate": s["hit_rate"],
                    })

    # permutation control on the metric that leakage would move: accuracy.
    # (Sharpe is not a leakage detector here - a long-biased overlay on a rising
    # index keeps a positive Sharpe even with random labels, which is itself the
    # reason the report leads with accuracy and timing alpha.)
    ctrl = []
    for kind in ("wavelet", "baseline"):
        for seed in (0, 1, 2):
            X, y, idx = build_matrix(r, window=256, kind=kind, wavelet="sym8", level=MAX_LEVEL)
            y_perm = np.random.default_rng(seed).permutation(y)
            prob = walk_forward_predict(X, y_perm, CFG)
            m = ~np.isnan(prob)
            ctrl.append({"feature_set": kind, "seed": seed,
                         "accuracy": float(np.mean((prob[m] > 0.5) == y_perm[m]))})

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "sensitivity.csv", index=False)

    ctrl_df = pd.DataFrame(ctrl)
    pivot = df.pivot_table(index=["feature_set", "window", "wavelet"],
                           columns="entry", values="sharpe")

    lines = ["# Sensitivity and leakage control", "",
             "S&P 500 daily, walk-forward with a 750-bar training window and a 1-bar purge.",
             "Values are out-of-sample Sharpe, long/flat, 2 bps per side. Sharpe is shown for",
             "completeness only - it is dominated by index drift, which is why the permutation",
             "control at the bottom tests accuracy, the metric leakage would actually move.", "",
             "| feature set | window | wavelet | entry 0.55 | entry 0.60 |",
             "| --- | --- | --- | --- | --- |"]
    for (kind, window, wavelet), row in pivot.iterrows():
        lines.append(f"| {kind} | {window} | {wavelet} | {row[0.55]:.2f} | {row[0.60]:.2f} |")

    lines += ["", "Median Sharpe by feature set across the sweep:", ""]
    for kind, g in df.groupby("feature_set"):
        lines.append(f"* {kind}: median {g['sharpe'].median():.2f}, "
                     f"range {g['sharpe'].min():.2f} to {g['sharpe'].max():.2f} "
                     f"({len(g)} runs)")
    lines += ["", "## Label-permutation control", "",
              "| feature set | seed | accuracy |", "| --- | --- | --- |"]
    for _, row in ctrl_df.iterrows():
        lines.append(f"| {row.feature_set} | {row.seed} | {row.accuracy:.3f} |")
    lines += ["", f"Control mean accuracy: {ctrl_df['accuracy'].mean():.3f}. "
              "Above ~0.52 would mean the pipeline leaks; it should sit on the coin flip."]

    (ROOT / "results" / "sensitivity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(pivot.round(3).to_string())
    print(ctrl_df.round(3).to_string(index=False))
    print("wrote results/sensitivity.md and .csv")


if __name__ == "__main__":
    main()