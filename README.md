# wavelet-ts-signal-lab

A reproducible study of a **real daily equity index** using multi-resolution wavelet
analysis and a walk-forward time-series model, built as a work sample for a quantitative
ML role on a futures trading system.

It covers the full loop: DWT/CWT decomposition, denoising and IDWT reconstruction with a
documented error tolerance, wavelet-derived features, triple-barrier labels with
meta-labeling, purged walk-forward validation, a feature ablation, a label-permutation
control, a parameter sweep, and an ONNX export checked against scikit-learn.

Data: S&P 500 daily index (FRED `SP500`), 2016-12-12 to 2026-12-11, 2,514 bars, shipped in
`data/SP500.csv` so every number reproduces offline.

**Companion artifact:** [Six-point review checklist](docs/REVIEW-CHECKLIST.md) — the order I
audit a trading system in, and what each check can actually prove.

## Mapped to a typical brief

| requirement | where it is implemented | evidence |
| --- | --- | --- |
| Multi-resolution decomposition, wavelet family and level selection | `src/wavelab/decompose.py` | sym8/db4/coif3 compared; level clamped to `dwt_max_level` |
| Denoising for model inputs | `src/wavelab/denoise.py` | universal threshold, 15.3% coefficients kept, 2.09x noise reduction |
| IDWT round-trip integrity and documented tolerance | `decompose.idwt_roundtrip`, `tests/test_labels.py` | max abs error 1.3e-13, SNR 292 dB, tolerance stated as 1e-10 |
| Triple Barrier labeling | `src/wavelab/labels.py` | 448 events, 2-sigma barriers, 20-bar vertical cap |
| Meta-labeling (primary + secondary) | `src/wavelab/labels.py`, `scripts/run_meta.py` | GBM secondary, AUC 0.550 vs 0.526 logistic |
| Purged / embargoed validation | `src/wavelab/model.py` | purge = label horizon (1 bar for the daily model, 4 events for the 20-bar barriers) |
| Guards against look-ahead and leakage | `tests/test_core.py`, permutation control | feature row at `t` bit-identical on truncated data; shuffled labels -> 0.506 accuracy |
| Walk-forward / out-of-sample testing | `model.walk_forward_predict` | 1,507 OOS bars, refit every 21 |
| Robustness across settings | `scripts/sensitivity.py` | 6 configs x 2 thresholds, median Sharpe 0.82 vs 0.69 |
| Model export for another runtime | `scripts/export_onnx.py` | ONNX, 12 features, max abs diff 8.5e-8 |
| Futures contracts, rolls, sessions | `src/wavelab/futures.py` | ratio/difference back-adjustment, roll jump removed to 1e-12, RTH filter, right-closed bars |
| Results communicated plainly | `results/*.md` | three short reports, including nulls |

## Results

**Direction, 1,507 out-of-sample bars (2020-12-09 to 2026-12-09), 2 bps per side:**

| feature set | accuracy | CAGR | Sharpe | maxDD | exposure | timing alpha | t-stat |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wavelet | 0.510 (p=0.24) | 9.52% | 0.88 | -16.2% | 47% | +4.56%/yr | +1.35 |
| baseline | 0.518 (p=0.09) | 8.09% | 0.77 | -17.7% | 55% | +2.40%/yr | +0.69 |
| buy & hold | - | 10.04% | 0.66 | - | 100% | - | - |

**Volatility state, same features and folds:** AUC 0.588 (next bar) and 0.663 (5-bar
realised vol) for the wavelet set; 0.591 and 0.662 for the baseline.

**Triple barrier + meta-labeling:** 448 events, labels 249 up / 23 vertical / 176 down,
mean hold 7.1 bars. The primary wavelet-slope signal hits 50.7%; the secondary model
reaches AUC 0.550 and, at a 0.50 cut, keeps 47% of events at 54.3% precision. Filtered
equity returns -0.26%/yr against -7.78%/yr for always taking the primary signal: the
filter removes bad trades but cannot manufacture edge the primary does not have.

**IDWT round-trip:** max absolute reconstruction error 1.3e-13 (sym8, level 6), SNR
292 dB, no padding samples - four orders of magnitude inside the 1e-10 tolerance claimed.

**ONNX export:** StandardScaler + logistic regression in one graph, 698 bytes, input
`float32[N, 12]`, output `P(next bar up)`; ONNX Runtime matches scikit-learn to 8.5e-8.

**The honest reading.** Daily direction on a single index is a coin flip here (p=0.24),
and the headline Sharpe is mostly index drift that any long-biased overlay inherits -
which is why the alpha decomposition is reported next to it. Volatility is forecastable
(AUC 0.663 at a 5-bar horizon) while direction is not. The wavelet feature block is
**largely redundant** with plain volatility features on this single-asset daily problem:
0.662 to 0.663 is not a win, and the repo says so. What the decomposition buys, and the
baseline cannot express at all, is the denoising/IDWT step and the scale-local view of
where variance lives.

Shuffling the labels and rerunning the identical pipeline collapses it to accuracy 0.506
and AUC 0.501, so the numbers above are not an artefact of leakage.

## Quickstart

```bash
pip install -r requirements.txt
make all          # tests, then four studies (~60 s total)
```

Or step by step:

```bash
PYTHONPATH=src python scripts/run_demo.py        # direction + volatility study
PYTHONPATH=src python scripts/run_meta.py        # triple barrier + meta-labeling
PYTHONPATH=src python scripts/sensitivity.py     # sweep + permutation control
PYTHONPATH=src python scripts/export_onnx.py     # ONNX export + verification
PYTHONPATH=src python -m pytest tests -q         # 23 tests
```

Everything is deterministic: fixed seeds, fixed splits, no random search.

## Layout

```
src/wavelab/
  data.py        FRED CSV -> Series (close, log returns, explicit alignment)
  decompose.py   DWT, energy shares, CWT scalogram, IDWT round-trip measurement
  denoise.py     universal threshold, sigma estimation, IDWT reconstruction
  features.py    price features, wavelet features, volatility labels, matrix builder
  labels.py      triple-barrier labelling, meta labels, causal wavelet trend
  futures.py     continuous-contract stitching, session filter, bar construction
  model.py       purged rolling-origin runner, default model
  backtest.py    long/flat engine, costs, metrics, timing-alpha decomposition
scripts/
  run_demo.py       direction + volatility study -> results/report.md
  run_meta.py       triple barrier + meta-labeling -> results/meta.md
  sensitivity.py    parameter sweep + label-permutation control
  export_onnx.py    ONNX export + parity check -> results/model_spec.md
  fetch_data.py     re-download the source series
tests/              23 cases: reconstruction, energy, denoising, leakage, barriers, rolls, costs
data/SP500.csv      FRED export (2,610 rows, 96 holiday placeholders dropped -> 2,514 bars)
models/             wavelet_direction.onnx (generated)
results/            three reports, metrics json, sensitivity csv, four figures
```

## Design decisions worth flagging

* **No lookahead, enforced by tests.** `test_feature_row_ignores_the_future` rebuilds the
  feature matrix on a truncated series and asserts the row for time `t` is bit-identical.
  `test_barriers_use_only_information_up_to_the_event` does the same for barrier widths. A
  comment would not have been enough.
* **Purge equals the label horizon, not a convenient number.** One bar for the daily
  model, four events (20 bars / 5-bar spacing) for the barrier labels. A fixed purge that
  is smaller than the horizon silently leaks.
* **The wavelet trend is causal by construction.** It is rebuilt from a trailing window
  per event; a global DWT would bleed the next few bars into the current coefficient
  through the filter support.
* **Hysteresis, not a threshold.** Positions flip at 0.45/0.55, which cuts turnover to 76
  trades over 1,507 bars at 2 bps per side.
* **Accuracy and timing alpha lead; Sharpe does not.** On a rising index a long-biased
  overlay earns a Sharpe whether or not it can forecast anything; the permutation control
  demonstrates exactly that.

## Data note

`data/SP500.csv` is the FRED export of the S&P 500 daily index, retrieved with
`https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500`. FRED writes `.` for market
holidays; those 96 rows are dropped on load, leaving 2,514 trading bars. Re-downloading
later will extend the series and change the last decimal of every number here.

The pipeline is asset-agnostic and `src/wavelab/futures.py` covers the futures-specific
plumbing: contracts are stitched with a ratio or difference back-adjustment (the test
asserts the roll jump is removed to 1e-12), regular trading hours are filtered on the
exchange clock, and ticks resample to right-closed bars. What it does not carry is a live
roll calendar or contract specifications - those come from the data vendor and would be
wired in at the loader.

## Limitations and next steps

One asset, one decade, one model family, no cross-sectional or macro inputs, no
execution model beyond flat per-side cost, long/flat only. The natural next iteration is a
volatility-targeted position sizer (scale exposure by forecast vol state) rather than more
direction features, then a multi-asset panel where cross-sectional information gives a
model something a single trending index cannot.