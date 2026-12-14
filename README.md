# wavelet-ts-signal-lab

A reproducible study of a **real daily equity index** using multi-resolution (wavelet)
analysis and a walk-forward time-series model. Built to show the full loop end to end:
decomposition, denoising and reconstruction, feature engineering, labelling, purged
out-of-sample validation, a feature ablation, a leakage control, and a parameter sweep
- with the results reported as they came out, including the parts that are unflattering.

Data: S&P 500 daily index (FRED `SP500`), 2016-12-12 to 2026-12-11, 2,514 bars, shipped
in `data/SP500.csv` so the numbers reproduce offline.

## What it does

| stage | implementation |
| --- | --- |
| Multi-level DWT | `sym8`, 4 levels, on log price and on returns (`src/wavelab/decompose.py`) |
| Scale energy | per-band energy shares, orthonormal transform so shares sum to 1 |
| CWT | log-spaced scales, power scalogram (`results/figures/scalogram.png`) |
| Denoising | Donoho-Johnstone universal threshold per detail band + IDWT reconstruction (`src/wavelab/denoise.py`) |
| Features | 6 price features + 6 wavelet features per trailing 256-bar window, no lookahead |
| Labels | next-bar direction; next-bar and 5-bar realised-volatility state |
| Model | regularised logistic regression, refit every 21 bars, 750-bar rolling window, 1-bar purge |
| Evaluation | walk-forward accuracy with a binomial test, beta-adjusted timing alpha, OOS AUC |
| Controls | feature ablation, label-permutation control, 6-config sensitivity sweep |
| Tests | 11 pytest cases, including explicit no-lookahead assertions |

## Results

Denoising the log price: threshold 0.01672, 15.3% of detail coefficients kept, and a
**2.09x reduction in the noise of the first differences** while the trend stays in the
approximation band. Energy of the return series sits where you would expect for daily
data: 58.3% in the finest detail band D1, 20.3% D2, 10.1% D3, 5.3% D4, 6.0% in the trend.

Direction, 1,507 out-of-sample bars (2020-12-09 to 2026-12-09), 2 bps per side:

| feature set | accuracy | CAGR | Sharpe | maxDD | exposure | timing alpha | t-stat |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wavelet | 0.510 (p=0.24) | 9.52% | 0.88 | -16.2% | 47% | +4.56%/yr | +1.35 |
| baseline | 0.518 (p=0.09) | 8.09% | 0.77 | -17.7% | 55% | +2.40%/yr | +0.69 |
| buy & hold | - | 10.04% | 0.66 | - | 100% | - | - |

Volatility state, same features and folds:

| target | wavelet AUC | baseline AUC |
| --- | --- | --- |
| next bar above trailing median | 0.588 | 0.591 |
| 5-bar realised vol above trailing median | **0.663** | 0.662 |

**The honest reading.** Daily direction on a single index is a coin flip here
(p = 0.24), and the headline Sharpe is mostly index drift that any long-biased overlay
inherits - which is why the alpha decomposition is reported next to it. Volatility is
genuinely forecastable (AUC 0.663 at a 5-bar horizon) while direction is not. And the
wavelet feature block is **largely redundant** with plain volatility features on this
single-asset daily problem: 0.662 to 0.663 is not a win. What the decomposition does
buy, and the baseline cannot express at all, is the denoising/IDWT step and the
scale-local view of where variance lives.

Shuffling the labels and rerunning the identical pipeline collapses it to accuracy
0.506 and AUC 0.501, so the numbers above are not an artefact of leakage.

## Quickstart

```bash
pip install -r requirements.txt

PYTHONPATH=src python scripts/run_demo.py        # report, metrics.json, 4 figures (~15 s)
PYTHONPATH=src python scripts/sensitivity.py     # sweep + permutation control (~10 s)
PYTHONPATH=src python -m pytest tests -q         # 11 tests
```

Everything is deterministic: fixed seeds, fixed split, no random search.

## Layout

```
src/wavelab/
  data.py        FRED CSV -> Series (close, log returns, explicit alignment)
  decompose.py   DWT / energy shares / CWT scalogram
  denoise.py     universal threshold, sigma estimation, IDWT reconstruction
  features.py    price features, wavelet features, labels, no-lookahead matrix builder
  model.py       walk-forward config and purged rolling-origin runner
  backtest.py    long/flat engine, costs, metrics, timing-alpha decomposition
scripts/
  run_demo.py    end-to-end study -> results/report.md + figures
  sensitivity.py parameter sweep + label-permutation control
tests/           11 cases: reconstruction, energy, denoising, leakage, costs
data/SP500.csv   FRED export (2,610 rows, 96 holiday placeholders dropped -> 2,514 bars)
results/         report.md, metrics.json, sensitivity.md, sensitivity.csv, figures/
```

## Design decisions worth flagging

* **No lookahead, enforced by a test.** `tests/test_core.py::test_feature_row_ignores_the_future`
  builds the feature matrix on the full series and on a truncated series, then asserts
  the row for time `t` is bit-identical. A comment would not have been enough.
* **Purge gap.** `WalkForwardConfig.purge` drops rows between train and test so a
  multi-bar label cannot overlap the training block. It is 1 here because the label
  horizon is 1; the parameter exists so that it is not silently wrong when the horizon
  grows.
* **Hysteresis, not a threshold.** Positions flip at 0.45/0.55 instead of 0.50, which
  cuts turnover (76 trades over 1,507 bars) and keeps the cost model honest at 2 bps
  per side.
* **Accuracy and timing alpha lead; Sharpe does not.** On a rising index a long-biased
  overlay earns a Sharpe whether or not it can forecast anything. The permutation
  control demonstrates exactly that, so the report is built around the metrics that
  leakage or skill would actually move.

## Data note

`data/SP500.csv` is the FRED export of the S&P 500 daily index, retrieved with
`https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500`. FRED writes `.` for market
holidays; those 96 rows are dropped on load, leaving 2,514 trading bars. Re-downloading
later will extend the series and change the last decimal of every number here.

## Limitations and next steps

One asset, one decade, one model family, no cross-sectional or macro inputs, no
execution model beyond flat per-side cost, long/flat only. The natural next iteration is
a volatility-targeted position sizer (scale exposure by forecast vol state) rather than
more direction features, then a multi-asset panel where cross-sectional information
gives a model something a single trending index cannot - and where a scale-local
descriptor has a fair chance to beat a window-averaged one.