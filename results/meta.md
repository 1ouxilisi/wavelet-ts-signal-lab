# Triple-barrier labeling and meta-labeling

Primary signal: sign of the low-pass wavelet slope (approximation-only reconstruction of
a 256-bar trailing window, sym8 level 4), which is causal by construction.
Labels: 2-sigma profit barrier, 2-sigma stop, 20-bar
vertical cap, sigma from a 50-bar trailing window. Events every 5 bars.

| quantity | value |
| --- | --- |
| events | 448 |
| label mix (+1 / 0 / -1) | 249 / 23 / 176 |
| mean hold (bars) | 7.1 |
| primary precision (all events) | 0.507 |
| meta model OOS AUC (gradient boosting) | 0.550 |
| meta model OOS AUC (logistic baseline) | 0.526 |
| OOS events | 248 |

Walk-forward: 200 events train, 20 test, purge 4 events
(= the 20-bar label horizon at 5-bar spacing).

| threshold | coverage | precision | bps / taken event | n |
| --- | --- | --- | --- | --- |
| 0.50 | 47% | 0.543 | +13.8 | 116 |
| 0.55 | 39% | 0.526 | +3.7 | 97 |
| 0.60 | 36% | 0.528 | +9.1 | 89 |
| 0.65 | 29% | 0.507 | +2.5 | 73 |

Filtered portfolio: CAGR -0.26%, Sharpe 0.03
vs always-take-primary CAGR -7.78%.

Read this as a framework demonstration rather than an alpha claim: the secondary model is
a shallow gradient-boosted tree ensemble on twelve features, the sample is one asset, and
the primary signal barely beats a coin flip on it. What it does
show is the part the brief asks for - a primary signal, a secondary filter, barrier
labels with a volatility-scaled horizon, and a purge that matches the label horizon
instead of a convenient fixed number.
