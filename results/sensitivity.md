# Sensitivity and leakage control

S&P 500 daily, walk-forward with a 750-bar training window and a 1-bar purge.
Values are out-of-sample Sharpe, long/flat, 2 bps per side. Sharpe is shown for
completeness only - it is dominated by index drift, which is why the permutation
control at the bottom tests accuracy, the metric leakage would actually move.

| feature set | window | wavelet | entry 0.55 | entry 0.60 |
| --- | --- | --- | --- | --- |
| baseline | 128 | n/a | 0.65 | 0.74 |
| baseline | 256 | n/a | 0.77 | 0.30 |
| wavelet | 128 | db4 | 0.78 | 0.65 |
| wavelet | 128 | sym8 | 0.87 | 0.87 |
| wavelet | 256 | db4 | 0.97 | 0.56 |
| wavelet | 256 | sym8 | 0.88 | 0.45 |

Median Sharpe by feature set across the sweep:

* baseline: median 0.69, range 0.30 to 0.77 (4 runs)
* wavelet: median 0.82, range 0.45 to 0.97 (8 runs)

## Label-permutation control

| feature set | seed | accuracy |
| --- | --- | --- |
| wavelet | 0 | 0.498 |
| wavelet | 1 | 0.505 |
| wavelet | 2 | 0.510 |
| baseline | 0 | 0.500 |
| baseline | 1 | 0.504 |
| baseline | 2 | 0.501 |

Control mean accuracy: 0.503. Above ~0.52 would mean the pipeline leaks; it should sit on the coin flip.
