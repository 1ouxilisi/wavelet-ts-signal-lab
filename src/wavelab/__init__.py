"""Wavelet time-series lab.

A small, reproducible work sample: multi-resolution decomposition of a real
daily equity index, denoising with inverse DWT, wavelet-derived features, and a
walk-forward (purged) out-of-sample evaluation against a non-wavelet baseline.

Everything here is deliberately dependency-light: numpy, pandas, PyWavelets,
scikit-learn, matplotlib.
"""

from .data import Series, load_fred_csv
from .decompose import dwt_coeffs, dwt_energy_shares, cwt_scalogram
from .denoise import universal_threshold, denoise_dwt
from .features import FEATURE_NAMES, BASELINE_NAMES, build_matrix, volatility_labels
from .model import WalkForwardConfig, walk_forward_predict
from .backtest import run_backtest, summarize, timing_alpha

__all__ = [
    "Series",
    "load_fred_csv",
    "dwt_coeffs",
    "dwt_energy_shares",
    "cwt_scalogram",
    "universal_threshold",
    "denoise_dwt",
    "FEATURE_NAMES",
    "BASELINE_NAMES",
    "build_matrix",
    "volatility_labels",
    "WalkForwardConfig",
    "walk_forward_predict",
    "run_backtest",
    "summarize",
    "timing_alpha",
]

__version__ = "1.0.0"