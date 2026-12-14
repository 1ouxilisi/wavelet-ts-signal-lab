"""Wavelet time-series lab.

A small, reproducible work sample: multi-resolution decomposition of a real
daily equity index, denoising with inverse DWT, wavelet-derived features, and a
walk-forward (purged) out-of-sample evaluation against a non-wavelet baseline.

Everything here is deliberately dependency-light: numpy, pandas, PyWavelets,
scikit-learn, matplotlib.
"""

from .data import Series, load_fred_csv
from .decompose import cwt_scalogram, dwt_coeffs, dwt_energy_shares, idwt_roundtrip
from .denoise import universal_threshold, denoise_dwt
from .features import (BASELINE_NAMES, FEATURE_NAMES, build_matrix,
                       price_features, volatility_labels, wave_features)
from .model import WalkForwardConfig, default_model, walk_forward_predict
from .futures import ContinuousSeries, Segment, filter_sessions, stitch_continuous, to_bars
from .labels import (TripleBarrierConfig, meta_labels, rolling_sigma,
                     triple_barrier_labels, wavelet_trend)
from .backtest import run_backtest, summarize, timing_alpha

__all__ = [
    "Series",
    "load_fred_csv",
    "dwt_coeffs",
    "dwt_energy_shares",
    "cwt_scalogram",
    "idwt_roundtrip",
    "universal_threshold",
    "denoise_dwt",
    "FEATURE_NAMES",
    "BASELINE_NAMES",
    "build_matrix",
    "volatility_labels",
    "price_features",
    "wave_features",
    "WalkForwardConfig",
    "walk_forward_predict",
    "default_model",
    "run_backtest",
    "summarize",
    "timing_alpha",
    "TripleBarrierConfig",
    "triple_barrier_labels",
    "meta_labels",
    "rolling_sigma",
    "wavelet_trend",
    "Segment",
    "ContinuousSeries",
    "stitch_continuous",
    "filter_sessions",
    "to_bars",
]

__version__ = "1.0.0"