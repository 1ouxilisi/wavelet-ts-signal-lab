"""Feature construction with an explicit information boundary.

Every feature row for decision time ``t`` is built from ``r[t - window + 1 : t + 1]``
only - the returns that are already observable at the close of ``t``. The label
is the sign of ``r[t + 1]``. ``tests/test_no_lookahead.py`` asserts that changing
data after ``t`` cannot change the row for ``t``, so the boundary is enforced, not
merely intended.
"""

from __future__ import annotations

import numpy as np

from .decompose import dwt_energy_shares

PRICE_FEATURE_NAMES = ["mom1", "mom5", "mom20", "log_vol", "skew", "kurt"]
WAVE_FEATURE_NAMES = [
    "d1_share", "d2_share", "d3_share", "d4_share", "approx_share", "log_d4_d1",
]
BASELINE_NAMES = list(PRICE_FEATURE_NAMES)
FEATURE_NAMES = PRICE_FEATURE_NAMES + WAVE_FEATURE_NAMES

EPS = 1e-12


def price_features(window: np.ndarray) -> list[float]:
    """Scale-free momentum / volatility / shape descriptors of a return window."""
    w = np.asarray(window, dtype=float)
    vol = float(np.std(w, ddof=1)) + EPS
    mom = lambda k: float(np.mean(w[-k:])) / vol
    z = (w - np.mean(w)) / (np.std(w, ddof=1) + EPS)
    return [
        mom(1),
        mom(5),
        mom(20),
        float(np.log(vol + EPS)),
        float(np.mean(z ** 3)),
        float(np.mean(z ** 4) - 3.0),
    ]


def wave_features(window: np.ndarray, wavelet: str = "sym8", level: int = 4) -> list[float]:
    """Per-scale energy shares from a DWT of the trailing window.

    The idea a trader can act on: energy migrating from the coarse detail band
    (multi-week swings) toward the fine bands (daily noise) is a different regime
    from the reverse, even when the trailing mean return looks identical.
    """
    shares = dwt_energy_shares(window, wavelet=wavelet, level=level)
    d = shares["detail_shares"]                      # finest -> coarsest
    while len(d) < level:                            # guard short windows
        d = d + [0.0]
    d1, d4 = max(d[0], EPS), max(d[-1], EPS)
    return [
        *d[:level],
        shares["approx_share"],
        float(np.log(d4 / d1)),
    ]


def build_matrix(log_ret: np.ndarray, window: int = 256, kind: str = "wavelet",
                 wavelet: str = "sym8", level: int = 4):
    """Return ``(X, y, idx)`` for the given feature set.

    ``idx[i]`` is the decision index ``t`` into ``log_ret``: the row uses data up
    to and including ``r[t]`` and predicts the sign of ``r[t + 1]``.
    """
    r = np.asarray(log_ret, dtype=float)
    if window < 32:
        raise ValueError("window must be at least 32 observations")
    if kind not in {"wavelet", "baseline"}:
        raise ValueError("kind must be 'wavelet' or 'baseline'")

    # A short window cannot support a deep decomposition; clamp instead of failing
    # so that a sensitivity sweep over window lengths stays comparable in width.
    if kind == "wavelet":
        import pywt

        level = int(min(level, max(1, pywt.dwt_max_level(
            window, pywt.Wavelet(wavelet).dec_len))))

    rows: list[list[float]] = []
    labels: list[int] = []
    idx: list[int] = []

    first = window - 1
    last = r.size - 2  # need r[t + 1] to exist
    for t in range(first, last + 1):
        w = r[t - window + 1: t + 1]
        feats = price_features(w)
        if kind == "wavelet":
            feats = feats + wave_features(w, wavelet=wavelet, level=level)
        rows.append(feats)
        labels.append(1 if r[t + 1] > 0 else 0)
        idx.append(t)

    return np.asarray(rows, dtype=float), np.asarray(labels, dtype=int), np.asarray(idx, dtype=int)

def volatility_labels(log_ret: np.ndarray, idx: np.ndarray, lookback: int = 20) -> np.ndarray:
    """Binary label: is the next bar's |return| above the trailing median?

    Uses only data available at decision time ``t`` (returns up to ``t``) for the
    threshold, and ``r[t + 1]`` for the outcome. Volatility clustering is a much
    more forecastable target than direction, which is why it is reported next to
    the directional test.
    """
    r = np.asarray(log_ret, dtype=float)
    y = np.empty(len(idx), dtype=int)
    for i, t in enumerate(idx):
        hist = np.abs(r[t - lookback + 1: t + 1])
        y[i] = 1 if abs(r[t + 1]) > np.median(hist) else 0
    return y
