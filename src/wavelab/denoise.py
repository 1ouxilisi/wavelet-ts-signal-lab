"""Denoising by thresholding detail coefficients and reconstructing with the IDWT."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pywt


def universal_threshold(sigma: float, n: int) -> float:
    """Donoho-Johnstone universal threshold: sigma * sqrt(2 ln n)."""
    if sigma <= 0:
        return 0.0
    return float(sigma * np.sqrt(2.0 * np.log(max(n, 2))))


def estimate_sigma(details_finest: np.ndarray) -> float:
    """Robust noise scale from the finest detail band.

    ``sigma = median(|d1|) / 0.6745`` is the standard MSE-free estimator from
    Donoho & Johnstone; the finest band is dominated by noise, which is exactly
    what we want to measure.
    """
    d = np.asarray(details_finest, dtype=float)
    if d.size == 0:
        return 0.0
    return float(np.median(np.abs(d)) / 0.6745)


@dataclass(frozen=True)
class DenoiseResult:
    denoised: np.ndarray
    threshold: float
    sigma: float
    kept_fraction: float
    residual_std: float


def denoise_dwt(x: np.ndarray, wavelet: str = "sym8", level: int = 4,
                mode: str = "symmetric", shrink: str = "soft") -> DenoiseResult:
    """Threshold every detail band, then invert the transform.

    The approximation band is never touched: that is what preserves the trend.
    ``kept_fraction`` reports how many detail coefficients survived, which is a
    cheap way to see how aggressive the threshold was.
    """
    x = np.asarray(x, dtype=float)
    parts = pywt.wavedec(x, wavelet, mode=mode, level=level)
    approx, details_coarse_first = parts[0], parts[1:]

    sigma = estimate_sigma(details_coarse_first[-1])  # finest band is last
    thr = universal_threshold(sigma, x.size)

    kept = 0
    total = 0
    thresh_details = []
    for d in details_coarse_first:
        thresh_details.append(pywt.threshold(d, thr, mode=shrink))
        kept += int(np.count_nonzero(thresh_details[-1]))
        total += d.size

    denoised = pywt.waverec([approx] + thresh_details, wavelet, mode=mode)
    denoised = denoised[: x.size]  # waverec can pad by one sample

    return DenoiseResult(
        denoised=denoised,
        threshold=thr,
        sigma=sigma,
        kept_fraction=kept / max(total, 1),
        residual_std=float(np.std(x - denoised)),
    )