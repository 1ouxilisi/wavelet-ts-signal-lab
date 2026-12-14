"""Multi-resolution analysis: DWT, per-level energy shares, and a CWT scalogram."""

from __future__ import annotations

import numpy as np
import pywt


def dwt_coeffs(x: np.ndarray, wavelet: str = "sym8", level: int = 4,
               mode: str = "symmetric"):
    """Multi-level DWT of ``x`` via ``pywt.wavedec``.

    Returns ``(approx, details)`` where ``details[0]`` is the coarsest detail
    (level ``level``) and ``details[-1]`` the finest (level 1).
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("dwt_coeffs expects a 1-D array")

    max_level = pywt.dwt_max_level(x.size, pywt.Wavelet(wavelet).dec_len)
    if level > max_level:
        raise ValueError(f"level {level} too deep for signal of length {x.size} "
                         f"(max {max_level}) with {wavelet}")
    parts = pywt.wavedec(x, wavelet, mode=mode, level=level)
    return parts[0], parts[1:]


def dwt_energy_shares(x: np.ndarray, wavelet: str = "sym8", level: int = 4) -> dict:
    """Energy decomposition: how much of the signal's variance sits at each scale.

    Energy at a node is the sum of squared coefficients. ``pywt``'s orthogonal
    extension modes keep the transform orthonormal, so coefficient energy equals
    signal energy and the shares sum to 1 and are directly interpretable.
    """
    approx, details = dwt_coeffs(x, wavelet=wavelet, level=level)
    approx_energy = float(np.sum(approx ** 2))
    detail_energy_coarse_first = [float(np.sum(d ** 2)) for d in details]
    total = approx_energy + sum(detail_energy_coarse_first)
    if total <= 0:
        raise ValueError("zero-energy signal")

    detail_finest_first = list(reversed(detail_energy_coarse_first))
    return {
        "approx_energy": approx_energy,
        "detail_energy": detail_finest_first,          # finest (level 1) first
        "approx_share": approx_energy / total,
        "detail_shares": [e / total for e in detail_finest_first],
        "total_energy": total,
    }


def cwt_scalogram(x: np.ndarray, wavelet: str = "morl", num_scales: int = 32):
    """Continuous wavelet transform, for the time-frequency picture.

    Scales are log-spaced from 2 to a quarter of the sample, which keeps the
    cone of influence visible instead of hiding it under edge artefacts.
    """
    x = np.asarray(x, dtype=float)
    if x.size < 16:
        raise ValueError("need at least 16 samples for a scalogram")
    scales = np.logspace(np.log10(2.0), np.log10(max(4.0, x.size / 4)), num_scales)
    coeffs, freqs = pywt.cwt(x, scales, wavelet)
    power = np.abs(coeffs) ** 2
    return power, scales, freqs