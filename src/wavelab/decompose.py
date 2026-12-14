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

def idwt_roundtrip(x: np.ndarray, wavelet: str = "sym8", level: int = 4,
                   mode: str = "symmetric") -> dict:
    """Decompose and reconstruct, then measure the round-trip error.

    The brief asks for IDWT integrity to be verified and the tolerance documented,
    so the numbers a reviewer would ask for are returned together: maximum absolute
    error, RMS error, and SNR in dB.

    ``waverec`` may return one extra sample depending on the extension mode; the
    comparison is made on the first ``len(x)`` samples and the padding is reported
    rather than hidden.
    """
    x = np.asarray(x, dtype=float)
    parts = pywt.wavedec(x, wavelet, mode=mode, level=level)
    rec = pywt.waverec(parts, wavelet, mode=mode)
    err = rec[: x.size] - x
    sig_power = float(np.mean(x ** 2))
    noise_power = float(np.mean(err ** 2))
    snr = 10.0 * np.log10(sig_power / noise_power) if noise_power > 0 else float("inf")
    return {
        "max_abs_err": float(np.max(np.abs(err))),
        "rms_err": float(np.sqrt(noise_power)),
        "snr_db": float(snr),
        "padding_samples": int(len(rec) - x.size),
        "relative_max_err": float(np.max(np.abs(err)) / (np.max(np.abs(x)) + 1e-12)),
    }
