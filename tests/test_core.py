"""The claim this repo makes is 'no lookahead'. These tests enforce it."""

import numpy as np
import pytest

from wavelab import build_matrix, cwt_scalogram, denoise_dwt, dwt_coeffs, dwt_energy_shares


def _synthetic(n=600, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 0.01, n)


def test_reconstruction_is_lossless():
    x = _synthetic(256)
    approx, details = dwt_coeffs(x, wavelet="sym8", level=4)
    import pywt
    rec = pywt.waverec([approx] + details, "sym8", mode="symmetric")
    np.testing.assert_allclose(rec[: x.size], x, atol=1e-10)


def test_energy_shares_sum_to_one():
    e = dwt_energy_shares(_synthetic(), wavelet="sym8", level=4)
    total = e["approx_share"] + sum(e["detail_shares"])
    assert total == pytest.approx(1.0, abs=1e-9)
    assert len(e["detail_shares"]) == 4


def test_denoise_suppresses_most_detail_coefficients():
    rng = np.random.default_rng(1)
    t = np.arange(512)
    clean = 0.01 * np.sin(2 * np.pi * t / 128) + 0.02 * t / 512   # sparse in wavelet space
    noisy = clean + rng.normal(0, 0.01, 512)
    den = denoise_dwt(noisy, level=4)
    assert 0.0 < den.kept_fraction < 0.9
    # denoised series should sit closer to the truth than the noisy input
    assert np.std(den.denoised - clean) < np.std(noisy - clean)


def test_feature_row_ignores_the_future():
    """Row t must be identical whether or not data after t exists."""
    r = _synthetic()
    X_full, y_full, idx_full = build_matrix(r, window=64, kind="wavelet", level=2)
    X_cut, y_cut, idx_cut = build_matrix(r[:400], window=64, kind="wavelet", level=2)

    t = 300
    i_full = int(np.where(idx_full == t)[0][0])
    i_cut = int(np.where(idx_cut == t)[0][0])
    np.testing.assert_allclose(X_full[i_full], X_cut[i_cut], atol=0)

    # and the label really is the next bar, not the current one
    assert y_full[i_full] == int(r[t + 1] > 0)


def test_labels_are_forward_looking_only():
    r = np.zeros(200)
    r[100] = 0.05          # a single up bar
    r[101] = -0.05         # followed by a down bar
    X, y, idx = build_matrix(r, window=32, kind="baseline")
    row = int(np.where(idx == 99)[0][0])
    assert y[row] == 1     # decision at 99 predicts the up bar at 100
    row = int(np.where(idx == 100)[0][0])
    assert y[row] == 0     # decision at 100 predicts the down bar at 101


def test_cwt_scalogram_shape():
    power, scales, freqs = cwt_scalogram(_synthetic(256), num_scales=16)
    assert power.shape == (16, 256)
    assert scales[0] < scales[-1]