"""Barrier labelling, round-trip integrity, and meta-label targets."""

import numpy as np
import pytest

from wavelab import (TripleBarrierConfig, idwt_roundtrip, meta_labels, rolling_sigma,
                     triple_barrier_labels)


def test_idwt_roundtrip_stays_below_tolerance():
    x = np.random.default_rng(0).normal(size=2514)
    for wavelet in ("sym8", "db4", "coif3"):
        rep = idwt_roundtrip(x, wavelet=wavelet, level=4)
        assert rep["max_abs_err"] < 1e-10
        assert rep["snr_db"] > 200


def test_barriers_use_only_information_up_to_the_event():
    close = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, 800)))
    log_ret = np.diff(np.log(close), prepend=np.nan)
    cfg = TripleBarrierConfig(2, 2, 50, 20)
    events = np.arange(100, 400, 5)

    full = triple_barrier_labels(close, log_ret, events=events, cfg=cfg)
    cut = triple_barrier_labels(close[:400], log_ret[:400], events=events, cfg=cfg)

    a = full[full.t <= 380].reset_index(drop=True)
    np.testing.assert_allclose(a["upper"], cut[cut.t <= 380]["upper"].reset_index(drop=True))
    np.testing.assert_allclose(a["sigma"], cut[cut.t <= 380]["sigma"].reset_index(drop=True))


def test_first_touch_wins():
    rng = np.random.default_rng(7)
    r = rng.normal(0.012, 0.003, 300)                 # strong up drift, 1-sigma barriers
    close = 100 * np.exp(np.concatenate([[0.0], np.cumsum(r)]))
    log_ret = np.concatenate([[np.nan], r])
    cfg = TripleBarrierConfig(pt_mult=1.0, sl_mult=5.0, vol_window=50, max_hold=5)
    out = triple_barrier_labels(close, log_ret, events=np.array([100]), cfg=cfg)
    assert len(out) == 1
    assert out.iloc[0]["label"] == 1
    assert int(out.iloc[0]["t1"]) == 101             # touched on the very next bar


def test_vertical_barrier_labels_zero():
    rng = np.random.default_rng(3)
    close = 100 * np.exp(np.cumsum(np.concatenate([[0.0], rng.normal(0, 0.0005, 59)])))
    log_ret = np.concatenate([[np.nan], np.diff(np.log(close))])
    cfg = TripleBarrierConfig(pt_mult=8.0, sl_mult=8.0, vol_window=20, max_hold=5)
    out = triple_barrier_labels(close, log_ret, events=np.array([30]), cfg=cfg)
    assert out.iloc[0]["label"] == 0
    assert int(out.iloc[0]["t1"]) == 35


def test_rolling_sigma_is_trailing():
    r = np.abs(np.random.default_rng(4).normal(0, 0.01, 100))
    r[80:] *= 10                       # a regime shift after bar 80
    s = rolling_sigma(r, 20)
    assert s[79] < s[95]               # the shift is visible only after it happens
    assert s[79] == pytest.approx(np.std(r[60:80], ddof=1))


def test_meta_label_follows_the_side():
    import pandas as pd

    ev = pd.DataFrame({"ret": [0.01, -0.01, 0.004, -0.004]})
    sides = np.array([1, 1, -1, -1])
    np.testing.assert_array_equal(meta_labels(ev, sides), [1, 0, 0, 1])