"""Continuous-contract stitching and session handling."""

import numpy as np
import pandas as pd
import pytest

from wavelab.futures import Segment, filter_sessions, stitch_continuous, to_bars


def _two_contracts(gap=1.02):
    d1 = pd.date_range("2026-01-01 09:30", periods=50, freq="5min")
    d2 = pd.date_range("2026-01-01 13:40", periods=50, freq="5min")
    p1 = np.linspace(100, 105, 50)
    p2 = p1[-1] * gap + np.linspace(0, 1, 50)      # a 2% delivery spread at the roll
    return [Segment(d1, p1), Segment(d2, p2)]


def test_ratio_adjustment_removes_the_roll_jump():
    segs = _two_contracts()
    c = stitch_continuous(segs, method="ratio")
    b = len(segs[0].close)
    jump = np.log(c.close[b] / c.close[b - 1])
    assert abs(jump) < 1e-12
    # the latest contract keeps its traded prices
    assert c.close[-1] == pytest.approx(segs[-1].close[-1])
    assert len(c.rolls) == 1


def test_difference_adjustment_removes_the_roll_jump():
    segs = _two_contracts()
    c = stitch_continuous(segs, method="difference")
    b = len(segs[0].close)
    assert abs(c.close[b] - c.close[b - 1]) < 1e-12


def test_unadjusted_leaves_the_artefact_in_place():
    segs = _two_contracts()
    c = stitch_continuous(segs, method="none")
    b = len(segs[0].close)
    assert abs(np.log(c.close[b] / c.close[b - 1])) > 0.01   # the 2% gap survives


def test_latest_prices_are_untouched_by_adjustment():
    segs = _two_contracts()
    for method in ("ratio", "difference"):
        c = stitch_continuous(segs, method=method)
        np.testing.assert_allclose(c.close[-50:], segs[-1].close)


def test_session_filter_keeps_regular_hours_only():
    idx = pd.date_range("2026-03-02 00:00", periods=24 * 12, freq="5min")
    mask = filter_sessions(idx, "09:30", "16:00")
    kept = idx[mask]
    assert kept.min().time() >= pd.Timestamp("2000-01-01 09:30").time()
    assert kept.max().time() <= pd.Timestamp("2000-01-01 16:00").time()
    assert 0 < mask.sum() < len(idx)


def test_to_bars_stamps_right_closed():
    idx = pd.date_range("2026-03-02 09:30", periods=10, freq="1min")
    price = np.arange(10, dtype=float)
    bars = to_bars(idx, price, rule="5min")
    # 09:30 lands in its own bar, 09:31-09:35 in the 09:35 bar, 09:36-09:39 in 09:40
    assert len(bars) == 3
    assert bars.iloc[1] == 5.0          # last price in (09:30, 09:35]
    assert str(bars.index[1].time()) == "09:35:00"