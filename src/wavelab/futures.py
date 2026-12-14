"""Futures plumbing: continuous contracts and session filters.

A futures series is a chain of individual contracts, and the naive concatenation of
their closes has a jump at every roll that is not a market move - it is the spread
between expiring and next-month delivery. Models trained on the unadjusted series learn
that artefact, which is why the roll adjustment has to happen before feature
construction.

Two standard adjustments are implemented:

* ``ratio``       - multiply earlier prices by ``new / old`` at the roll; preserves
                    proportional returns, the usual choice for return-based models.
* ``difference``  - subtract ``new - old`` from earlier prices; preserves absolute
                    moves, the usual choice for spread or price-level models.

Neither is "correct" in the abstract; the repo exposes both and the test asserts that
the chosen one removes the roll jump exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Segment:
    """One contract's own history, in chronological order of contracts."""

    dates: pd.DatetimeIndex
    close: np.ndarray

    def __post_init__(self) -> None:
        if len(self.dates) != len(self.close):
            raise ValueError("dates and close must be the same length")
        if len(self.dates) == 0:
            raise ValueError("empty segment")


@dataclass
class ContinuousSeries:
    dates: pd.DatetimeIndex
    close: np.ndarray
    rolls: list[pd.Timestamp] = field(default_factory=list)
    method: str = "ratio"


def stitch_continuous(segments: list[Segment], method: str = "ratio") -> ContinuousSeries:
    """Concatenate contracts into one back-adjusted series.

    Each segment ends on its roll date and the next segment starts on the following
    bar. Adjustment is applied to everything *before* a roll, so the most recent
    contract keeps its actual traded prices - the usual convention, because live
    orders are priced off the front contract.
    """
    if not segments:
        raise ValueError("need at least one segment")
    if method not in {"ratio", "difference", "none"}:
        raise ValueError("method must be 'ratio', 'difference' or 'none'")

    dates = pd.DatetimeIndex(np.concatenate([s.dates.to_numpy() for s in segments]))
    close = np.concatenate([np.asarray(s.close, dtype=float) for s in segments])

    boundaries = np.cumsum([len(s.close) for s in segments])[:-1]
    rolls = []
    for b in reversed(boundaries):          # adjust from the latest roll backwards
        b = int(b)
        old_px, new_px = close[b - 1], close[b]
        if old_px <= 0 or new_px <= 0:
            raise ValueError("non-positive price while adjusting a roll")
        rolls.append(dates[b])
        if method == "ratio":
            close[:b] *= new_px / old_px
        elif method == "difference":
            close[:b] += new_px - old_px

    return ContinuousSeries(dates=dates, close=close,
                            rolls=sorted(rolls), method=method)


def filter_sessions(index: pd.DatetimeIndex, start: str = "09:30",
                    end: str = "16:00") -> np.ndarray:
    """Boolean mask for regular trading hours, on the index's own clock.

    A 24-hour futures series carries an Asian and a European session that a US
    session model should not see; filtering on the exchange-local timestamps keeps
    the bars comparable across contracts.
    """
    t = index.time
    lo = pd.Timestamp(f"2000-01-01 {start}").time()
    hi = pd.Timestamp(f"2000-01-01 {end}").time()
    if lo <= hi:
        return np.array([(lo <= x <= hi) for x in t], dtype=bool)
    return np.array([(x >= lo) or (x <= hi) for x in t], dtype=bool)


def to_bars(timestamps: pd.DatetimeIndex, price: np.ndarray, rule: str = "5min",
            how: str = "last") -> pd.Series:
    """Aggregate irregular ticks or 1-minute bars into regular bars.

    ``label='right', closed='right'`` makes the bar stamped 09:35 contain
    (09:30, 09:35], which is how execution systems usually stamp them.
    """
    s = pd.Series(np.asarray(price, dtype=float), index=pd.DatetimeIndex(timestamps))
    bars = s.resample(rule, label="right", closed="right").agg(how).dropna()
    return bars