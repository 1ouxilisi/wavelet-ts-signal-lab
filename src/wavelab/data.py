"""Load a price series and turn it into log returns.

The CSV is the FRED export of the S&P 500 daily index (``fredgraph.csv?id=SP500``),
which ships with the repo so every number in the README can be reproduced offline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Series:
    """A price series with the return array aligned to it.

    ``log_ret[i]`` is the log return from ``dates[i]`` to ``dates[i + 1]``, so
    ``len(log_ret) == len(close) - 1``. Keeping this alignment explicit is what
    makes the no-lookahead test in ``tests/test_no_lookahead.py`` meaningful.
    """

    dates: pd.DatetimeIndex
    close: np.ndarray
    log_ret: np.ndarray

    def __post_init__(self) -> None:
        if len(self.log_ret) != len(self.close) - 1:
            raise ValueError("log_ret must have exactly len(close) - 1 entries")
        if len(self.dates) != len(self.close):
            raise ValueError("dates and close must be the same length")


def load_fred_csv(path: str | Path) -> Series:
    """Read a two-column FRED CSV (``observation_date``, value) into a Series."""
    path = Path(path)
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    if df.shape[1] < 2:
        raise ValueError(f"{path} does not look like a two-column FRED export")

    date_col, value_col = df.columns[0], df.columns[1]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna().sort_values(date_col)

    close = df[value_col].to_numpy(dtype=float)
    if np.any(close <= 0):
        raise ValueError("price series contains non-positive values")
    dates = pd.DatetimeIndex(df[date_col])
    log_ret = np.diff(np.log(close))
    return Series(dates=dates, close=close, log_ret=log_ret)