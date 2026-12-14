"""Triple-barrier labeling and meta-labeling.

The barriers are set from a volatility estimate that only uses data up to the event
bar, the vertical barrier caps the holding period, and the first touch wins. With a
label horizon of ``max_hold`` bars, any walk-forward split must purge at least that
many rows - ``WalkForwardConfig.purge`` is set from the same constant in the demo.

Only closes are available in this dataset, so touches are detected on closes. The
labelling function takes an optional high/low pair for callers that have intrabar
data; the barrier logic is identical.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TripleBarrierConfig:
    pt_mult: float = 2.0      # profit-taking barrier, in units of sigma
    sl_mult: float = 2.0      # stop-loss barrier, in units of sigma
    vol_window: int = 50      # trailing window for the sigma estimate
    max_hold: int = 20        # vertical barrier, in bars


def rolling_sigma(log_ret: np.ndarray, window: int) -> np.ndarray:
    """Trailing standard deviation of returns, aligned to the event bar.

    Element ``t`` uses ``r[t-window+1 .. t]`` only, so it is safe to use as a
    barrier width at time ``t``.
    """
    s = pd.Series(log_ret)
    return s.rolling(window, min_periods=max(2, min(window, 10))).std(ddof=1).to_numpy()


def triple_barrier_labels(
    close: np.ndarray,
    log_ret: np.ndarray,
    events: np.ndarray | None = None,
    cfg: TripleBarrierConfig | None = None,
    high: np.ndarray | None = None,
    low: np.ndarray | None = None,
) -> pd.DataFrame:
    """Label each event bar by the first barrier it touches.

    Returns one row per event with ``t``, ``t1`` (exit bar), ``label`` in
    ``{-1, 0, +1}`` (0 = vertical barrier), ``ret`` (log return from ``t`` to
    ``t1``), ``hold`` (bars held), ``sigma`` and the barrier levels.
    """
    cfg = cfg or TripleBarrierConfig()
    close = np.asarray(close, dtype=float)
    sigma = rolling_sigma(np.asarray(log_ret, dtype=float), cfg.vol_window)
    n = len(close)
    if events is None:
        events = np.arange(cfg.vol_window, n - 1)

    rows = []
    for t in events:
        t = int(t)
        s = sigma[t]
        if not np.isfinite(s) or s <= 0:
            continue
        upper = close[t] * np.exp(cfg.pt_mult * s)
        lower = close[t] * np.exp(-cfg.sl_mult * s)
        end = min(t + cfg.max_hold, n - 1)

        label, t1 = 0, end
        for j in range(t + 1, end + 1):
            hi = high[j] if high is not None else close[j]
            lo = low[j] if low is not None else close[j]
            if hi >= upper:
                label, t1 = 1, j
                break
            if lo <= lower:
                label, t1 = -1, j
                break

        rows.append({
            "t": t, "t1": t1, "label": label,
            "ret": float(np.log(close[t1] / close[t])),
            "hold": t1 - t, "sigma": float(s),
            "upper": float(upper), "lower": float(lower),
        })

    return pd.DataFrame(rows)


def meta_labels(events: pd.DataFrame, sides: np.ndarray) -> np.ndarray:
    """1 when the primary side agreed with the realised return, else 0.

    This is the standard meta-labeling target: the primary model decides direction,
    the secondary model decides whether to act on it and how large to size.
    """
    sides = np.asarray(sides, dtype=float)
    if len(sides) != len(events):
        raise ValueError("one side per event is required")
    signed = sides * events["ret"].to_numpy()
    return (signed > 0).astype(int)


def wavelet_trend(log_price: np.ndarray, t: int, window: int = 256,
                  wavelet: str = "sym8", level: int = 4, slope_bars: int = 10) -> float:
    """Slope of the low-pass (approximation-only) reconstruction at bar ``t``.

    The decomposition runs on the trailing window only and the detail bands are
    zeroed before the inverse transform, so the result is causal by construction -
    a global DWT would bleed the next few bars into the current coefficient and
    quietly leak the future into the primary signal.
    """
    import pywt

    lo = max(0, t - window + 1)
    w = np.asarray(log_price[lo: t + 1], dtype=float)
    if len(w) < 32:
        return 0.0
    parts = pywt.wavedec(w, wavelet, mode="symmetric", level=level)
    zeros = [np.zeros_like(p) for p in parts[1:]]
    trend = pywt.waverec([parts[0]] + zeros, wavelet, mode="symmetric")[: len(w)]
    k = min(slope_bars, len(trend) - 1)
    return float(trend[-1] - trend[-1 - k])