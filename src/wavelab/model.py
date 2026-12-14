"""Walk-forward evaluation with a purge gap, so the test window never sees a
training label that overlaps it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class WalkForwardConfig:
    """Rolling-origin split.

    ``train_size``  number of decision rows used to fit
    ``test_size``   rows predicted before refitting
    ``purge``       rows dropped between train and test. With a 1-step label the
                    natural value is 1; it matters once the label horizon grows.
    ``min_train``   refuse to emit predictions before this much history exists
    """

    train_size: int = 750
    test_size: int = 21
    purge: int = 1
    min_train: int = 250


def default_model() -> object:
    """Small, interpretable, and cheap to refit hundreds of times.

    Regularised logistic regression on standardised features. No tuning on the
    test window: C is fixed, class weights are balanced, and the pipeline is
    rebuilt from scratch inside every fold.
    """
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced",
                           solver="lbfgs", random_state=0),
    )


def walk_forward_predict(
    X: np.ndarray,
    y: np.ndarray,
    cfg: WalkForwardConfig | None = None,
    model_factory: Callable[[], object] = default_model,
) -> np.ndarray:
    """Out-of-sample probabilities aligned to ``X``; ``nan`` where not traded.

    For each fold the model is fit on ``[start - train_size, start - purge)`` and
    applied to ``[start, start + test_size)``. Nothing in the test block is used
    for fitting, scaling, or feature construction.
    """
    cfg = cfg or WalkForwardConfig()
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    n = len(X)

    preds = np.full(n, np.nan)
    start = max(cfg.train_size, cfg.min_train)
    while start < n:
        train_lo = start - cfg.train_size
        train_hi = start - cfg.purge
        if train_hi - train_lo < cfg.min_train:
            break

        model = model_factory()
        model.fit(X[train_lo:train_hi], y[train_lo:train_hi])
        test_hi = min(start + cfg.test_size, n)
        preds[start:test_hi] = model.predict_proba(X[start:test_hi])[:, 1]
        start = test_hi

    return preds