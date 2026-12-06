"""Regression-adjusted maximum sample reuse (Witter, Liu and Musco, 2025), in the implementation of shapiq, whose
regression model is a gradient-boosted tree ensemble (XGBoost)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import shapiq
import xgboost  # noqa: F401  (loaded here, so that its import is not counted in the time of the first estimate)


def regression_msr(utility: Callable[[np.ndarray], np.ndarray], n: int, budget: int, seed: int) -> np.ndarray:
    values = shapiq.RegressionMSR(n, index="SV", random_state=seed).approximate(budget=budget, game=utility)
    return np.array([values[(i,)] for i in range(n)])
