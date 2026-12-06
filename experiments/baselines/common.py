"""Shared pieces of the Monte Carlo estimators: the batch size of their utility calls and the query counter."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

BATCH = 4096      # coalitions per utility call in the estimators that sample in batches


class CountingUtility:
    """Wraps a batched utility and records the number of evaluations and the time spent in them."""

    def __init__(self, utility: Callable[[np.ndarray], np.ndarray]):
        self.utility, self.n_queries, self.seconds = utility, 0, 0.0

    def __call__(self, coalitions: np.ndarray) -> np.ndarray:
        coalitions = np.atleast_2d(np.asarray(coalitions, dtype=bool))   # shapiq may pass one coalition as a vector
        start = time.perf_counter()
        out = self.utility(coalitions)
        self.seconds += time.perf_counter() - start
        self.n_queries += len(coalitions)
        return out
