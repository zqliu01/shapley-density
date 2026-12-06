"""Permutation sampling (Castro, Gomez and Tejada, 2009), in the implementation of shapiq."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import shapiq


def permutation(utility: Callable[[np.ndarray], np.ndarray], n: int, budget: int, seed: int) -> np.ndarray:
    values = shapiq.PermutationSamplingSV(n, random_state=seed).approximate(budget=budget, game=utility)
    return np.array([values[(i,)] for i in range(n)])
