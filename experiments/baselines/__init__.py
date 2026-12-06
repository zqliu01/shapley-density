"""Monte Carlo estimators of the finite-sample Shapley value, each given a budget of utility evaluations.

  permutation        permutation sampling (Castro et al., 2009);
  stratified_svarm   Stratified SVARM (Kolpaczki et al., 2024);
  ofa                OFA (Li and Yu, 2024);
  regression_msr     regression-adjusted maximum sample reuse (Witter et al., 2025);
  ease_fo            EASE-FO (Liu et al., 2026).

Each estimator is one module with one function of the same name, f(utility, n, budget, seed), where `utility` maps a
boolean matrix of coalitions (one per row) to their worths. `run_estimator` calls one of them and returns the
estimate on the scale of the Shapley density, n * phi_hat_i, with the number of evaluations made and the time spent.
"""

from __future__ import annotations

import importlib
import time
from collections.abc import Callable

import numpy as np

from .common import CountingUtility

METHODS = ("permutation", "stratified_svarm", "ofa", "regression_msr", "ease_fo")


def run_estimator(name: str, utility: Callable[[np.ndarray], np.ndarray], n: int, budget: int, seed: int) -> dict:
    """Runs one estimator with `budget` utility evaluations. Stratified SVARM needs a minimum budget for its
    warm-up and returns NaN below it."""
    if name not in METHODS:
        raise ValueError(f"unknown estimator {name!r}")
    estimator = getattr(importlib.import_module(f".{name}", __name__), name)   # imported before the clock starts
    game = CountingUtility(utility)
    start = time.perf_counter()
    out = estimator(game, n, budget, seed)
    total = time.perf_counter() - start
    if name == "stratified_svarm":
        out = np.full(n, np.nan) if out is None else out[0]
    return {"estimate": n * out, "queries": game.n_queries, "utility_seconds": game.seconds, "seconds": total}
