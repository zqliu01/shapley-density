"""Design constants of the simulation study. Every script of experiments/simulation reads them from here."""

from __future__ import annotations

import numpy as np

from ..baselines import METHODS  # noqa: F401  (the five Monte Carlo estimators)
from .wiener import Game, WienerSetting

# Model: d = 50, a rank-four signal and known noise variance.
DIMENSION = 50
SIGNAL_VARIANCES = (2.0, 1.0, 0.5, 0.2)
NOISE_VARIANCE = 0.2

# The two games, and the numerical settings of SHAPE for each: K Gauss-Legendre nodes for Algorithm 1, after its
# change of variable with the scale c, and N = 160 T steps for Algorithm 2.
GAMES = {"erm": Game("erm", lam=0.05), "flow": Game("flow", T=10.0)}
GAME_LABELS = {"erm": "PRM", "flow": "Gradient flow"}
SHAPE_KNOB = {"erm": 64, "flow": 1600}
SHAPE_SCALE = {"erm": 1.0, "flow": None}

# Runge-Kutta steps of the gradient flow fitted on a coalition, in the utility that the Monte Carlo estimators query.
RK4_STEPS = 200

# Accuracy study: Monte Carlo estimators of the finite-sample Shapley value with M = budget * n utility evaluations.
SAMPLE_SIZES = (400, 800, 1600, 3200)
REPLICATIONS = 10
BUDGETS = (5, 10, 20, 40, 80)
BAR_QUANTILES = (0.1, 0.9)             # the vertical bars of the error and runtime figure: quantiles over the samples

# High-budget reference for the finite-sample Shapley value: permutation sampling, split into chunks.
REFERENCE_PERMUTATIONS = 16000
REFERENCE_CHUNKS = 8
REFERENCE_SEED_TAG = 20261114

# Inference study: Wald intervals at fixed points, each given as (name, signal direction index or None, multiple of
# the standard deviation of the observations along that direction).
INFERENCE_REPLICATIONS = 1000
INFERENCE_CHUNK = 50
FIXED_POINTS = (("z1", None, 0.0), ("z2", 0, 1.0), ("z3", 3, 1.0))

# Illustration (the density map): d = 2 with a rank-one signal, and one sample of this size.
ILLUSTRATION = {"dimension": 2, "signal_variances": (1.0,), "n": 200, "rep": 0}

Z95 = 1.959963984540054


def setting(dimension: int = DIMENSION) -> WienerSetting:
    variances = SIGNAL_VARIANCES if dimension == DIMENSION else ILLUSTRATION["signal_variances"]
    return WienerSetting(dimension, variances, NOISE_VARIANCE)


def sample(st: WienerSetting, n: int, rep: int) -> np.ndarray:
    """Sample number `rep` of size n. Replication r of the inference study uses sample r, so the first ten samples
    of the inference study are those of the accuracy study."""
    return st.sample(n, np.random.default_rng([st.d, n, rep, 11]))


def fixed_points(st: WienerSetting) -> np.ndarray:
    Z = np.zeros((len(FIXED_POINTS), st.d))
    for k, (_, j, mult) in enumerate(FIXED_POINTS):
        if j is not None:
            Z[k] = mult * np.sqrt(st.ell[j]) * st.Q[:, j]
    return Z
