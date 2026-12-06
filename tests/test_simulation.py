"""Checks of the simulation code on small instances.

The simulation runs the two algorithms of the package shapley_density on operations that are exact for the
signal-recovery games (`SpectralModel`). The first group of tests compares the result with direct matrix
implementations of Algorithms 1 and 2 of the paper, written from the definitions of the loss, the evaluation and
their derivatives. The remaining tests check the exact density, the
standard errors, the utility that the Monte Carlo estimators query, and the estimators themselves.
"""

from __future__ import annotations

import itertools
from math import comb

import numpy as np
import pytest
from scipy.optimize import root

from experiments.baselines import METHODS, ease_fo, run_estimator
from experiments.simulation import config as C
from experiments.simulation.run_reference import prefix_marginals
from experiments.simulation.wiener import Game, WienerSetting

ERM, FLOW = Game("erm", lam=0.05), Game("flow", T=10.0)


def small_setting() -> WienerSetting:
    return WienerSetting(4, (1.5, 0.6), 0.2, seed=1)


# ---------------------------------------------------------------- Algorithms 1 and 2 in matrix form
def grad_loss(z: np.ndarray, Theta: np.ndarray) -> np.ndarray:
    """Gradient in Theta of l(z, Theta) = z' Theta z / 2 - log det Theta / 2."""
    return 0.5 * (np.outer(z, z) - np.linalg.inv(Theta))


def grad_evaluation(st: WienerSetting, Theta: np.ndarray) -> np.ndarray:
    """Gradient in Theta of E = -[tr((I - A) Sigma_s (I - A)') + s2 ||A||_F^2] with A = I - s2 Theta."""
    A = np.eye(st.d) - st.s2 * Theta
    return -st.s2 ** 2 * (Theta @ st.Sigma_s + st.Sigma_s @ Theta) + 2 * st.s2 ** 2 * A


def algorithm1(st: WienerSetting, X: np.ndarray, lam: float, K: int) -> np.ndarray:
    n, d = X.shape
    M, Theta0 = X.T @ X / n, np.eye(d) / st.s2
    x, w = np.polynomial.legendre.leggauss(K)
    phi = np.zeros(n)
    Theta = Theta0
    for t, wk in zip((x + 1) / 2, w / 2):
        def stationarity(v, t=t):
            Th = v.reshape(d, d)
            Th = (Th + Th.T) / 2
            return (t * 0.5 * (M - np.linalg.inv(Th)) + lam * (Th - Theta0)).ravel()
        Theta = root(stationarity, Theta.ravel(), tol=1e-13).x.reshape(d, d)      # warm start at the previous node
        Theta = (Theta + Theta.T) / 2
        Ti = np.linalg.inv(Theta)
        hessian = t * 0.5 * np.kron(Ti, Ti) + lam * np.eye(d * d)                  # acts on vec(W): Ti W Ti / 2
        a = np.linalg.solve(hessian, grad_evaluation(st, Theta).ravel()).reshape(d, d)
        phi -= wk * np.array([np.sum(a * grad_loss(z, Theta)) for z in X])
    return phi


def algorithm2(st: WienerSetting, X: np.ndarray, T: float, N: int) -> np.ndarray:
    n, d = X.shape
    M, h = X.T @ X / n, T / N
    thetas = [np.eye(d) / st.s2]
    for _ in range(N):
        thetas.append(thetas[-1] - h * 0.5 * (M - np.linalg.inv(thetas[-1])))
    xi, phi = np.zeros((d, d)), np.zeros(n)
    for k in range(N - 1, -1, -1):
        Ti = np.linalg.inv(thetas[k + 1])
        xi = xi - h * 0.5 * Ti @ xi @ Ti + grad_evaluation(st, thetas[k + 1]) / (k + 1)
        phi -= h * np.array([np.sum(xi * grad_loss(z, thetas[k])) for z in X])
    return phi


def test_algorithm_1_on_the_exact_operations_matches_the_matrix_algorithm():
    st = small_setting()
    X = st.sample(30, np.random.default_rng(0))
    computed = st.evaluate(st.shape(X, ERM, 12), X)
    assert np.allclose(computed, algorithm1(st, X, ERM.lam, 12), rtol=1e-8, atol=1e-9)


def test_algorithm_2_on_the_exact_operations_matches_the_matrix_algorithm():
    st = small_setting()
    X = st.sample(30, np.random.default_rng(0))
    computed = st.evaluate(st.shape(X, FLOW, 300), X)
    assert np.allclose(computed, algorithm2(st, X, FLOW.T, 300), rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------- numerical error of the algorithms
@pytest.mark.parametrize("game, knob, tol", [(ERM, 64, 1e-9), (FLOW, 1600, 2e-2)])
def test_algorithms_approach_the_plug_in(game, knob, tol):
    st = C.setting()
    X = C.sample(st, 200, 0)
    exact = st.evaluate(st.shape_exact(X, game), X)
    computed = st.evaluate(st.shape(X, game, knob), X)
    assert np.max(np.abs(computed - exact)) < tol * np.std(exact)


def test_algorithm_2_error_is_of_order_h():
    st = C.setting()
    X = C.sample(st, 200, 0)
    exact = st.evaluate(st.shape_exact(X, FLOW), X)
    err = [np.max(np.abs(st.evaluate(st.shape(X, FLOW, N), X) - exact)) for N in (400, 800, 1600)]
    assert 1.8 < err[0] / err[1] < 2.2 and 1.8 < err[1] / err[2] < 2.2


# ---------------------------------------------------------------- the exact density
@pytest.mark.parametrize("game", [ERM, FLOW])
def test_exact_density_is_efficient_and_ignores_noise_directions(game):
    st = C.setting()
    c0, K = st.truth(game)
    assert np.isclose(c0 + np.trace(K @ st.Sigma), st.gain(game), rtol=1e-9)     # integral of the density = U(P) - U(0)
    weights = np.diag(st.Q.T @ K @ st.Q)
    assert np.allclose(weights[len(C.SIGNAL_VARIANCES):], 0.0, atol=1e-10)
    assert np.all(np.diff(weights[: len(C.SIGNAL_VARIANCES)]) < 0)               # stronger signal, larger weight


@pytest.mark.parametrize("game", [ERM, FLOW])
def test_plug_in_is_efficient_on_the_sample(game):
    st = small_setting()
    X = st.sample(60, np.random.default_rng(2))
    utility = st.coalition_utility(X, game, rk4_steps=4000)
    worth = utility(np.array([np.zeros(60, bool), np.ones(60, bool)]))
    assert np.isclose(st.evaluate(st.shape_exact(X, game), X).mean(), worth[1] - worth[0], rtol=1e-6)


@pytest.mark.parametrize("game", [ERM, FLOW])
def test_plug_in_approaches_the_exact_density(game):
    st = small_setting()
    truth = st.truth(game)
    X = st.sample(200_000, np.random.default_rng(3))
    Z = st.sample(50, np.random.default_rng(4))
    diff = st.evaluate(st.shape_exact(X, game), Z) - st.evaluate(truth, Z)
    assert np.max(np.abs(diff)) < 0.05 * np.std(st.evaluate(truth, Z))


# ---------------------------------------------------------------- standard errors
@pytest.mark.parametrize("game, knob", [(ERM, 16), (FLOW, 200)])
def test_standard_errors_match_brute_force_influence_functions(game, knob):
    """psi_z(z_j) is the derivative of SHAPE at z when mass moves towards z_j; here by reweighting the sample."""
    st = small_setting()
    n, eps = 25, 1e-5
    X = st.sample(n, np.random.default_rng(5))
    Z = st.sample(3, np.random.default_rng(6))
    psi = np.empty((len(Z), n))
    for j in range(n):
        est = []
        for e in (eps, -eps):
            w = np.full(n, (1 - e) / n)
            w[j] += e
            est.append(st.evaluate(st.shape(X * np.sqrt(n * w)[:, None], game, knob), Z))
        psi[:, j] = (est[0] - est[1]) / (2 * eps)
    _, se, _ = st.shape_se(X, game, knob, points=Z)
    assert np.allclose(se, np.sqrt(np.mean(psi ** 2, axis=1) / n), rtol=1e-4)


@pytest.mark.parametrize("game, knob", [(ERM, 16), (FLOW, 200)])
def test_exact_route_of_the_package_gives_the_same_standard_errors(game, knob):
    """The derivative of each algorithm in the weight of a point, run by the package on closed-form operations,
    against the eigenvalue derivatives of `shape_se`."""
    st = small_setting()
    X = st.sample(25, np.random.default_rng(5))
    Z = st.sample(3, np.random.default_rng(6))
    for scale in (None, 1.0):                                            # the scale matters for PRM only
        estimate, se, _ = st.shape_se(X, game, knob, points=Z, scale=scale)
        estimate_targets, se_targets, _ = st.shape_se_targets(X, game, knob, Z, scale)
        assert np.allclose(estimate_targets, estimate, rtol=1e-12)
        assert np.allclose(se_targets, se, rtol=1e-7)


def test_change_of_variable_of_algorithm_1_gives_the_plug_in_too():
    """With the scale of the study, Algorithm 1 is as close to the plug-in as with the plain rule, and the two
    settings of the study (scale 1 for PRM, none for the flow) are the ones the run scripts use."""
    st = C.setting()
    X = C.sample(st, 200, 0)
    exact = st.evaluate(st.shape_exact(X, ERM), X)
    changed = st.evaluate(st.shape(X, ERM, 64, C.SHAPE_SCALE["erm"]), X)
    assert C.SHAPE_SCALE == {"erm": 1.0, "flow": None}
    assert np.max(np.abs(changed - exact)) < 1e-9 * np.std(exact)
    assert not np.array_equal(changed, st.evaluate(st.shape(X, ERM, 64), X))         # another rule, not the plain one


# ---------------------------------------------------------------- utilities and estimators
def exact_shapley(utility, n: int) -> np.ndarray:
    Z = np.array(list(itertools.product([False, True], repeat=n)))
    v = utility(Z)
    index = {z.tobytes(): k for k, z in enumerate(Z)}
    phi = np.zeros(n)
    for z, vz in zip(Z, v):
        s = int(z.sum())
        for i in np.flatnonzero(~z):
            with_i = z.copy()
            with_i[i] = True
            phi[i] += (v[index[with_i.tobytes()]] - vz) / (n * comb(n - 1, s))
    return phi


def small_game(n: int = 10):
    st = WienerSetting(2, (1.0,), 0.2)
    X = st.sample(n, np.random.default_rng(3))
    return st, X


@pytest.mark.parametrize("game", [ERM, FLOW])
def test_prefix_marginals_agree_with_the_coalition_utility(game):
    st, X = small_game()
    n = len(X)
    utility = st.coalition_utility(X, game, rk4_steps=C.RK4_STEPS)
    perm = np.random.default_rng(0).permutation(n)
    prefixes = np.zeros((n + 1, n), dtype=bool)
    for k in range(n):
        prefixes[k + 1:, perm[k]] = True
    expected = np.empty(n)
    expected[perm] = np.diff(utility(prefixes))
    assert np.allclose(prefix_marginals(st, X, perm, game, C.RK4_STEPS), expected, rtol=1e-10, atol=1e-12)


def test_permutation_average_approaches_exact_shapley_values():
    st, X = small_game(9)
    n = len(X)
    exact = exact_shapley(st.coalition_utility(X, ERM), n)
    rng = np.random.default_rng(1)
    estimate = np.mean([prefix_marginals(st, X, rng.permutation(n), ERM, C.RK4_STEPS) for _ in range(4000)], axis=0)
    assert np.max(np.abs(estimate - exact)) < 0.02 * np.ptp(exact)
    worth = st.coalition_utility(X, ERM)(np.array([np.zeros(n, bool), np.ones(n, bool)]))
    assert np.isclose(exact.sum(), worth[1] - worth[0])


@pytest.mark.parametrize("method", METHODS)
def test_estimators_approach_exact_shapley_values(method):
    st, X = small_game(12)
    n = len(X)
    utility = st.coalition_utility(X, ERM)
    exact = n * exact_shapley(utility, n)
    res = run_estimator(method, utility, n, 400 * n, seed=0)
    assert res["queries"] <= 400 * n
    assert np.sqrt(np.mean((res["estimate"] - exact) ** 2)) < 0.1 * np.ptp(exact)


# ---------------------------------------------------------------- EASE-FO with many players: rescaled stratum counts
def test_ease_fo_with_one_exponent_per_stratum_reproduces_the_unscaled_estimate(monkeypatch):
    """Above about 2000 players EASE-FO holds the count of every size stratum, and the weights and probabilities of
    its coalitions, in units of their own power of two. Forcing arbitrary exponents on a small game must leave the
    estimate unchanged bit for bit: scaling by powers of two is exact, so any difference would mean that some
    expression combines quantities of two strata."""
    st, X = small_game(12)
    n = len(X)
    utility = st.coalition_utility(X, ERM)
    plain = run_estimator("ease_fo", utility, n, 60 * n, seed=3)["estimate"]
    exponents = np.random.default_rng(5).integers(-40, 41, size=n + 1)
    monkeypatch.setattr(ease_fo, "_COUNT_SCALE_EXPONENTS_OVERRIDE", lambda players: exponents)
    assert np.array_equal(run_estimator("ease_fo", utility, n, 60 * n, seed=3)["estimate"], plain)


def test_ease_fo_rescaled_counts_and_weights_with_3200_players():
    """With 3200 players the binomial coefficients reach 2**3194. The scaled counts must stay in [1, 2), and with
    the scaled weights they must satisfy C(n, s) p[s - 1] = (n / s) w and C(n, s) p[s] = (n / (n - s)) w, where
    w = 1 / n for the Shapley value; the initial design must be a probability distribution over the strata."""
    n = 3200
    design = ease_fo._Design(n)
    sizes = np.arange(n + 1)
    assert design.counts.min() >= 1.0 and design.counts.max() < 2.0
    assert np.allclose(design.counts[1:] * design.p_in[1:] * sizes[1:], 1.0, rtol=1e-9)
    assert np.allclose(design.counts[:n] * design.p_out[:n] * (n - sizes[:n]), 1.0, rtol=1e-9)
    density = design.initial_density()
    assert np.all(np.isfinite(density)) and np.isclose(np.dot(design.counts, density), 1.0)
    assert not density[[0, 1, n - 1, n]].any()                      # the boundary sizes are not sampled
