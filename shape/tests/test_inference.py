"""Checks of the standard errors on the small logistic regression of test_algorithms.

The exact route (the derivative of each algorithm in the weight of a target) is checked against the reweighting
route (central differences of reweighted runs), which shares no code with it beyond the algorithms themselves. The
influence function of SHAPE at a point is checked against its definition: the derivative of SHAPE at that point as
mass moves towards each sample point in turn.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from test_algorithms import N_TRAIN, data, log_likelihood, make_model

from shapley_density import (
    AutodiffModel,
    erm,
    erm_derivative,
    gradient_flow,
    gradient_flow_derivative,
    group_influence,
    point_influence,
    reweighting_derivative,
    standard_error,
)

HORIZON, STEPS, PENALTY, NODES = 3.0, 40, 0.3, 8


def one_point(i: int) -> np.ndarray:
    """The target that adds weight at the sample point i."""
    d = np.zeros(N_TRAIN)
    d[i] = N_TRAIN
    return d


def group() -> np.ndarray:
    d = np.zeros(N_TRAIN)
    d[10:30] = 1.0
    return d


def run(learner: str, weights=None) -> dict:
    model = make_model(None if weights is None else torch.as_tensor(weights))
    return gradient_flow(model, HORIZON, STEPS) if learner == "flow" else erm(model, PENALTY, NODES)


def run_with_derivatives(learner: str, targets) -> dict:
    if learner == "flow":
        return gradient_flow_derivative(make_model(), HORIZON, STEPS, targets)
    return erm_derivative(make_model(), PENALTY, targets, NODES)


def largest_gap(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


# The central difference errs by eps^2 and, for PRM, also by the tolerance of the fits divided by eps, so PRM is
# compared at a larger step.
@pytest.mark.parametrize("learner, eps, tolerance", [("flow", 1e-4, 1e-6), ("erm", 1e-3, 1e-5)])
def test_exact_derivative_matches_reweighting(learner, eps, tolerance):
    targets = [group(), one_point(7)]
    exact = run_with_derivatives(learner, targets)
    reweighted = reweighting_derivative(lambda m: run(learner, m)["density"], targets, eps=eps)
    assert np.array_equal(exact["density"], run(learner)["density"])
    for a, b in zip(exact["derivatives"], reweighted):
        assert largest_gap(a, b) < tolerance


def test_exact_derivative_of_algorithm_1_follows_the_change_of_variable():
    def density(m=None):
        model = make_model(None if m is None else torch.as_tensor(m))
        return erm(model, PENALTY, NODES, scale=0.3)["density"]

    targets = [group(), one_point(7)]
    exact = erm_derivative(make_model(), PENALTY, targets, NODES, scale=0.3)
    assert np.array_equal(exact["density"], density())
    for a, b in zip(exact["derivatives"], reweighting_derivative(density, targets, eps=1e-3)):
        assert largest_gap(a, b) < 1e-5


def test_checkpointed_derivative_of_algorithm_2_is_the_same():
    targets = [group(), one_point(7)]
    whole = gradient_flow_derivative(make_model(), HORIZON, STEPS, targets)
    pieces = gradient_flow_derivative(make_model(), HORIZON, STEPS, targets, segment=7)
    for a, b in zip(whole["derivatives"], pieces["derivatives"]):
        assert np.allclose(a, b, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("learner", ["flow", "erm"])
def test_derivative_is_symmetric_and_linear_in_the_target(learner):
    points = [0, 7, 19]
    union = np.zeros(N_TRAIN)
    union[points] = 1.0
    res = run_with_derivatives(learner, [one_point(i) for i in points] + [union])["derivatives"]
    at_points = np.array([res[a][points, 0] for a in range(len(points))])   # derivative at point b, weight at point a
    assert np.allclose(at_points, at_points.T, rtol=1e-8)
    assert np.allclose(res[-1], sum(res[:-1]) / N_TRAIN, rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("learner", ["flow", "erm"])
def test_target_given_as_a_function_matches_the_same_target_given_as_weights(learner):
    X, y, _, _ = data()
    res = run_with_derivatives(learner, [one_point(7), lambda theta: -log_likelihood(theta, X[7:8], y[7:8]).sum()])
    assert np.allclose(res["derivatives"][0], res["derivatives"][1], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("learner", ["flow", "erm"])
def test_exact_derivative_with_a_quadratic_loss(learner):
    """Least squares: the Hessian of the risk is constant, so its third derivative is zero."""
    X, y, Xt, yt = data()

    def half_squares(theta, A, b):
        return 0.5 * (A @ theta - b) ** 2

    def model(m=None):
        return AutodiffModel(torch.zeros(X.shape[1]), lambda th, i, j: half_squares(th, X[i:j], y[i:j]), N_TRAIN,
                             {"test": (len(Xt), lambda th, i, j: -half_squares(th, Xt[i:j], yt[i:j]))}, weights=m,
                             chunk=7)

    def density(m=None):
        fitted = gradient_flow(model(m), HORIZON, STEPS) if learner == "flow" else erm(model(m), PENALTY, NODES)
        return fitted["density"]

    targets = [group(), one_point(7)]
    if learner == "flow":
        exact = gradient_flow_derivative(model(), HORIZON, STEPS, targets)
    else:
        exact = erm_derivative(model(), PENALTY, targets, NODES)
    for a, b in zip(exact["derivatives"], reweighting_derivative(density, targets, eps=1e-4)):
        assert largest_gap(a, b) < 1e-6


def test_point_influence_is_the_derivative_as_mass_moves_to_each_sample_point():
    point, eps = 7, 1e-5
    psi = point_influence(run_with_derivatives("flow", [one_point(point)])["derivatives"][0])[:, 0]
    brute = np.empty(N_TRAIN)
    for j in range(N_TRAIN):
        at_point = []
        for e in (eps, -eps):
            m = np.full(N_TRAIN, 1 - e)                              # the sample with mass e moved to point j
            m[j] += N_TRAIN * e
            at_point.append(run("flow", m)["density"][point, 0])
        brute[j] = (at_point[0] - at_point[1]) / (2 * eps)
    assert largest_gap(psi, brute) < 1e-6
    assert np.isclose(standard_error(psi), np.sqrt(np.mean(brute ** 2) / N_TRAIN), rtol=1e-6)


def test_group_influence_adds_the_values_of_the_group():
    rng = np.random.default_rng(0)
    density, derivative = rng.normal(size=(N_TRAIN, 2)), rng.normal(size=(N_TRAIN, 2))
    psi = group_influence(derivative, density, group())
    own = group()[:, None] * density
    assert np.allclose(psi, own - own.mean(0) + derivative - derivative.mean(0))
    assert np.allclose(psi.mean(0), 0.0, atol=1e-14)


def test_clustered_standard_error():
    rng = np.random.default_rng(1)
    psi = rng.normal(size=(12, 3))
    assert np.allclose(standard_error(psi, np.arange(12)), standard_error(psi))          # every point its own cluster
    labels = np.array(["a", "a", "a", "b", "c", "c", "c", "c", "c", "d", "d", "d"])       # unequal sizes
    sums = np.array([psi[labels == label].sum(0) for label in "abcd"])
    assert np.allclose(standard_error(psi, labels), np.sqrt((sums ** 2).sum(0)) / 12)
    assert np.allclose(standard_error(psi[:, 0], labels), standard_error(psi, labels)[0])


def test_two_utilities_and_weighted_points():
    """The exact route with two utilities at once, on a model whose points carry unequal weights, against
    reweighting around those weights."""
    X, y, Xt, yt = data()
    weights = np.linspace(0.5, 1.5, N_TRAIN)

    def model(m):
        halves = {"first": (Xt[:10], yt[:10]), "second": (Xt[10:], yt[10:])}
        return AutodiffModel(torch.zeros(X.shape[1]), lambda th, i, j: -log_likelihood(th, X[i:j], y[i:j]), N_TRAIN,
                             {name: (10, lambda th, i, j, A=A, b=b: log_likelihood(th, A[i:j], b[i:j]))
                              for name, (A, b) in halves.items()}, weights=m, chunk=7)

    targets = [group(), one_point(7)]
    exact = gradient_flow_derivative(model(weights), HORIZON, STEPS, targets, segment=6)
    assert exact["density"].shape == (N_TRAIN, 2)
    reweighted = reweighting_derivative(lambda m: gradient_flow(model(m), HORIZON, STEPS)["density"], targets,
                                        eps=1e-4, base=weights)
    for a, b in zip(exact["derivatives"], reweighted):
        assert largest_gap(a, b) < 1e-6
    exact = erm_derivative(model(weights), PENALTY, targets, NODES)
    reweighted = reweighting_derivative(lambda m: erm(model(m), PENALTY, NODES)["density"], targets, eps=1e-3,
                                        base=weights)
    for a, b in zip(exact["derivatives"], reweighted):
        assert largest_gap(a, b) < 1e-5


def test_targets_may_be_any_iterable():
    from_list = gradient_flow_derivative(make_model(), HORIZON, 6, [one_point(0), one_point(7)])["derivatives"]
    from_generator = gradient_flow_derivative(make_model(), HORIZON, 6, (one_point(i) for i in (0, 7)))["derivatives"]
    assert len(from_generator) == 2 and all(np.array_equal(a, b) for a, b in zip(from_list, from_generator))
    assert len(erm_derivative(make_model(), PENALTY, (one_point(i) for i in (0, 7)), 2)["derivatives"]) == 2


def test_group_influence_refuses_arrays_of_different_shapes():
    with pytest.raises(ValueError, match="must agree"):
        group_influence(np.zeros((N_TRAIN, 1)), np.zeros(N_TRAIN), group())
