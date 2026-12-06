"""Checks of the two algorithms on a small logistic regression, against their definitions.

Algorithm 2 is checked through the identity that defines it: the value of a group of points is the derivative, in
the weight of the group, of G = sum_k E(theta_{k+1}) / (k + 1) along the gradient descent run. Algorithm 1 is
checked against the definition of the density: the integral over t of the derivative of the utility of the fit at
mass t when a small mass is added at a point. Both derivatives are taken by finite differences of retraining.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from shapley_density import AutodiffModel, erm, gradient_flow
from shapley_density.algorithms import quadrature

torch.set_default_dtype(torch.float64)
N_TRAIN, N_TEST, DIM = 30, 20, 3


def data():
    rng = np.random.default_rng(0)
    beta = np.array([1.0, -2.0, 0.5])
    X, Xt = rng.normal(size=(N_TRAIN, DIM)), rng.normal(size=(N_TEST, DIM))
    y = (rng.random(N_TRAIN) < 1 / (1 + np.exp(-X @ beta))).astype(float)
    yt = (rng.random(N_TEST) < 1 / (1 + np.exp(-Xt @ beta))).astype(float)
    return (torch.as_tensor(a) for a in (X, y, Xt, yt))


def log_likelihood(theta, X, y):
    logits = X @ theta
    return y * logits - torch.nn.functional.softplus(logits)


def make_model(weights=None, extra=None) -> AutodiffModel:
    """Logistic regression with point weights; `extra` = (point, epsilon) adds epsilon times the loss of one point
    to the risk. The risk is written out here and handed to the model, as the application of the paper does."""
    X, y, Xt, yt = data()
    w = torch.ones(N_TRAIN) if weights is None else weights

    def risk(theta):
        value = -(w * log_likelihood(theta, X, y)).mean()
        if extra is not None:
            j, eps = extra
            value = value - eps * log_likelihood(theta, X[j:j + 1], y[j:j + 1]).sum()
        return value

    return AutodiffModel(torch.zeros(DIM), lambda th, i, j: -log_likelihood(th, X[i:j], y[i:j]), N_TRAIN,
                         {"test": (N_TEST, lambda th, i, j: log_likelihood(th, Xt[i:j], yt[i:j]))}, risk=risk, chunk=7)


def test_group_values_of_algorithm_2_are_derivatives_of_its_objective():
    horizon, steps, eps = 3.0, 40, 1e-5
    density = gradient_flow(make_model(), horizon, steps)["density"][:, 0]
    for group in (np.arange(5), np.arange(10, 30), np.array([7])):
        indicator = torch.zeros(N_TRAIN)
        indicator[group] = 1.0
        up = gradient_flow(make_model(1 + eps * indicator), horizon, steps)["G"][0]
        down = gradient_flow(make_model(1 - eps * indicator), horizon, steps)["G"][0]
        assert np.isclose(density[group].sum() / N_TRAIN, (up - down) / (2 * eps), rtol=1e-6, atol=1e-10)


def test_checkpointed_run_of_algorithm_2_gives_the_same_density():
    whole = gradient_flow(make_model(), 3.0, 40)
    pieces = gradient_flow(make_model(), 3.0, 40, segment=7)
    assert np.allclose(whole["density"], pieces["density"], rtol=1e-12, atol=1e-14)
    assert np.allclose(whole["G"], pieces["G"], rtol=1e-12)


def test_algorithm_1_matches_the_definition_of_the_density():
    penalty, nodes, eps = 0.3, 8, 1e-5
    density = erm(make_model(), penalty, nodes)["density"][:, 0]
    x, w = np.polynomial.legendre.leggauss(nodes)
    for point in (0, 11, 29):
        value = 0.0
        for t, weight in zip((x + 1) / 2, w / 2):
            utilities = []
            for sign in (1.0, -1.0):
                model = make_model(extra=(point, sign * eps / t))     # t * risk gains sign * eps * the point's loss
                theta = model.fit(float(t), penalty, model.initial(), tol=1e-12)
                utilities.append(model.utility_values(theta)["test"])
            value += weight * (utilities[0] - utilities[1]) / (2 * eps)
        assert np.isclose(density[point], value, rtol=1e-5, atol=1e-8)


def test_risk_built_from_the_point_losses_gives_the_same_results():
    """Without a risk of its own, the model takes the weighted mean of the point losses."""
    X, y, Xt, yt = data()
    weights = 1 + 0.5 * torch.sin(torch.arange(N_TRAIN))
    plain = AutodiffModel(torch.zeros(DIM), lambda th, i, j: -log_likelihood(th, X[i:j], y[i:j]), N_TRAIN,
                          {"test": (N_TEST, lambda th, i, j: log_likelihood(th, Xt[i:j], yt[i:j]))}, chunk=7)
    for own, built in ((make_model(), plain), (make_model(weights), plain.reweighted(weights))):
        for run in (lambda m: gradient_flow(m, 3.0, 40), lambda m: erm(m, 0.3, 8)):
            assert np.allclose(run(built)["density"], run(own)["density"], rtol=1e-9, atol=1e-12)
    with pytest.raises(ValueError):
        make_model().reweighted(weights)                               # a model with its own risk cannot reweight it
    with pytest.raises(ValueError):
        AutodiffModel(torch.zeros(DIM), plain.point_losses, N_TRAIN, plain.utilities, weights=weights, risk=plain.risk)


def test_quadrature_rule_with_and_without_the_change_of_variable():
    x, w = np.polynomial.legendre.leggauss(16)
    plain_nodes, plain_weights = quadrature(16)
    assert np.array_equal(plain_nodes, (x + 1) / 2) and np.array_equal(plain_weights, w / 2)
    nodes, weights = quadrature(16, scale=1e-3)
    assert 0 < nodes[0] and nodes[-1] < 1 and np.all(np.diff(nodes) > 0)
    assert np.isclose(weights.sum(), 1.0, rtol=1e-12)
    # an integrand that varies on the scale 0.002 near zero is resolved with the change of variable and not without
    exact = np.log(1.002 / 0.002)
    assert abs(weights @ (1 / (nodes + 0.002)) - exact) < 1e-10 * exact
    assert abs(plain_weights @ (1 / (plain_nodes + 0.002)) - exact) > 1e-2 * exact
    far_nodes, far_weights = quadrature(16, scale=1e8)                 # a large scale gives back the plain rule
    assert np.allclose(far_nodes, plain_nodes, atol=1e-7) and np.allclose(far_weights, plain_weights, atol=1e-7)
    with pytest.raises(ValueError):
        quadrature(16, scale=0.0)


def test_algorithm_1_gives_the_same_density_with_the_change_of_variable():
    plain = erm(make_model(), 0.3, 16)["density"]
    changed = erm(make_model(), 0.3, 16, scale=0.3)["density"]
    assert np.allclose(changed, plain, rtol=1e-6, atol=1e-8)
