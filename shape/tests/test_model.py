"""Checks of the model class: what a model must supply, and a model that overrides two operations of the one that
differentiates automatically.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from test_algorithms import DIM, N_TEST, N_TRAIN, data, log_likelihood, make_model

from shapley_density import AutodiffModel, Model, erm, erm_derivative, gradient_flow, gradient_flow_derivative


class Core(Model):
    """The three operations that every function needs, and nothing else."""

    def initial(self):
        return np.zeros(2)

    def utility_gradients(self, theta):
        return [np.ones(2)], None

    def pairings(self, theta, vs):
        return [np.zeros(3)]


class FlowOnly(Core):
    """Also the operations of Algorithm 2, without those of the exact standard errors."""

    def step(self, theta, h):
        return theta

    def zero_directions(self):
        return [np.zeros(2)]

    def hessian_products(self, theta, vs):
        return vs


def test_a_model_without_a_core_operation_cannot_be_created():
    class Incomplete(Model):
        def initial(self):
            return np.zeros(2)

    with pytest.raises(TypeError, match="pairings"):
        Incomplete()


def test_a_function_names_the_operations_it_misses_before_it_starts():
    with pytest.raises(NotImplementedError, match="gradient_flow needs step, zero_directions, hessian_products"):
        gradient_flow(Core(), 1.0, 4)
    with pytest.raises(NotImplementedError, match="erm needs fit, solve"):
        erm(Core(), 0.1)
    with pytest.raises(NotImplementedError, match="gradient_flow_derivative needs target_gradients"):
        gradient_flow_derivative(FlowOnly(), 1.0, 4, [np.ones(3)])
    with pytest.raises(TypeError, match="derives from shapley_density.Model"):
        erm(object(), 0.1)
    assert gradient_flow(FlowOnly(), 1.0, 4)["G"] is None            # runs, and a model without utility values has no G


class LeastSquares(AutodiffModel):
    """Least squares, with the penalized fit and the solve with the penalized Hessian in closed form."""

    def __init__(self, X, y, Xt, yt):
        def half_squares(theta, A, b):
            return 0.5 * (A @ theta - b) ** 2

        super().__init__(torch.zeros(X.shape[1]), lambda th, i, j: half_squares(th, X[i:j], y[i:j]), len(X),
                         {"test": (len(Xt), lambda th, i, j: -half_squares(th, Xt[i:j], yt[i:j]))}, chunk=7)
        self.gram, self.moment, self.fits = X.T @ X / len(X), X.T @ y / len(X), 0

    def penalized(self, mass, penalty):
        return mass * self.gram + penalty * torch.eye(len(self.theta0))

    def fit(self, mass, penalty, start):
        self.fits += 1
        return torch.linalg.solve(self.penalized(mass, penalty), mass * self.moment + penalty * self.theta0)

    def solve(self, theta, mass, penalty, vs):
        return [torch.linalg.solve(self.penalized(mass, penalty), v) for v in vs]


def test_overriding_two_operations_of_the_autodiff_model():
    closed = LeastSquares(*data())
    plain = AutodiffModel(closed.theta0, closed.point_losses, N_TRAIN, closed.utilities, chunk=7)
    assert np.allclose(erm(closed, 0.3, 8)["density"], erm(plain, 0.3, 8)["density"], rtol=1e-8, atol=1e-12)
    assert closed.fits == 8                                             # the closed form made the eight fits
    group = np.zeros(N_TRAIN)
    group[10:30] = 1.0
    with_closed_forms = erm_derivative(closed, 0.3, [group], 8)["derivatives"][0]
    automatic = erm_derivative(plain, 0.3, [group], 8)["derivatives"][0]
    assert np.allclose(with_closed_forms, automatic, rtol=1e-7, atol=1e-11)
    # the operations that were not overridden are the automatic ones, so Algorithm 2 computes the same thing
    assert np.array_equal(gradient_flow(closed, 3.0, 40)["density"], gradient_flow(plain, 3.0, 40)["density"])


# ---------------------------------------------------------------- the solves and the fits of the automatic model
def logistic(dtype=torch.float64) -> AutodiffModel:
    X, y, Xt, yt = (a.to(dtype) for a in data())
    return AutodiffModel(torch.zeros(DIM, dtype=dtype), lambda th, i, j: -log_likelihood(th, X[i:j], y[i:j]), N_TRAIN,
                         {"test": (N_TEST, lambda th, i, j: log_likelihood(th, Xt[i:j], yt[i:j]))}, chunk=7)


def test_solve_leaves_a_zero_right_hand_side_at_zero():
    model = make_model()
    theta = model.initial()
    g = model.utility_gradients(theta)[0][0]
    alone = model.solve(theta, 0.5, 0.3, [g])[0]
    together = model.solve(theta, 0.5, 0.3, [g, torch.zeros_like(g)])
    assert torch.equal(together[0], alone) and bool((together[1] == 0).all())
    group, empty = np.zeros(N_TRAIN), np.zeros(N_TRAIN)
    group[10:30] = 1.0
    derivatives = erm_derivative(make_model(), 0.3, [group, empty], 4)["derivatives"]
    assert np.isfinite(derivatives[0]).all() and not derivatives[1].any()      # an empty group moves nothing


def test_fit_and_solve_warn_when_they_stop_early():
    model = make_model()
    with pytest.warns(RuntimeWarning, match="the fit at mass 1 stopped"):
        model.fit(1.0, 0.3, model.initial(), max_iter=1)
    theta = model.initial()
    with pytest.warns(RuntimeWarning, match="conjugate gradients stopped after 1 iterations"):
        model.solve(theta, 1.0, 1e-6, model.utility_gradients(theta)[0], max_iter=1)


def test_single_precision_fits_stop_at_their_precision():
    """In single precision the tolerance of double precision cannot be met; the fit stops at its own."""
    counts, densities = [], []
    for dtype in (torch.float64, torch.float32):
        model, count = logistic(dtype), [0]
        products = model.hessian_products

        def counted(theta, vs, products=products, count=count):
            count[0] += len(vs)
            return products(theta, vs)

        model.hessian_products = counted
        densities.append(erm(model, 0.3, 8)["density"])
        counts.append(count[0])
    assert counts[1] <= 2 * counts[0]
    assert np.allclose(densities[1], densities[0], rtol=1e-3, atol=1e-5)


def test_a_risk_defined_in_a_subclass_is_the_one_that_is_used():
    class Doubled(AutodiffModel):
        def risk(self, theta):
            return 2 * self.weighted_mean_loss(theta)

    plain = logistic()
    doubled = Doubled(plain.theta0, plain.point_losses, N_TRAIN, plain.utilities, chunk=7)
    assert not np.allclose(gradient_flow(doubled, 3.0, 10)["density"], gradient_flow(plain, 3.0, 10)["density"])
    # twice the risk for half the horizon is the same descent path
    assert np.allclose(gradient_flow(doubled, 1.5, 10)["theta"], gradient_flow(plain, 3.0, 10)["theta"], rtol=1e-12)
    with pytest.raises(ValueError, match="its own risk"):
        doubled.reweighted(np.ones(N_TRAIN))


def test_segment_must_be_positive():
    with pytest.raises(ValueError, match="segment"):
        gradient_flow(make_model(), 3.0, 10, segment=0)
