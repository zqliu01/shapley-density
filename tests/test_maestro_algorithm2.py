"""Algorithm 2 on a small softmax regression, in double precision.

The value that Algorithm 2 assigns to a group S, n^{-1} sum_{j in S} phi(z_j), is the exact derivative of
G = sum_{k=1}^N E(theta_k) / k in the weight of S. The test compares it with central finite differences of G, where
G is recomputed by plain weighted training runs that share no code with the backward pass.
"""

from __future__ import annotations

import numpy as np
import torch
from shapley_density import gradient_flow_derivative

from experiments.maestro.algorithm2 import flow_model, shape_gradient_flow
from experiments.maestro.output_layer import OutputLayer, curvature_bound


def _problem(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    n, n_eval, positions, d, vocab = 24, 6, 5, 4, 7
    rows = n + 2 * n_eval
    feats = torch.randn(rows, positions, d, generator=g, dtype=torch.float64)
    targets = torch.randint(0, vocab, (rows, positions), generator=g)
    layer = OutputLayer(feats, targets, vocab)
    train = torch.arange(n)
    evals = {"a": torch.arange(n, n + n_eval), "b": torch.arange(n + n_eval, rows)}
    return layer, train, evals, torch.zeros(layer.size, dtype=torch.float64)


def _G(layer, theta0, train, m, evals, T: float, N: int) -> np.ndarray:
    """G = sum_k E(theta_{k+1}) / (k + 1) along weighted gradient descent, by direct training."""
    h, theta, G = T / N, theta0.clone(), np.zeros(len(evals))
    for k in range(N):
        th = theta.detach().requires_grad_(True)
        loss = -(m * layer.window_ll(th, train)).mean()
        theta = (theta - h * torch.autograd.grad(loss, th)[0]).detach()
        for j, rows in enumerate(evals.values()):
            G[j] += float(layer.window_ll(theta, rows).mean()) / (k + 1)
    return G


def test_group_values_are_derivatives_of_G():
    layer, train, evals, theta0 = _problem()
    n, T, N, eps = len(train), 3.0, 23, 1e-5
    res = shape_gradient_flow(layer, theta0, train, torch.ones(n, dtype=torch.float64), evals, T, N, segment=7)
    groups = np.arange(n) % 3
    for g in range(3):
        S = torch.as_tensor(groups == g, dtype=torch.float64)
        plus = _G(layer, theta0, train, 1 + eps * S, evals, T, N)
        minus = _G(layer, theta0, train, 1 - eps * S, evals, T, N)
        fd = (plus - minus) / (2 * eps)
        value = res["phi"][groups == g].sum(0) / n
        assert np.allclose(value, fd, rtol=1e-7, atol=1e-10), (g, value, fd)
    assert np.allclose(list(res["G"].values()), _G(layer, theta0, train, torch.ones(n).double(), evals, T, N))


def test_exact_derivative_matches_the_reweighted_runs():
    """The application takes the derivative of SHAPE in the weight of a group from two reweighted runs. The exact
    route of the package gives the same derivative from one run."""
    layer, train, evals, theta0 = _problem()
    n, T, N, eps = len(train), 3.0, 23, 1e-4
    ones = torch.ones(n, dtype=torch.float64)
    S = torch.as_tensor(np.arange(n) % 3 == 0, dtype=torch.float64)
    exact = gradient_flow_derivative(flow_model(layer, theta0, train, ones, evals), T, N, [S], segment=7)
    plus = shape_gradient_flow(layer, theta0, train, 1 + eps * S, evals, T, N)["phi"]
    minus = shape_gradient_flow(layer, theta0, train, 1 - eps * S, evals, T, N)["phi"]
    reweighted = (plus - minus) / (2 * eps)
    assert np.max(np.abs(exact["derivatives"][0] - reweighted)) < 1e-6 * np.max(np.abs(reweighted))


def test_segment_length_does_not_matter():
    layer, train, evals, theta0 = _problem(1)
    m = torch.ones(len(train), dtype=torch.float64)
    a = shape_gradient_flow(layer, theta0, train, m, evals, 2.0, 20, segment=3)["phi"]
    b = shape_gradient_flow(layer, theta0, train, m, evals, 2.0, 20, segment=50)["phi"]
    assert np.allclose(a, b, rtol=1e-12, atol=1e-14)


def test_total_value_approaches_the_gain():
    """Efficiency holds for the flow; for N steps the total value differs from the gain by O(1 / N)."""
    layer, train, evals, theta0 = _problem(2)
    m = torch.ones(len(train), dtype=torch.float64)
    gaps = []
    for N in (40, 80, 160):
        res = shape_gradient_flow(layer, theta0, train, m, evals, 2.0, N)
        gaps.append(np.abs(res["phi"].mean(0) - np.array(list(res["gain"].values()))).max())
    assert gaps[1] < 0.6 * gaps[0] and gaps[2] < 0.6 * gaps[1], gaps


def test_curvature_bound_dominates_the_hessian():
    layer, train, _, theta0 = _problem(3)
    m = torch.ones(len(train), dtype=torch.float64)
    bound = curvature_bound(layer, train)
    for scale in (0.0, 1.0, 5.0):
        theta = scale * torch.randn(layer.size, dtype=torch.float64, generator=torch.Generator().manual_seed(4))
        H = torch.autograd.functional.hessian(lambda th: layer.batch_loss(th, train, m), theta)
        assert float(torch.linalg.eigvalsh(H)[-1]) <= bound * (1 + 1e-12)
