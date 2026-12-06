"""Standard errors for SHAPE: influence functions by two routes, and the standard errors they give.

Targets. A target is a direction in which the weights of the training risk move: the risk L becomes L + eps * l_c,
where l_c is the loss of the target. For a group of sample points l_c is the sum of their losses divided by n,
which is what multiplying their weights by 1 + eps does. For a single point l_c is its loss. A target is passed
to the model as whatever the model accepts; `AutodiffModel` takes an array of n weights d, for which
l_c = mean_i d_i l(z_i, .), or a function theta -> loss for a point outside the sample.

Derivative. Delta_c(z_j) is the derivative in eps, at eps = 0, of SHAPE at the sample point z_j.
  exact route         `erm_derivative` and `gradient_flow_derivative` run Algorithm 1 or 2 together with its
                      derivative in eps, step by step. They need five more operations of the model, among them the
                      third derivative of the training risk.
  reweighting route   `reweighting_derivative` takes the central difference of two more runs of SHAPE, with the
                      weights moved by +eps and -eps along the target. It needs no further operation.

Influence function and standard error, from the derivative of either route.
  point z             psi_z(z_j) = Delta_z(z_j) - mean_k Delta_z(z_k)                           `point_influence`
  group S             psi_S(z_j) = 1_S(z_j) phi(z_j) + Delta_S(z_j), minus its mean over j      `group_influence`
  standard error      sqrt(mean_j psi(z_j)^2 / n), or its clustered form                        `standard_error`
One target gives the influence function at all sample points because SHAPE is itself a derivative in the weights:
the derivative of SHAPE at z_j in the weight of z equals the derivative of SHAPE at z in the weight of z_j.

The influence function of a smooth function of several estimates is the linear combination of their influence
functions with the partial derivatives as coefficients (the delta method). Differences, ratios and relative values
of groups therefore need no further runs, and the influence function of a union of disjoint groups is the sum.

The exact route asks five more operations of the model, among them the third derivative of the training risk:
the group "exact standard errors" of `Model` (shapley_density.model), where each is described. `AutodiffModel`
supplies them by automatic differentiation, and a problem with closed forms can supply its own.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from .algorithms import add_scaled, quadrature, run_forward, stretches
from .model import ERM_OPERATIONS, EXACT_OPERATIONS, FLOW_OPERATIONS, require


# ----- exact route ---------------------------------------------------------------------------------------------------
def gradient_flow_derivative(model, horizon: float, steps: int, targets, segment: int | None = None) -> dict:
    """Algorithm 2 and its derivative in the weight of each target.

    With tau_k and eta_k the derivatives of theta_k and xi_k in eps, and l_c the loss of the target,
      forward    tau_0 = 0,  tau_{k+1} = tau_k - h (H(theta_k) tau_k + grad l_c(theta_k));
      backward   eta_steps = 0,
                 eta_k = eta_{k+1} - h (H(theta_{k+1}) eta_{k+1} + D^3 L(theta_{k+1})[tau_{k+1}, xi_{k+1}]
                                        + Hess l_c(theta_{k+1}) xi_{k+1}) + Hess E(theta_{k+1}) tau_{k+1} / (k + 1);
      output     Delta_c(z) = -h sum_k (<eta_k, grad l(z, theta_k)> + <xi_k, Hess l(z, theta_k) tau_k>).
    `segment` is as in `gradient_flow`; the checkpoints hold tau_k next to theta_k.

    Returns the density, as `gradient_flow` does, and under "derivatives" one result of the same form for each
    target: Delta_c at the sample points.
    """
    require(model, FLOW_OPERATIONS + EXACT_OPERATIONS, "gradient_flow_derivative")
    targets = list(targets)
    h = horizon / steps

    def advance(state):
        """(theta_k, tau_k) -> (theta_{k+1}, tau_{k+1}). tau_0 = 0 is held as None."""
        theta, taus = state
        gradients = model.target_gradients(theta, targets)
        if taus is None:
            taus = [-h * gradient for gradient in gradients]
        else:
            products = model.hessian_products(theta, taus)
            taus = [tau - h * (product + gradient) for tau, product, gradient in zip(taus, products, gradients)]
        return model.step(theta, h), taus

    def keep(state):
        theta, taus = state
        return model.store(theta), None if taus is None else [model.store(tau) for tau in taus]

    def restore(state):
        theta, taus = state
        return model.load(theta), None if taus is None else [model.load(tau) for tau in taus]

    start = time.time()
    (theta, _), kept, path = run_forward(advance, (model.initial(), None), steps, segment, keep)
    if not model.finite(theta):
        raise FloatingPointError("the gradient descent run diverged")
    model.sync()
    forward_seconds = time.time() - start

    start = time.time()
    xi = model.zero_directions()
    etas = [model.zero_directions() for _ in targets]
    density, G = None, None
    deltas = [None for _ in targets]
    width = len(xi)
    for a, b, stretch in stretches(advance, kept, path, steps, segment, restore):  # (theta_k, tau_k), k = a, ..., b
        for k in range(b - 1, a - 1, -1):
            theta_next, taus_next = stretch[k + 1 - a]
            if k + 1 < steps:                                      # xi_steps = 0 and eta_steps = 0
                products = model.hessian_products(theta_next, xi + [eta for etas_c in etas for eta in etas_c])
                thirds = model.third_derivative_products(theta_next, taus_next, xi)
                seconds = model.target_hessian_products(theta_next, targets, xi)
                for c, etas_c in enumerate(etas):                  # uses xi_{k+1}, before xi is updated below
                    for j in range(width):
                        etas_c[j] -= h * (products[(c + 1) * width + j] + thirds[c][j] + seconds[c][j])
                for j in range(width):
                    xi[j] -= h * products[j]
            for etas_c, curvatures in zip(etas, model.utility_hessian_products(theta_next, taus_next)):
                for j, curvature in enumerate(curvatures):
                    etas_c[j] += curvature / (k + 1)
            gradients, values = model.utility_gradients(theta_next)
            for j, gradient in enumerate(gradients):
                xi[j] += gradient / (k + 1)
            if values is not None:
                G = (0.0 if G is None else G) + np.asarray(values, dtype=float) / (k + 1)
            theta_k, taus_k = stretch[k - a]
            density = add_scaled(density, model.pairings(theta_k, xi), -h)
            for c, etas_c in enumerate(etas):
                deltas[c] = add_scaled(deltas[c], model.pairings(theta_k, etas_c), -h)
                if taus_k is not None:
                    deltas[c] = add_scaled(deltas[c], model.second_pairings(theta_k, xi, taus_k[c]), -h)
        del stretch
    model.sync()
    return {"density": model.result(density), "derivatives": [model.result(delta) for delta in deltas],
            "theta": theta, "G": G, "horizon": horizon, "steps": steps, "h": h,
            "seconds": {"forward": forward_seconds, "backward": time.time() - start}}


def erm_derivative(model, penalty: float, targets, nodes: int = 64, scale: float | None = None) -> dict:
    """Algorithm 1 and its derivative in the weight of each target.

    At the node t, with G_t = t H(theta_t) + penalty I and a_t = G_t^{-1} grad E(theta_t) as in `erm`, the fit and
    a_t move by
      tau   = -t G_t^{-1} grad l_c(theta_t),
      alpha = G_t^{-1} (Hess E(theta_t) tau - t (D^3 L(theta_t)[tau, a_t] + Hess l_c(theta_t) a_t)),
    and Delta_c(z) is the integral over t of -(<alpha, grad l(z, theta_t)> + <a_t, Hess l(z, theta_t) tau>), by
    the same rule as `erm`, with the same `nodes` and `scale`. The fits are those of `erm`; each target adds two
    solves per node.

    Returns the density, as `erm` does, and under "derivatives" one result of the same form for each target.
    """
    require(model, ERM_OPERATIONS + EXACT_OPERATIONS, "erm_derivative")
    targets = list(targets)
    ts, weights = quadrature(nodes, scale)
    theta = model.initial()
    density = None
    deltas = [None for _ in targets]
    for t, weight in zip(ts, weights):
        t = float(t)
        theta = model.fit(t, penalty, theta)
        gradients, _ = model.utility_gradients(theta)
        a = model.solve(theta, t, penalty, gradients)
        density = add_scaled(density, model.pairings(theta, a), -weight)
        taus = [-t * v for v in model.solve(theta, t, penalty, model.target_gradients(theta, targets))]
        thirds = model.third_derivative_products(theta, taus, a)
        seconds = model.target_hessian_products(theta, targets, a)
        curvatures = model.utility_hessian_products(theta, taus)
        for c, tau in enumerate(taus):
            moved = [curvature - t * (third + second)
                     for curvature, third, second in zip(curvatures[c], thirds[c], seconds[c])]
            deltas[c] = add_scaled(deltas[c], model.pairings(theta, model.solve(theta, t, penalty, moved)), -weight)
            deltas[c] = add_scaled(deltas[c], model.second_pairings(theta, a, tau), -weight)
    return {"density": model.result(density), "derivatives": [model.result(delta) for delta in deltas],
            "penalty": penalty, "nodes": nodes, "scale": scale}


# ----- reweighting route ---------------------------------------------------------------------------------------------
def reweighting_derivative(density: Callable, targets, eps: float = 0.05, base=None) -> list[np.ndarray]:
    """Delta_c at the sample points for each target, by central differences of SHAPE in the weights.

    `density(m)` returns SHAPE at the sample points, one row per point, when the training risk is
    mean_i m_i l(z_i, .). With `AutodiffModel`, `model.reweighted(m)` is the model with these weights. A target is
    an array d of n weights, the indicator of a group or n at one point and zero elsewhere, and its two runs use
    m = base + eps * d and m = base - eps * d, where `base` holds the weights of SHAPE itself (ones unless given).
    The error of the difference is of order eps^2. For a group, eps = 0.05 is small enough; a target that puts
    weight n at one point moves that weight by n * eps, so take eps well below 1 / n.
    """
    base = 1.0 if base is None else np.asarray(base, dtype=float)
    out = []
    for target in targets:
        d = np.asarray(target, dtype=float)
        out.append((np.asarray(density(base + eps * d)) - np.asarray(density(base - eps * d))) / (2 * eps))
    return out


# ----- influence functions and standard errors -----------------------------------------------------------------------
def point_influence(derivative) -> np.ndarray:
    """psi_z at the sample points, for SHAPE at a point z: Delta_z centred at its mean over the sample points.
    `derivative` has one row per sample point."""
    derivative = np.asarray(derivative)
    return derivative - derivative.mean(0)


def group_influence(derivative, density, member) -> np.ndarray:
    """psi_S at the sample points, for the value n^{-1} sum_{j in S} phi(z_j) that SHAPE gives to the group S.

    `density` is SHAPE at the sample points and `derivative` is Delta_S, both of the same shape with one row per
    sample point, and `member` is the indicator of S. The group must be defined by a property of the data points,
    such as a label, so that a new sample would have its own members; for SHAPE at one sample point use
    `point_influence`, which this formula does not reduce to.
    """
    density, derivative = np.asarray(density), np.asarray(derivative)
    if density.shape != derivative.shape:
        raise ValueError(f"density has shape {density.shape} and derivative {derivative.shape}; they must agree")
    member = np.asarray(member, dtype=float).reshape((-1,) + (1,) * (density.ndim - 1))
    psi = member * density + derivative
    return psi - psi.mean(0)


def standard_error(psi, clusters=None) -> np.ndarray:
    """Standard error of an estimate from its influence function at the n sample points (first axis).

    For independent points it is sqrt(mean_j psi(z_j)^2 / n). With `clusters`, one label for each point, points
    with the same label may be dependent and the clusters are taken as independent: the standard error is
    sqrt(sum over clusters of (sum of psi in the cluster)^2) / n.
    """
    psi = np.asarray(psi, dtype=float)
    n = len(psi)
    if clusters is None:
        return np.sqrt((psi ** 2).mean(0) / n)
    labels, index = np.unique(np.asarray(clusters), return_inverse=True)
    count = len(labels)
    totals = np.zeros((count,) + psi.shape[1:])
    np.add.at(totals, index.reshape(-1), psi)
    return np.sqrt(((totals / (n / count)) ** 2).mean(0) / count)
