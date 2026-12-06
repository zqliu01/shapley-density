"""SHAPE: Algorithms 1 and 2 of the paper, written against a model that supplies their operations.

The operations are the methods of `Model` (shapley_density.model), where each is described. `AutodiffModel`
supplies them for any differentiable loss. A problem with more structure can override some of them or supply its
own: the algorithms are unchanged, and only the cost of each operation differs.
"""

from __future__ import annotations

import time

import numpy as np

from .model import ERM_OPERATIONS, FLOW_OPERATIONS, require


def add_scaled(total: list | None, terms: list, c: float) -> list:
    """total + c * terms, entry by entry. `total` is None before the first term and is updated in place after."""
    if total is None:
        return [c * term for term in terms]
    for j, term in enumerate(terms):
        total[j] += c * term
    return total


def run_forward(advance, state, steps: int, segment: int | None, keep=lambda state: state) -> tuple:
    """`steps` applications of `advance`, starting from `state`. Returns the last state and what a backward pass
    needs: the states kept on the way (the first one and, with `segment` = s, every s-th one, each passed through
    `keep`), and the whole path when `segment` is None."""
    if segment is not None and segment < 1:
        raise ValueError("segment must be a positive number of steps")
    kept = {0: keep(state)}
    path = [state] if segment is None else None
    for k in range(steps):
        state = advance(state)
        if path is not None:
            path.append(state)
        elif (k + 1) % segment == 0 and k + 1 < steps:
            kept[k + 1] = keep(state)
    return state, kept, path


def stretches(advance, kept: dict, path: list | None, steps: int, segment: int | None, restore=lambda state: state):
    """The path of `run_forward` from its end to its start, one stretch at a time: yields (a, b, [state_a, ...,
    state_b]). The whole path is one stretch when it was kept; otherwise each stretch is recomputed from the state
    kept at a, so that only one stretch is in memory at a time."""
    for a in reversed(sorted(kept)):
        b = steps if segment is None else min(a + segment, steps)
        if path is None:
            stretch = [restore(kept[a])]
            for _ in range(a, b):
                stretch.append(advance(stretch[-1]))
        else:
            stretch = path
        yield a, b, stretch


def gradient_flow(model, horizon: float, steps: int, segment: int | None = None, log_every: int = 0) -> dict:
    """Algorithm 2: SHAPE for the gradient flow stopped at `horizon`, along `steps` steps of gradient descent.

    With step size h = horizon / steps,
      forward    theta_{k+1} = theta_k - h grad L(theta_k),                                  k = 0, ..., steps - 1;
      backward   xi_steps = 0,  xi_k = xi_{k+1} - h H(theta_{k+1}) xi_{k+1} + grad E(theta_{k+1}) / (k + 1);
      output     phi(z) = -h sum_k <xi_k, grad l(z, theta_k)>.
    The backward pass needs the trajectory in reverse. With `segment` unset the whole trajectory is kept; with
    `segment` = s only every s-th parameter is kept and each stretch is recomputed when the recursion reaches it, so
    that memory does not grow with the number of steps.

    Returns the density (`model.result`), the last parameter, G = sum_k E(theta_{k+1}) / (k + 1) for each utility
    (the quantity whose derivative in the weight of a group of points is the value of the group; None if the model
    gives no utility values), and the seconds of the two passes.
    """
    require(model, FLOW_OPERATIONS, "gradient_flow")
    h = horizon / steps

    def advance(theta):
        return model.step(theta, h)

    start = time.time()
    theta, kept, path = run_forward(advance, model.initial(), steps, segment, model.store)
    if not model.finite(theta):
        raise FloatingPointError("the gradient descent run diverged")
    model.sync()
    forward_seconds = time.time() - start

    start = time.time()
    xi = model.zero_directions()
    density, G = None, None
    for a, b, stretch in stretches(advance, kept, path, steps, segment, model.load):     # theta_a, ..., theta_b
        for k in range(b - 1, a - 1, -1):
            theta_next = stretch[k + 1 - a]
            if k + 1 < steps:                                      # xi_steps = 0
                for j, product in enumerate(model.hessian_products(theta_next, xi)):
                    xi[j] -= h * product
            gradients, values = model.utility_gradients(theta_next)
            for j, gradient in enumerate(gradients):
                xi[j] += gradient / (k + 1)
            if values is not None:
                G = (0.0 if G is None else G) + np.asarray(values, dtype=float) / (k + 1)
            density = add_scaled(density, model.pairings(stretch[k - a], xi), -h)
            if log_every and k % log_every == 0:
                print(f"  backward step {k}/{steps} ({time.time() - start:.0f}s)", flush=True)
        del stretch
    model.sync()
    return {"density": model.result(density), "theta": theta, "G": G, "horizon": horizon, "steps": steps, "h": h,
            "seconds": {"forward": forward_seconds, "backward": time.time() - start}}


def quadrature(nodes: int, scale: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The nodes t_k in (0, 1) and the weights of the rule with which Algorithm 1 integrates over t.

    With `scale` None, the Gauss-Legendre rule on [0, 1]. With `scale` = c > 0, the same rule in s after the change
    of variable t = c (exp(B s) - 1), B = log(1 + 1 / c), of Algorithm 1 in the paper: the nodes are
    c (exp(B s_k) - 1) and the weights are those of the plain rule times c B exp(B s_k). The smaller c, the more
    nodes lie near t = 0; as c grows the rule tends to the plain one.
    """
    x, w = np.polynomial.legendre.leggauss(nodes)
    s, w = (x + 1) / 2, w / 2
    if scale is None:
        return s, w
    if not scale > 0:
        raise ValueError("scale must be positive")
    B = np.log1p(1 / scale)
    return scale * np.expm1(B * s), w * scale * B * np.exp(B * s)


def erm(model, penalty: float, nodes: int = 64, scale: float | None = None) -> dict:
    """Algorithm 1: SHAPE for penalized risk minimization.

    The Shapley density is the integral over t in (0, 1) of -<a_t, grad l(z, theta_t)>, where theta_t minimizes
    t * risk + penalty / 2 * ||theta - theta_0||^2 and a_t = (t H(theta_t) + penalty I)^{-1} grad E(theta_t). The
    integral is computed with a Gauss-Legendre rule of `nodes` nodes (`quadrature`), and each fit starts from the
    previous one.

    By default the rule is applied directly in t. With `scale` = c it is applied after the change of variable of
    Algorithm 1, which helps when the penalty is small relative to the curvature of the risk: the integrand then
    varies fast near t = 0, on the scale penalty / curvature, and the paper takes c of that size, with the largest
    eigenvalue of the Hessian of the risk at the fit of the whole sample as the curvature.
    """
    require(model, ERM_OPERATIONS, "erm")
    ts, weights = quadrature(nodes, scale)
    theta = model.initial()
    density = None
    for t, weight in zip(ts, weights):
        theta = model.fit(float(t), penalty, theta)
        gradients, _ = model.utility_gradients(theta)
        a = model.solve(theta, float(t), penalty, gradients)
        density = add_scaled(density, model.pairings(theta, a), -weight)
    return {"density": model.result(density), "penalty": penalty, "nodes": nodes, "scale": scale}
