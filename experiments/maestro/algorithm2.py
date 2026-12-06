"""Algorithm 2 of the paper for the application: SHAPE for the gradient flow of the output layer.

The algorithm itself is shapley_density.gradient_flow. `flow_model` describes the training problem to it: the
weighted training loss L(theta) = mean_i m_i l(z_i, theta), the loss of each training excerpt, and one utility for
each held-out set, its mean log-likelihood. The weights m_i are 1 for SHAPE itself; scaling the weights of a group
by 1 +- eps gives the reweighted runs from which the standard errors are computed (analyze.py). The trajectory is
kept at every 50th step and recomputed stretch by stretch in the backward pass, so that memory does not grow with
the number of steps.

The returned G = sum_k E(theta_{k+1}) / (k + 1) is the quantity that the algorithm differentiates: the value of a
group S, n^{-1} sum_{j in S} phi(z_j), is the derivative of G in the weight of S, which
tests/test_maestro_algorithm2.py and the end-to-end check of analyze.py verify.
"""

from __future__ import annotations

import torch
from shapley_density import AutodiffModel, gradient_flow

from .common import eval_ll

SEGMENT = 50


def flow_model(flat, theta0: torch.Tensor, train_x: torch.Tensor, m: torch.Tensor,
               evals: dict[str, torch.Tensor]) -> AutodiffModel:
    """flat exposes window_ll(theta, x) and batch_loss(theta, x, m); train_x and the values of evals are whatever
    these accept as a set of excerpts (token arrays for the full model, row indices for the output layer)."""
    return AutodiffModel(
        theta0,
        risk=lambda th: flat.batch_loss(th, train_x, m),
        point_losses=lambda th, i, j: -flat.window_ll(th, train_x[i:j]),
        n_points=len(train_x),
        utilities={u: (len(x), lambda th, i, j, x=x: flat.window_ll(th, x[i:j])) for u, x in evals.items()},
    )


def shape_gradient_flow(flat, theta0: torch.Tensor, train_x: torch.Tensor, m: torch.Tensor,
                        evals: dict[str, torch.Tensor], T: float, N: int, segment: int = SEGMENT,
                        log_every: int = 0) -> dict:
    """Runs Algorithm 2 and returns phi, an (n, U) array with one column per evaluation, and diagnostics."""
    res = gradient_flow(flow_model(flat, theta0, train_x, m, evals), T, N, segment=segment, log_every=log_every)
    names = list(evals)
    E0 = {u: float(eval_ll(flat, theta0, x).mean()) for u, x in evals.items()}
    EN = {u: float(eval_ll(flat, res["theta"], x).mean()) for u, x in evals.items()}
    return {"phi": res["density"], "evaluations": names, "T": T, "N": N, "h": res["h"],
            "E0": E0, "EN": EN, "gain": {u: EN[u] - E0[u] for u in names}, "G": dict(zip(names, res["G"].tolist())),
            "seconds": res["seconds"]}
