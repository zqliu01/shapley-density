"""The learning procedure of the application: gradient flow on the output layer of a pretrained Music Transformer.

The layers below the output layer are pretrained on a disjoint pool (pretrain.py) and frozen, so each of the 256
positions of an excerpt has a fixed feature vector f in R^512. The parameter theta = (W, b) is the output layer,
which maps f to logits over the 390 tokens. It starts from theta_0 = 0, where the prediction is uniform, and is
trained by full-batch gradient descent, the discretization of the gradient flow. The training loss is softmax
regression on fixed features and therefore convex.

Excerpts are referred to by row indices into one feature bank that holds the training excerpts followed by each
held-out set.
"""

from __future__ import annotations

from pathlib import Path

import torch

from .common import DATA_DIR, Sample, hvp, load_sample, make_model


class OutputLayer:
    """Softmax regression on frozen features; same interface as common.Flat."""

    def __init__(self, feats: torch.Tensor, targets: torch.Tensor, vocab: int) -> None:
        self.feats, self.targets = feats, targets       # (rows, positions, d) and (rows, positions)
        self.d, self.vocab = feats.shape[-1], vocab
        self.size = vocab * self.d + vocab

    def window_ll(self, theta: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        W = theta[: self.vocab * self.d].view(self.vocab, self.d)
        b = theta[self.vocab * self.d :]
        logp = torch.log_softmax(self.feats[rows] @ W.T + b, dim=-1)
        return logp.gather(2, self.targets[rows].unsqueeze(-1)).squeeze(-1).mean(1)

    def batch_loss(self, theta: torch.Tensor, rows: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return -(m * self.window_ll(theta, rows)).mean()


@torch.no_grad()
def build_features(model, xs: list[torch.Tensor], chunk: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Features of the frozen layers at every position of every excerpt, and the next-event targets."""
    feats, targets = [], []
    for x in xs:
        for i in range(0, len(x), chunk):
            xb = x[i : i + chunk]
            feats.append(model.features(xb[:, :-1]))
            targets.append(xb[:, 1:])
    return torch.cat(feats), torch.cat(targets)


def setup(device: torch.device, body_path: Path, data_dir: Path = DATA_DIR):
    """Loads the sample and the pretrained parameters and builds the feature bank.

    Returns (sample, layer, theta0, train_rows, heldout_rows): the output-layer model, its zero starting point,
    and the row indices of the training excerpts and of each held-out set.
    """
    sample: Sample = load_sample(device, data_dir)
    model, flat, _ = make_model(0, device)
    theta_body = torch.load(body_path, map_location=device)
    with torch.no_grad():
        for name, value in flat.unflatten(theta_body.to(torch.float32)).items():
            model.get_parameter(name).copy_(value)
    names = list(sample.heldout)
    feats, targets = build_features(model, [sample.train_x] + [sample.heldout[u] for u in names])
    layer = OutputLayer(feats, targets, model.Wout.out_features)
    n = len(sample.train_x)
    rows, start = {}, n
    for u in names:
        rows[u] = torch.arange(start, start + len(sample.heldout[u]), device=device)
        start += len(sample.heldout[u])
    theta0 = torch.zeros(layer.size, device=device, dtype=feats.dtype)
    return sample, layer, theta0, torch.arange(n, device=device), rows


def curvature_bound(layer: OutputLayer, train_rows: torch.Tensor) -> float:
    """Upper bound on the largest eigenvalue of the Hessian of the training loss, valid at every theta.

    The Hessian of the softmax log-likelihood in the logits is bounded by I / 2, so the Hessian in theta is at most
    half the largest eigenvalue of the second-moment matrix of the features (with the constant 1 for the bias).
    """
    F = layer.feats[train_rows].reshape(-1, layer.d).double()
    F = torch.cat([F, torch.ones(len(F), 1, dtype=F.dtype, device=F.device)], dim=1)
    return 0.5 * float(torch.linalg.eigvalsh(F.T @ F / len(F))[-1])


def top_eigenvalue(layer: OutputLayer, theta: torch.Tensor, train_rows: torch.Tensor, iters: int = 30) -> float:
    """Largest eigenvalue of the Hessian of the training loss at theta, by power iteration."""
    m = torch.ones(len(train_rows), device=theta.device, dtype=theta.dtype)
    v = torch.randn(theta.shape, device=theta.device, dtype=theta.dtype,
                    generator=torch.Generator(device=theta.device).manual_seed(0))
    v /= v.norm()
    lam = 0.0
    for _ in range(iters):
        hv = hvp(layer, theta, train_rows, m, [v])[0]
        lam = float(v @ hv)
        v = hv / hv.norm()
    return lam
