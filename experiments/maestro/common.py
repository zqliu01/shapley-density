"""Shared utilities of the MAESTRO application: data, flat parameters, losses and derivatives.

Parameters are handled as one flat vector theta, so that the backward recursion of Algorithm 2 and its inner products
are plain vector operations. Conventions follow the paper: the per-excerpt loss is l(z, theta) = -log-likelihood
(averaged over the 256 predicted events), and an evaluation E(theta) is a mean log-likelihood, so E increases as the
model improves.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call

from .model import MusicTransformer

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "maestro"


# ---------------------------------------------------------------- what a result was computed from
# flow_setup.py and every run of run_shape.py record the fingerprints of the sample and of the pretrained body they
# used, and a run also that of the density array it writes next to its record. analyze.py summarizes runs only if
# all of them, and the flow settings, record the sample in data/maestro and one body, and if every array is the one
# of its record, so that results of different samples, bodies or runs are never combined. The records that the
# repository ships were made before these fields existed; the fields were added to them afterwards, from the sample,
# the body and the arrays of those runs.
def _digest(arrays: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for name in sorted(arrays):
        a = np.ascontiguousarray(arrays[name])
        digest.update(f"{name} {a.dtype.str} {a.shape}".encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def sample_fingerprint(data_dir: Path = DATA_DIR) -> str:
    """SHA-256 of the arrays of sample.npz: the training excerpts with their compositions and groups, and the
    held-out sets."""
    z = np.load(data_dir / "sample.npz")
    return _digest({name: z[name] for name in z.files})


def body_fingerprint(body_path: Path) -> str:
    """SHA-256 of the pretrained parameters in the file that pretrain.py writes."""
    return _digest({"body": torch.load(body_path, map_location="cpu").numpy()})


def density_fingerprint(phi: np.ndarray) -> str:
    """SHA-256 of the density array of a run."""
    return _digest({"density": phi})


def inputs_record(data_dir: Path, body_path: Path) -> dict[str, str]:
    return {"sample": sample_fingerprint(data_dir), "body": body_fingerprint(body_path)}


def setup_determinism() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@dataclass
class Sample:
    train_x: torch.Tensor             # (n, 257) long, the training excerpts
    train_composition: np.ndarray     # (n,) composition id of each excerpt
    composition_group: np.ndarray     # (number of compositions,) group id of each composition
    group_names: list[str]
    heldout: dict[str, torch.Tensor]  # composer -> (m, 257) long
    summary: dict

    @property
    def excerpt_group(self) -> np.ndarray:
        return self.composition_group[self.train_composition]


def load_sample(device: torch.device, data_dir: Path = DATA_DIR) -> Sample:
    z = np.load(data_dir / "sample.npz")
    with open(data_dir / "summary.json") as f:
        summary = json.load(f)

    def to(a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(a.astype(np.int64), device=device)

    heldout = {k[len("heldout_"):]: to(z[k]) for k in z.files if k.startswith("heldout_")}
    return Sample(to(z["train_x"]), z["train_composition"], z["composition_group"], summary["group_names"], heldout,
                  summary)


class Flat:
    """Maps a flat parameter vector to the named parameters of the Music Transformer."""

    def __init__(self, model: MusicTransformer) -> None:
        self.model = model
        self.names = [n for n, _ in model.named_parameters()]
        self.shapes = [p.shape for _, p in model.named_parameters()]
        self.numels = [p.numel() for _, p in model.named_parameters()]
        self.buffers = dict(model.named_buffers())
        self.size = sum(self.numels)

    def flatten(self) -> torch.Tensor:
        return torch.cat([p.detach().reshape(-1) for p in self.model.parameters()])

    def unflatten(self, theta: torch.Tensor) -> dict[str, torch.Tensor]:
        parts = torch.split(theta, self.numels)
        return {n: t.view(s) for n, t, s in zip(self.names, parts, self.shapes)}

    def window_ll(self, theta: torch.Tensor, xw: torch.Tensor) -> torch.Tensor:
        """Log-likelihood of each excerpt in xw (B, 257), averaged over its 256 predicted events."""
        x, y = xw[:, :-1], xw[:, 1:]
        logits = functional_call(self.model, (self.unflatten(theta), self.buffers), (x,))
        return torch.log_softmax(logits, dim=-1).gather(2, y.unsqueeze(-1)).squeeze(-1).mean(1)

    def batch_loss(self, theta: torch.Tensor, xw: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """Weighted training loss: mean over the batch of weight * (-log-likelihood)."""
        return -(m * self.window_ll(theta, xw)).mean()


def make_model(seed: int, device: torch.device, **kw) -> tuple[MusicTransformer, Flat, torch.Tensor]:
    torch.manual_seed(seed)
    model = MusicTransformer(**kw).to(device)
    model.eval()  # the model has no dropout; eval() only documents that the forward pass is deterministic
    flat = Flat(model)
    return model, flat, flat.flatten()


@torch.no_grad()
def eval_ll(flat, theta: torch.Tensor, xw: torch.Tensor, chunk: int = 64) -> torch.Tensor:
    """Log-likelihood of every excerpt in xw, computed in chunks."""
    return torch.cat([flat.window_ll(theta, xw[i : i + chunk]) for i in range(0, len(xw), chunk)])


def hvp(flat, theta: torch.Tensor, xw: torch.Tensor, m: torch.Tensor, vs: list[torch.Tensor]) -> list[torch.Tensor]:
    """Hessian of the weighted training loss at theta, times each vector in vs (double backward; the first
    backward pass is shared)."""
    th = theta.detach().requires_grad_(True)
    g = torch.autograd.grad(flat.batch_loss(th, xw, m), th, create_graph=True)[0]
    return [torch.autograd.grad(g @ v, th, retain_graph=j < len(vs) - 1)[0] for j, v in enumerate(vs)]
