"""Pretrain the Music Transformer on the pretraining pool.

The layers below the output layer are afterwards frozen and serve as a fixed feature map in the application
(output_layer.py); the pretrained output layer itself is discarded. Training uses Adam and stops once the mean
log-likelihood on the validation part of the pool has not improved for `--patience` epochs; the parameters of the best
epoch are kept. The training sample and the held-out sets of the application are not used here.

Usage, from the repository root:
    python -m experiments.maestro.pretrain --out raw/maestro/pretrain
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from ..version import code_version
from .common import DATA_DIR, eval_ll, make_model, setup_determinism


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--max-epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    setup_determinism()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z = np.load(args.data_dir / "pretrain.npz")
    x_fit = torch.as_tensor(z["x_fit"].astype(np.int64), device=device)
    x_valid = torch.as_tensor(z["x_valid"].astype(np.int64), device=device)
    _, flat, theta = make_model(args.seed, device)
    p = theta.clone().requires_grad_(True)
    opt = torch.optim.Adam([p], lr=args.lr, betas=(0.9, 0.98), eps=1e-8)
    rng = np.random.default_rng(args.seed)
    ones = torch.ones(args.batch, device=device)
    steps = len(x_fit) // args.batch
    args.out.mkdir(parents=True, exist_ok=True)

    def validate() -> float:
        return float(eval_ll(flat, p.detach(), x_valid).mean())

    log = {"config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
           "fit_excerpts": len(x_fit), "valid_excerpts": len(x_valid), "steps_per_epoch": steps,
           "parameters": int(theta.numel()), "code_version": code_version(), "device": str(device), "torch": torch.__version__,
           "epochs": [{"epoch": 0, "valid_ll": validate()}]}
    best_ll, best_epoch = -math.inf, 0
    t0 = time.time()
    for epoch in range(1, args.max_epochs + 1):
        perm = rng.permutation(len(x_fit))
        total = 0.0
        for s in range(steps):
            idx = torch.as_tensor(perm[s * args.batch : (s + 1) * args.batch], device=device)
            opt.zero_grad()
            loss = flat.batch_loss(p, x_fit[idx], ones)
            loss.backward()
            opt.step()
            total += loss.item()
        if not math.isfinite(total):
            raise FloatingPointError(f"training diverged in epoch {epoch}")
        valid = validate()
        log["epochs"].append({"epoch": epoch, "fit_loss": total / steps, "valid_ll": valid,
                              "seconds": time.time() - t0})
        print(f"epoch {epoch}: fit loss {total / steps:.4f}, validation log-likelihood {valid:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if valid > best_ll:
            best_ll, best_epoch = valid, epoch
            torch.save(p.detach().cpu(), args.out / "body.pt")
        elif epoch - best_epoch >= args.patience:
            break
    log.update({"best_epoch": best_epoch, "best_valid_ll": best_ll, "epochs_run": epoch,
                "seconds": time.time() - t0})
    with open(args.out / "pretrain_log.json", "w") as f:
        json.dump(log, f, indent=1)
    print(f"kept epoch {best_epoch} (validation log-likelihood {best_ll:.4f}) of {epoch}")


if __name__ == "__main__":
    main()
