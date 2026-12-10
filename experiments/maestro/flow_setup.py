"""Fix the discretization of the gradient flow and record the training curve of the output layer.

The horizon T is a design constant. The number of steps N is the smallest multiple of 500 for which the step size
h = T / N does not exceed 1 / L, where L is the curvature bound of output_layer.curvature_bound; gradient descent
is then stable along any trajectory. The result is written to flow.json and read by every run of run_shape.py,
so that all runs use the same h.

The script also trains the output layer once, without the backward pass, to twice the horizon, and records the
held-out log-likelihoods along the way (training_curve.csv). This shows where T lies on the training curve; it does
not enter the estimates.

Usage, from the repository root:
    python -m experiments.maestro.flow_setup --body raw/maestro/pretrain/body.pt --out results/maestro
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch

from ..version import code_version
from .algorithm2 import flow_model
from .common import DATA_DIR, eval_ll, inputs_record, setup_determinism
from .output_layer import curvature_bound, setup, top_eigenvalue

HORIZON = 50.0
STEP_MULTIPLE = 500


def steps_for(T: float, bound: float, multiple: int = STEP_MULTIPLE) -> int:
    return multiple * math.ceil(T * bound / multiple)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--body", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--T", type=float, default=HORIZON)
    args = ap.parse_args()

    setup_determinism()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sample, layer, theta0, train_rows, heldout_rows = setup(device, args.body, args.data_dir)
    bound = curvature_bound(layer, train_rows)
    N = steps_for(args.T, bound)
    h = args.T / N
    ones = torch.ones(len(train_rows), device=device)

    def evaluate(theta: torch.Tensor) -> dict[str, float]:
        out = {f"heldout_{u}": float(eval_ll(layer, theta, rows).mean()) for u, rows in heldout_rows.items()}
        out["train"] = float(eval_ll(layer, theta, train_rows).mean())
        return out

    record_at = sorted({0, 10, 30, 100, 300} | set(range(N // 10, 2 * N + 1, N // 10)))
    rows = [{"step": 0, "time": 0.0, **evaluate(theta0)}]
    model = flow_model(layer, theta0, train_rows, ones, {})
    theta = theta0.clone()
    for k in range(1, 2 * N + 1):
        theta = model.step(theta, h)
        if k in record_at:
            rows.append({"step": k, "time": k * h, **evaluate(theta)})
            print(rows[-1], flush=True)
        if k == N:
            lam_T = top_eigenvalue(layer, theta, train_rows)
    flow = {"code_version": code_version(), **inputs_record(args.data_dir, args.body),
            "T": args.T, "N": N, "h": h, "curvature_bound": bound, "h_times_bound": h * bound,
            "top_eigenvalue_at_start": top_eigenvalue(layer, theta0, train_rows), "top_eigenvalue_at_T": lam_T,
            "train_excerpts": len(train_rows), "parameters": layer.size,
            "heldout_excerpts": {u: len(r) for u, r in heldout_rows.items()}, "torch": torch.__version__}
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "flow.json", "w") as f:
        json.dump(flow, f, indent=1)
    with open(args.out / "training_curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(flow, indent=1))


if __name__ == "__main__":
    main()
