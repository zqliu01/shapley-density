"""One run of Algorithm 2 for the output-layer gradient flow: SHAPE at every training excerpt, for each held-out set.

The base run uses unit weights. A reweighted run scales the weights of one composer group by 1 + eps; the central
difference between the runs with +eps and -eps estimates the derivative that enters the influence function of a
group value (analyze.py). The horizon T and the number of steps N are read from flow.json (flow_setup.py).

Usage, from the repository root:
    python -m experiments.maestro.run_shape --body raw/maestro/pretrain/body.pt --flow results/maestro/flow.json \\
        --out results/maestro/runs/base
    python -m experiments.maestro.run_shape ... --reweight-group 0 --eps 0.05 --out results/maestro/runs/g0_plus
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..version import code_version
from .algorithm2 import shape_gradient_flow
from .common import DATA_DIR, setup_determinism
from .output_layer import setup


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--body", type=Path, required=True)
    ap.add_argument("--flow", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out", type=Path, required=True, help="output stem; writes <stem>.phi.npy and <stem>.json")
    ap.add_argument("--reweight-group", type=int, default=-1, help="index of the group whose weights are scaled")
    ap.add_argument("--eps", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=0, help="override N, e.g. 2N for the half-step check")
    ap.add_argument("--log-every", type=int, default=250)
    args = ap.parse_args()

    setup_determinism()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(args.flow) as f:
        flow = json.load(f)
    T, N = flow["T"], args.steps or flow["N"]
    sample, layer, theta0, train_rows, heldout_rows = setup(device, args.body, args.data_dir)
    m = torch.ones(len(train_rows), device=device)
    if args.reweight_group >= 0:
        in_group = torch.as_tensor(sample.excerpt_group == args.reweight_group, device=device)
        m = torch.where(in_group, 1.0 + args.eps, 1.0)
    print(f"n = {len(train_rows)}, T = {T}, N = {N}, h = {T / N:.6f}, h * bound = {T / N * flow['curvature_bound']:.3f}",
          flush=True)
    res = shape_gradient_flow(layer, theta0, train_rows, m, heldout_rows, T, N, log_every=args.log_every)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out.with_suffix(".phi.npy"), res.pop("phi"))
    res.update({"code_version": code_version(), "reweight_group": args.reweight_group, "eps": args.eps, "torch": torch.__version__,
                "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"})
    with open(args.out.with_suffix(".json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
