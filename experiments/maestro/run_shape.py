"""One run of Algorithm 2 for the output-layer gradient flow: SHAPE at every training excerpt, for each held-out set.

The base run uses unit weights. A reweighted run scales the weights of one composer group by 1 + eps; the central
difference between the runs with +eps and -eps estimates the derivative that enters the influence function of a
group value (analyze.py). The horizon T and the number of steps N are read from flow.json (flow_setup.py).

With --check nothing is computed: the exit status says whether the output of the requested run already exists
(0), is missing or incomplete (3), or exists but was computed from another sample, pretrained body, horizon, number
of steps or reweighting (4). An output whose density array is not the one that its record describes is incomplete.
run_all.sh uses it to decide which runs to skip.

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
from .common import DATA_DIR, density_fingerprint, inputs_record, setup_determinism
from .output_layer import setup

MISSING, STALE = 3, 4


def output_state(out: Path, request: dict) -> int:
    """0 if the record of the run agrees with the request and its density array is the one that the record
    describes, STALE if the record is that of another request, and MISSING otherwise: a file is absent or cannot be
    read, or the array is another one."""
    record, density = out.with_suffix(".json"), out.with_suffix(".phi.npy")
    if not (record.exists() and density.exists()):
        return MISSING
    try:
        with open(record) as f:
            made = json.load(f)
    except json.JSONDecodeError:
        return MISSING
    if any(made.get(key) != value for key, value in request.items()):
        return STALE
    try:
        return 0 if made.get("density") == density_fingerprint(np.load(density)) else MISSING
    except (ValueError, OSError, EOFError):                  # the array file is cut short or is not an array
        return MISSING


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
    ap.add_argument("--check", action="store_true", help="compute nothing; report the state of the output (see above)")
    args = ap.parse_args()

    with open(args.flow) as f:
        flow = json.load(f)
    inputs = inputs_record(args.data_dir, args.body)
    if {k: flow.get(k) for k in inputs} != inputs:
        raise SystemExit(f"{args.flow} was not made for this sample and this pretrained body; run flow_setup.py first")
    T, N = flow["T"], args.steps or flow["N"]
    if args.check:
        raise SystemExit(output_state(args.out, {**inputs, "T": T, "N": N, "reweight_group": args.reweight_group,
                                                 "eps": args.eps}))
    setup_determinism()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sample, layer, theta0, train_rows, heldout_rows = setup(device, args.body, args.data_dir)
    m = torch.ones(len(train_rows), device=device)
    if args.reweight_group >= 0:
        in_group = torch.as_tensor(sample.excerpt_group == args.reweight_group, device=device)
        m = torch.where(in_group, 1.0 + args.eps, 1.0)
    print(f"n = {len(train_rows)}, T = {T}, N = {N}, h = {T / N:.6f}, h * bound = {T / N * flow['curvature_bound']:.3f}",
          flush=True)
    res = shape_gradient_flow(layer, theta0, train_rows, m, heldout_rows, T, N, log_every=args.log_every)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    phi = res.pop("phi")
    np.save(args.out.with_suffix(".phi.npy"), phi)
    res.update({"code_version": code_version(), **inputs, "density": density_fingerprint(phi),
                "reweight_group": args.reweight_group, "eps": args.eps, "torch": torch.__version__,
                "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"})
    with open(args.out.with_suffix(".json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
