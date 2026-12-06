"""Inference study: SHAPE and its standard error at the fixed points, over a block of replications.

The points are fixed in advance and are not part of the sample (config.FIXED_POINTS). Replication r uses sample r
of the accuracy study's sampling scheme. The standard errors come from the exact route of the package, one target
for each point (`shape_se_targets`). Output: raw/simulation/inference/<game>/n<n>_reps<a>-<b>.npz with the
estimates and standard errors, both (replications, points).

Usage, from the repository root:
    python -m experiments.simulation.run_inference --game erm --n 400 --reps 0 50
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from ..version import code_version
from . import config as C
from .common import RAW_DIR, cpu_model, warn_unless_single_thread


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", choices=list(C.GAMES), required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--reps", type=int, nargs=2, required=True, metavar=("FIRST", "END"))
    ap.add_argument("--out", type=Path, default=RAW_DIR / "inference")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    path = args.out / args.game / f"n{args.n}_reps{args.reps[0]}-{args.reps[1]}.npz"
    if path.exists() and not args.force:
        print(f"{path} exists, skipping")
        return
    warn_unless_single_thread()
    st = C.setting()
    game, knob, scale = C.GAMES[args.game], C.SHAPE_KNOB[args.game], C.SHAPE_SCALE[args.game]
    Z = C.fixed_points(st)
    reps = np.arange(*args.reps)
    estimate, se = np.empty((len(reps), len(Z))), np.empty((len(reps), len(Z)))
    t0 = time.perf_counter()
    for i, r in enumerate(reps):
        estimate[i], se[i], _ = st.shape_se_targets(C.sample(st, args.n, int(r)), game, knob, Z, scale)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, code_version=code_version(), game=args.game, n=args.n, reps=reps, estimate=estimate, se=se,
                        points=np.array([p[0] for p in C.FIXED_POINTS]), seconds=time.perf_counter() - t0,
                        cpu=cpu_model())
    tmp.rename(path)
    print(f"{len(reps)} replications in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
