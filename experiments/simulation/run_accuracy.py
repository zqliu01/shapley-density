"""One task of the accuracy study: one method on one sample of one game.

    --method shape         SHAPE at the sample points (Algorithm 1 for PRM, Algorithm 2 for gradient flow), once
                           alone and once together with its standard errors;
    --method <estimator>   a Monte Carlo estimator of the finite-sample Shapley value, at every budget.

Each task runs one game on its own, so the recorded wall-clock time is the cost of that method for that game. The
output, raw/simulation/accuracy/<game>/n<n>_rep<rep>_<method>.npz, holds the estimates on the scale of the Shapley
density (n times the estimated Shapley values for the Monte Carlo estimators), the seconds and the numbers of utility
evaluations. A task whose output exists is skipped.

Usage, from the repository root:
    python -m experiments.simulation.run_accuracy --game erm --n 400 --rep 0 --method shape
    python -m experiments.simulation.run_accuracy --game flow --n 400 --rep 0 --method permutation
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from ..version import code_version
from . import config as C
from .common import RAW_DIR, cpu_model, warn_unless_single_thread


def run_shape(st, X: np.ndarray, game_name: str, repeats: int = 5) -> dict:
    """SHAPE takes milliseconds, so its first call is dominated by one-time costs of the numerical libraries. The
    first call is recorded as `seconds`, and the median of `repeats` further calls as `seconds_repeated`."""
    game, knob, scale = C.GAMES[game_name], C.SHAPE_KNOB[game_name], C.SHAPE_SCALE[game_name]
    times = []
    for _ in range(1 + repeats):
        t0 = time.perf_counter()
        estimate = st.evaluate(st.shape(X, game, knob, scale), X)
        times.append(time.perf_counter() - t0)
    t0 = time.perf_counter()
    estimate_se, se, _ = st.shape_se(X, game, knob, scale=scale)
    seconds_with_se = time.perf_counter() - t0
    return {"estimate": estimate, "seconds": times[0], "seconds_repeated": float(np.median(times[1:])),
            "estimate_with_se": estimate_se, "se": se, "seconds_with_se": seconds_with_se, "knob": knob}


def run_monte_carlo(st, X: np.ndarray, game_name: str, method: str, rep: int, budgets) -> dict:
    from ..baselines import run_estimator

    n = len(X)
    utility = st.coalition_utility(X, C.GAMES[game_name], rk4_steps=C.RK4_STEPS)
    out = {k: [] for k in ("estimate", "seconds", "utility_seconds", "queries")}
    for mult in budgets:
        res = run_estimator(method, utility, n, int(round(mult * n)), seed=rep)
        for k in out:
            out[k].append(res[k])
        print(f"{method} m/n = {mult:g}: {res['seconds']:.1f}s, {res['queries']} evaluations", flush=True)
    return {"estimate": np.array(out["estimate"]), "seconds": np.array(out["seconds"]),
            "utility_seconds": np.array(out["utility_seconds"]), "queries": np.array(out["queries"]),
            "budget_mult": np.array(budgets, dtype=float)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", choices=list(C.GAMES), required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--method", choices=["shape", *C.METHODS], required=True)
    ap.add_argument("--budgets", type=float, nargs="+", default=list(C.BUDGETS))
    ap.add_argument("--out", type=Path, default=RAW_DIR / "accuracy")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    path = args.out / args.game / f"n{args.n}_rep{args.rep}_{args.method}.npz"
    if path.exists() and not args.force:
        print(f"{path} exists, skipping")
        return
    warn_unless_single_thread()
    st = C.setting()
    X = C.sample(st, args.n, args.rep)
    if args.method == "shape":
        res = run_shape(st, X, args.game)
    else:
        res = run_monte_carlo(st, X, args.game, args.method, args.rep, args.budgets)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, code_version=code_version(), game=args.game, n=args.n, rep=args.rep, method=args.method,
                        cpu=cpu_model(), **res)
    tmp.rename(path)


if __name__ == "__main__":
    main()
