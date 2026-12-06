"""High-budget reference for the finite-sample Shapley values of one sample: one chunk of permutation sampling.

All n + 1 prefixes of a permutation are fitted together: their second moments are cumulative sums, and one batched
eigendecomposition gives the spectrum of every prefix. The game is the one that the Monte Carlo estimators query in
run_accuracy.py. A chunk has its own seed, which does not depend on the game; the chunks of a sample are merged by
adding their sums and counts (summarize.py). Permutations alternate between two halves whose sums are stored
separately, so that the Monte Carlo variance of the merged estimate can be estimated from the difference of the halves.

Output: raw/simulation/reference/<game>/n<n>_rep<rep>_chunk<chunk>.npz with the sums (2, n) of marginal
contributions, the counts (2,) and the seconds.

Usage, from the repository root:
    python -m experiments.simulation.run_reference --game erm --n 400 --rep 0 --chunk 0
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from ..version import code_version
from . import config as C
from .common import RAW_DIR, cpu_model, warn_unless_single_thread


def prefix_marginals(st, X: np.ndarray, perm: np.ndarray, game, rk4_steps: int) -> np.ndarray:
    """Marginal contributions of the players along one permutation: entry perm[k] is
    U_n(perm[:k + 1]) - U_n(perm[:k])."""
    n, d = X.shape
    Z2 = X[perm, :, None] * X[perm, None, :] / n
    M = np.concatenate([np.zeros((1, d, d)), np.cumsum(Z2, axis=0)])      # second moments of the n + 1 prefixes
    L, V = np.linalg.eigh(M)
    U = np.einsum("dr,bdi->bri", st.Qr, V)
    c = np.einsum("r,bri->bi", st.sig_r, U * U)
    m = (np.arange(n + 1) / n)[:, None]
    a = st.fit_spectrum(np.maximum(L, 0.0), m, game, rk4_steps)
    out = np.empty(n)
    out[perm] = np.diff(st.utility_from_spectrum(a, c))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", choices=list(C.GAMES), required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--chunk", type=int, required=True)
    ap.add_argument("--perms", type=int, default=C.REFERENCE_PERMUTATIONS // C.REFERENCE_CHUNKS)
    ap.add_argument("--out", type=Path, default=RAW_DIR / "reference")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    path = args.out / args.game / f"n{args.n}_rep{args.rep}_chunk{args.chunk}.npz"
    if path.exists() and not args.force:
        print(f"{path} exists, skipping")
        return
    warn_unless_single_thread()
    st = C.setting()
    X = C.sample(st, args.n, args.rep)
    rng = np.random.default_rng([st.d, args.n, args.rep, args.chunk, C.REFERENCE_SEED_TAG])
    sums, counts = np.zeros((2, args.n)), np.zeros(2, dtype=int)
    t0 = time.perf_counter()
    for j in range(args.perms):
        sums[j % 2] += prefix_marginals(st, X, rng.permutation(args.n), C.GAMES[args.game], C.RK4_STEPS)
        counts[j % 2] += 1
    seconds = time.perf_counter() - t0
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, code_version=code_version(), game=args.game, n=args.n, rep=args.rep, chunk=args.chunk,
                        sums=sums, counts=counts, seconds=seconds, cpu=cpu_model())
    tmp.rename(path)
    print(f"{args.perms} permutations in {seconds:.1f}s")


if __name__ == "__main__":
    main()
