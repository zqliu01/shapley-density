"""Stratified SVARM (Kolpaczki, Bengs, Muschalik and Hullermeier, "Approximating the Shapley value without marginal
contributions", AAAI 2024; Algorithm 2 with Algorithms 4-7 of its Appendix B), vectorized.

The Shapley value is phi_i = (1/n) sum_{l=0}^{n-1} (phi+_{i,l} - phi-_{i,l}), where the stratum phi+_{i,l} is the mean
worth of S + {i} and phi-_{i,l} the mean worth of S, over coalitions S of size l that do not contain i. Each evaluated
coalition A updates phi+_{i,|A|-1} for every i in A and phi-_{i,|A|} for every i outside A (Algorithm 4). The algorithm
  1. evaluates every coalition of size 1, n - 1 and n exactly (Algorithm 5; we also evaluate the empty coalition,
     whose worth the paper takes to be zero), which fixes the strata of sizes 0, 1, n - 2 and n - 1;
  2. warms up every other stratum with one coalition, slicing a random permutation for each size (Algorithms 6, 7);
  3. spends the remaining budget on coalitions whose size s in {2, ..., n - 2} is drawn from the distribution of
     the paper's equation (15), and which are uniform given their size.
Running sums and counts replace the paper's running means, which gives the same estimates.

    stratified_svarm(utility, n, budget, seed) -> (phi_hat, evaluations)
utility maps a (B, n) boolean matrix of coalitions to B worths. Returns None if the budget is below the
2n + 2 + 2 sum_{s=2}^{n-2} ceil(n / s) evaluations of steps 1 and 2.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from .common import BATCH


def warmup_cost(n: int) -> int:
    """Evaluations of the exact calculation (with the empty coalition) and of the two warm-ups."""
    return 2 * n + 2 + 2 * sum(math.ceil(n / s) for s in range(2, n - 1))


def size_distribution(n: int) -> np.ndarray:
    """P~ over s = 2, ..., n - 2 (equation (15) of the paper; natural logarithm)."""
    s = np.arange(2, n - 1, dtype=float)
    p = np.empty_like(s)
    if n % 2 == 0:
        H = np.sum(1.0 / np.arange(1, n // 2))                         # H_{n/2 - 1}
        nl = n * math.log(n)
        low, high, mid = s <= (n - 2) / 2, s > n / 2, s == n / 2
        p[low] = (nl - 1) / (2 * s[low] * nl * (H - 1))
        p[high] = (nl - 1) / (2 * (n - s[high]) * nl * (H - 1))
        p[mid] = 1 / nl
    else:
        H = np.sum(1.0 / np.arange(1, (n - 1) // 2 + 1))               # H_{(n-1)/2}
        low = s <= (n - 1) / 2
        p[low] = 1 / (2 * s[low] * (H - 1))
        p[~low] = 1 / (2 * (n - s[~low]) * (H - 1))
    return p / p.sum()                                                 # equal to 1 up to rounding


class _Strata:
    def __init__(self, n: int):
        self.n = n
        self.sum = np.zeros((2, n, n))                                 # [0]: phi+_{i,l}, [1]: phi-_{i,l}
        self.cnt = np.zeros((2, n, n))

    def _add(self, sign: int, players: np.ndarray, strata: np.ndarray, v: np.ndarray) -> None:
        flat = players * self.n + strata
        self.sum[sign] += np.bincount(flat, weights=v, minlength=self.n * self.n).reshape(self.n, self.n)
        self.cnt[sign] += np.bincount(flat, minlength=self.n * self.n).reshape(self.n, self.n)

    def update(self, Z: np.ndarray, v: np.ndarray, only: np.ndarray | None = None) -> None:
        """Algorithm 4 for each row of Z (worth v); with `only`, update only the players marked in it (warm-up)."""
        s = Z.sum(1)
        rows, cols = np.nonzero(Z if only is None else Z & only)
        self._add(0, cols, s[rows] - 1, v[rows])
        if only is None:
            rows, cols = np.nonzero(~Z)
            self._add(1, cols, s[rows], v[rows])

    def update_negative(self, Z: np.ndarray, v: np.ndarray, only: np.ndarray) -> None:
        """Warm-up of the negative strata: v is the worth of the complement of Z, credited to the players in `only`."""
        s = self.n - Z.sum(1)                                          # size of the evaluated coalition
        rows, cols = np.nonzero(only)
        self._add(1, cols, s[rows], v[rows])

    def estimate(self) -> np.ndarray:
        assert (self.cnt > 0).all(), "a stratum has no sample"
        means = self.sum / self.cnt
        return (means[0] - means[1]).sum(1) / self.n


def _warmup_blocks(n: int, rng: np.random.Generator):
    """For each size s, the blocks of a random permutation (Algorithms 6 and 7): coalition rows and the rows of the
    players to update (the whole block, or the leftover players of the last block, completed by random others)."""
    Zs, Os = [], []
    for s in range(2, n - 1):
        perm = rng.permutation(n)
        k = n // s
        Z = np.zeros((k + (n % s > 0), n), dtype=bool)
        blocks = perm[:k * s].reshape(k, s)
        Z[np.repeat(np.arange(k), s), blocks.ravel()] = True
        O = Z.copy()
        if n % s:
            left = perm[k * s:]
            others = np.setdiff1d(np.arange(n), left)
            fill = rng.choice(others, size=s - len(left), replace=False)
            Z[k, left] = True
            Z[k, fill] = True
            O[k, left] = True
        Zs.append(Z)
        Os.append(O)
    return np.vstack(Zs), np.vstack(Os)


def _uniform_coalitions(sizes: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Rows uniform among coalitions of the given sizes: the players with the s smallest of n uniform keys."""
    ranks = np.argsort(np.argsort(rng.random((len(sizes), n)), axis=1), axis=1)
    return ranks < sizes[:, None]


def stratified_svarm(utility: Callable[[np.ndarray], np.ndarray], n: int, budget: int, seed: int):
    if n < 4 or budget < warmup_cost(n):
        return None
    rng = np.random.default_rng(seed)
    st = _Strata(n)
    used = 0
    # 1. Exact calculation: the empty and the grand coalition, all singletons and all coalitions of size n - 1.
    eye = np.eye(n, dtype=bool)
    Z = np.vstack([np.zeros((1, n), bool), np.ones((1, n), bool), eye, ~eye])
    v = np.asarray(utility(Z), float)
    used += len(Z)
    st.sum[1][:, 0] += v[0]                                            # phi-_{i,0} = worth of the empty coalition
    st.cnt[1][:, 0] += 1
    st.update(Z[1:], v[1:])
    # 2. Warm-up of the positive and of the negative strata of sizes 2, ..., n - 2.
    Zp, Op = _warmup_blocks(n, rng)
    vp = np.concatenate([utility(Zp[i:i + BATCH]) for i in range(0, len(Zp), BATCH)])
    st.update(Zp, vp, only=Op)
    Zm, Om = _warmup_blocks(n, rng)
    vm = np.concatenate([utility(~Zm[i:i + BATCH]) for i in range(0, len(Zm), BATCH)])
    st.update_negative(Zm, vm, only=Om)
    used += len(Zp) + len(Zm)
    assert used == warmup_cost(n)
    # 3. Main loop.
    p = size_distribution(n)
    sizes = rng.choice(np.arange(2, n - 1), size=budget - used, p=p)
    for i in range(0, len(sizes), BATCH):
        Z = _uniform_coalitions(sizes[i:i + BATCH], n, rng)
        st.update(Z, np.asarray(utility(Z), float))
    used += len(sizes)
    return st.estimate(), used
