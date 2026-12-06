"""OFA ("one sample fits all", Li and Yu, 2024) for the Shapley value.

The worths of the empty and grand coalitions, of the singletons and of the coalitions of size n - 1 are evaluated
exactly (2n + 2 evaluations, counted in the budget). The rest of the budget is spent on coalitions whose size
s in {2, ..., n - 2} is drawn from a fixed distribution and which are uniform given their size. Every sampled
coalition S updates, for each member i, the running mean of the worths of the coalitions of size |S| that contain i
and, for each non-member, the running mean of those that do not; the Shapley value is the weighted difference of
these means over the sizes, plus the exact boundary terms.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .common import BATCH


def ofa(utility: Callable[[np.ndarray], np.ndarray], n: int, budget: int, seed: int) -> np.ndarray:
    eye = np.eye(n, dtype=bool)
    boundary = np.vstack([np.zeros((1, n), dtype=bool), eye, np.ones((1, n), dtype=bool), ~eye])
    v = np.asarray(utility(boundary), dtype=np.float64)
    v_empty, v_grand, v_single, v_minus = v[0], v[n + 1], v[1:n + 1].copy(), v[n + 2:].copy()

    weights = np.full(n, 1.0 / n, dtype=np.float64)              # weight of each size of the Shapley value
    p_size = weights[1:n - 2] ** 2 / np.arange(2, n - 1)
    p_size += weights[2:n - 1] ** 2 / np.arange(n - 2, 1, -1)
    p_size = p_size ** 0.5
    p_size = p_size / p_size.sum()

    rng = np.random.RandomState(seed)
    sizes, players = np.arange(2, n - 1), np.arange(n)
    mean = np.zeros((n, n - 3, 2), dtype=np.float64)             # player, size - 2, (member, non-member)
    count = np.zeros((n, n - 3, 2), dtype=np.int64)
    remaining = budget - len(boundary)
    while remaining > 0:
        cur = min(BATCH, remaining)
        batch = np.zeros((cur, n), dtype=bool)
        for row in range(cur):
            s = rng.choice(sizes, p=p_size)
            batch[row, rng.choice(players, size=s, replace=False)] = True
        worths = utility(batch)
        for subset, worth in zip(batch, np.asarray(worths, dtype=np.float64)):
            k = subset.sum() - 2
            for side, who in ((0, subset), (1, ~subset)):
                before = count[who, k, side]
                after = before + 1
                mean[who, k, side] *= before / after
                mean[who, k, side] += worth / after
                count[who, k, side] += 1
        remaining -= cur

    phi = (mean[:, :, 0] * weights[None, 1:n - 2]).sum(axis=1)
    phi += v_grand * weights[-1]
    phi += v_single * weights[0]
    phi += (v_minus.sum() - v_minus) * weights[-2] / (n - 1)
    phi -= (mean[:, :, 1] * weights[None, 2:n - 1]).sum(axis=1)
    phi -= v_empty * weights[0]
    phi -= v_minus * weights[-1]
    phi -= (v_single.sum() - v_single) * weights[1] / (n - 1)
    return phi
