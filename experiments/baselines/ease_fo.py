"""EASE-FO (Liu, Lee, Zhang and Tang, 2026): a stratified, surrogate-adjusted estimator of the Shapley value.

The Shapley value of player i is sum_S gamma_i(S) U(S), where gamma_i(S) = p[|S| - 1] if i is in S and -p[|S|]
otherwise, with p[k] = 1 / (n C(n - 1, k)). The estimator, in the configuration of the EASE paper's benchmark:

  boundary   the worths of the empty and grand coalitions, the singletons and the coalitions of size n - 1 are
             evaluated exactly (2n + 2 evaluations) and enter the sum directly;
  sampling   the other coalitions are sampled by size stratum, in complementary pairs (S, N \\ S): a pilot of one fifth
             of the remaining budget from the design that is optimal without a surrogate, then the rest from a
             design that weights each size by the root mean square of the pilot residuals;
  surrogate  a ridge regression of U(S) on an intercept, log(1 + |S|), (|S| / n)^2 and the membership indicators,
             fitted under a profiled weighted criterion;
  readout    two-fold cross-fitting: the surrogate fitted on one fold gives its exact Shapley value, to which the
             importance-weighted residuals of the other fold are added.

Large n. The binomial coefficients C(n, s) overflow double precision above about n = 1000, and the weights p and
the sampling probabilities q of single coalitions, of order 1 / C(n, s), underflow. The code therefore holds the
count of the size stratum s divided, and the weights and probabilities of its coalitions multiplied, by 2**K_s.
Everything it forms from them (p / q, counts times q, counts times p) pairs quantities of one stratum and is
unchanged. Three regimes: K_s = 0 while C(n, n // 2) < 2**1000; one common exponent up to 2**2000 (n up to about
2000), for which the scaling is exact; and beyond, where no single power of two keeps both the counts and the
weights in range, K_s = floor(log2 C(n, s)), which puts every scaled count in [1, 2).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from scipy import special

from .common import BATCH

PILOT_FRACTION = 0.2
RIDGE = 0.01                 # ridge penalty of the surrogate, multiplied by the number of observations in the fit
FOLDS = 2
STAGE2_FLOOR = 1e-8          # share of the pilot design kept in the second design
STAGE2_MIN_COUNT = 2         # pilot pairs a size needs for its own residual variance
READOUT_CHUNK = 5_000

_COUNT_SCALE_EXPONENT_OVERRIDE = None  # tests only: force one common K for small n
_COUNT_SCALE_EXPONENTS_OVERRIDE = None  # tests only: a function n -> the n + 1 exponents K_s


# ---------------------------------------------------------------- rescaled binomial coefficients
def _log_comb(n, k):
    k = np.asarray(k, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = special.gammaln(n + 1.0) - special.gammaln(k + 1.0) - special.gammaln(n - k + 1.0)
    return np.where((k < 0) | (k > n), -np.inf, out)


def _comb_fits_float64(n):
    return float(_log_comb(int(n), int(n) // 2)) / math.log(2.0) < 1000.0


def _count_scale_exponent(n):
    """The common exponent K of the rescaled units, 0 when float64 holds C(n, s) for all s."""
    if _COUNT_SCALE_EXPONENT_OVERRIDE is not None:
        return int(_COUNT_SCALE_EXPONENT_OVERRIDE)
    n = int(n)
    log2_mid = float(_log_comb(n, n // 2)) / math.log(2.0)
    if log2_mid < 1000.0:
        return 0
    if log2_mid > 2000.0:  # 2**K / n and 2**-K * C(n, n // 2) must both stay inside float64
        raise ValueError(f"num_player = {n} is too large for one common exponent (n <= about 2000).")
    return int(round(log2_mid / 2.0))


def _count_scale_exponents(n):
    """The exponents K_s, s = 0, ..., n, of the rescaled units of the size strata (int64 array)."""
    n = int(n)
    if _COUNT_SCALE_EXPONENTS_OVERRIDE is not None:
        return np.asarray(_COUNT_SCALE_EXPONENTS_OVERRIDE(n), dtype=np.int64).reshape(n + 1)
    if _COUNT_SCALE_EXPONENT_OVERRIDE is None and float(_log_comb(n, n // 2)) / math.log(2.0) > 2000.0:
        sizes = np.arange(n + 1)
        # C(n, s) = C(n, n - s): the exponent is computed from the smaller of the two sizes, so that it is symmetric.
        return np.floor(_log_comb(n, np.minimum(sizes, n - sizes)) / math.log(2.0)).astype(np.int64)
    return np.full(n + 1, _count_scale_exponent(n), dtype=np.int64)


def _common_exponent(exponents):
    """K when all strata share the exponent K, and None when they differ."""
    return int(exponents[0]) if np.all(exponents == exponents[0]) else None


def _scaled_comb(n, k, K):
    """C(n, k) / 2**K in float64. With a scalar K, k may be an array, and K = 0 gives the plain floating-point comb.
    With an array K (one exponent per entry of k), the scaling is exact while float64 holds C(n, .)."""
    if np.ndim(K) == 0:
        if K == 0:
            return special.comb(n, k, exact=False)
        return np.exp(_log_comb(n, k) - K * math.log(2.0))
    K = np.asarray(K, dtype=np.int64)
    if _comb_fits_float64(n):
        return np.ldexp(special.comb(n, k, exact=False), -K)
    return np.exp(_log_comb(n, k) - K * math.log(2.0))


# ---------------------------------------------------------------- the fixed quantities of a game with n players
class _Design:
    """Strata, weights, surrogate features and their exact Shapley values, and the boundary coalitions."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.dim = n + 3                                  # intercept, log size, squared size, n membership indicators
        exponents = _count_scale_exponents(n)
        K = _common_exponent(exponents)
        if K is not None:
            self.counts = np.array([float(_scaled_comb(n, s, K)) for s in range(n + 1)], dtype=np.float64)
        else:
            self.counts = np.asarray(_scaled_comb(n, np.arange(n + 1), exponents), dtype=np.float64)

        # p_in[s] and p_out[s]: the weight of a coalition of size s for a member and for a non-member, in the units
        # of stratum s
        w = np.full(n, 1.0 / n, dtype=np.float64)        # weight of each size of the Shapley value
        p = np.zeros(n, dtype=np.float64)
        self.p_in, self.p_out = np.zeros(n + 1, dtype=np.float64), np.zeros(n + 1, dtype=np.float64)
        if K is not None or _comb_fits_float64(n):
            if K is None or K == 0:
                for k in range(n):
                    denom = float(special.comb(n - 1, k, exact=False))
                    if denom > 0.0:
                        p[k] = w[k] / denom
            else:
                p[:] = np.exp(np.log(w) - _log_comb(n - 1, np.arange(n)) + K * math.log(2.0))
            if K is not None:
                self.p_in[1:], self.p_out[:n] = p, p
            else:                                         # reached only through the test override: exact scaling
                self.p_in[1:], self.p_out[:n] = np.ldexp(p, exponents[1:]), np.ldexp(p, exponents[:n])
        else:
            log_p = np.log(w) - _log_comb(n - 1, np.arange(n))
            self.p_in[1:] = np.exp(log_p + exponents[1:] * math.log(2.0))
            self.p_out[:n] = np.exp(log_p + exponents[:n] * math.log(2.0))

        # counts**2 times the squared weights of a stratum, s p_in**2 + (n - s) p_out**2, from the identities
        # C(n, s) p[s - 1] = (n / s) w and C(n, s) p[s] = (n / (n - s)) w, so that nothing underflows
        sizes = np.arange(n + 1, dtype=np.float64)
        self.stratum_weight = np.zeros(n + 1, dtype=np.float64)
        self.stratum_weight[1:] += float(n) ** 2 * w ** 2 / sizes[1:]
        self.stratum_weight[:n] += float(n) ** 2 * w ** 2 / (float(n) - sizes[:n])

        # zeta: the Shapley value of each surrogate feature (rows: players)
        self.zeta = np.zeros((n, self.dim), dtype=np.float64)
        self.zeta[:, 1] = float(w @ (np.log1p(sizes[1:]) - np.log1p(sizes[:-1])))
        squared = (sizes / float(n)) ** 2
        self.zeta[:, 2] = float(w @ (squared[1:] - squared[:-1]))
        s_idx = np.arange(n, dtype=int)
        if K is not None:
            omega = float(np.dot(_scaled_comb(n - 1, s_idx, K), p[s_idx]))
        else:
            omega = float(np.dot(_scaled_comb(n - 1, s_idx, exponents[s_idx]), self.p_out[s_idx]))
        self.zeta[np.arange(n), 3 + np.arange(n)] = omega

        # boundary: sizes 0, 1, n - 1 and n, evaluated exactly and left out of the sampling
        eye = np.eye(n, dtype=bool)
        blocks = {0: np.zeros((1, n), dtype=bool), 1: eye, n - 1: ~eye[::-1], n: np.ones((1, n), dtype=bool)}
        boundary_sizes = sorted(blocks)
        self.boundary_X = np.vstack([blocks[s] for s in boundary_sizes])
        self.sampled = np.ones(n + 1, dtype=bool)
        self.sampled[boundary_sizes] = False
        b_sizes = self.boundary_X.sum(axis=1).astype(np.int64)
        self.boundary_Z = self.features(self.boundary_X, b_sizes)
        self.boundary_gamma = np.ldexp(self.gamma(self.boundary_X, b_sizes), -exponents[b_sizes][:, None])  # true units

    def features(self, X: np.ndarray, sizes: np.ndarray) -> np.ndarray:
        Z = np.zeros((len(X), self.dim), dtype=np.float64)
        Z[:, 0] = 1.0
        Z[:, 1] = np.log1p(sizes.astype(np.float64))
        Z[:, 2] = (sizes.astype(np.float64) / float(self.n)) ** 2
        Z[:, 3:] = X.astype(np.float64)
        return Z

    def predict(self, beta: np.ndarray, X: np.ndarray, sizes: np.ndarray) -> np.ndarray:
        out = np.full(len(X), beta[0], dtype=np.float64)
        sizes = sizes.astype(np.float64)
        out += beta[1] * np.log1p(sizes)
        out += beta[2] * (sizes / float(self.n)) ** 2
        out += X[:, np.arange(self.n)] @ beta[3:]
        return out

    def gamma(self, X: np.ndarray, sizes: np.ndarray) -> np.ndarray:
        """gamma_i(S) for every row S of X and player i, in the units of the stratum of S."""
        out_value = np.zeros(len(sizes), dtype=np.float64)
        mask_out = sizes < self.n
        out_value[mask_out] = -self.p_out[sizes[mask_out]]
        in_value = np.zeros(len(sizes), dtype=np.float64)
        mask_in = sizes > 0
        in_value[mask_in] = self.p_in[sizes[mask_in]]
        return out_value[:, None] + X.astype(np.float64) * (in_value - out_value)[:, None]

    def shapley_of_surrogate(self, beta: np.ndarray) -> np.ndarray:
        """The Shapley value of the fitted surrogate, without its part on the boundary coalitions."""
        return self.zeta @ beta - self.boundary_gamma.T @ (self.boundary_Z @ beta)

    def weight_over_q(self, sizes: np.ndarray, q_a: np.ndarray, q_b: np.ndarray) -> np.ndarray:
        """Squared weights of the stratum over q_a q_b, as stratum masses so that nothing underflows."""
        counts = self.counts[sizes]
        return self.stratum_weight[sizes] / ((counts * q_a) * (counts * q_b))

    def initial_density(self) -> np.ndarray:
        """Sampling density of a coalition of each size that is optimal without a surrogate."""
        factor = np.where(self.sampled, np.maximum(np.sqrt(self.stratum_weight) / self.counts, 0.0), 0.0)
        return factor / float(np.dot(self.counts, factor))


# ---------------------------------------------------------------- sufficient statistics of the surrogate fit
class _Stats:
    """Weighted cross-products of the observations, in total and by fold."""

    def __init__(self, design: _Design) -> None:
        d, n = design.dim, design.n
        self.design = design
        self.count, self.fold_count = 0, np.zeros(FOLDS, dtype=np.int64)
        self.A, self.c = np.zeros((d, d)), np.zeros(d)
        self.B, self.b = np.zeros((n, d)), np.zeros(n)
        self.A_fold, self.c_fold = np.zeros((FOLDS, d, d)), np.zeros((FOLDS, d))
        self.B_fold, self.b_fold = np.zeros((FOLDS, n, d)), np.zeros((FOLDS, n))

    def append(self, X: np.ndarray, y: np.ndarray, q: np.ndarray, folds: np.ndarray) -> None:
        design = self.design
        sizes = X.sum(axis=1).astype(np.int64)
        Z = design.features(X, sizes)
        gamma = design.gamma(X, sizes) / q[:, None]
        weights = design.weight_over_q(sizes, q, q)
        self.A += Z.T @ (weights[:, None] * Z)
        self.c += Z.T @ (weights * y)
        self.B += gamma.T @ Z
        self.b += gamma.T @ y
        self.count += len(y)
        for fold in np.unique(folds):
            mask = folds == fold
            Zk, yk, wk, gk = Z[mask], y[mask], weights[mask], gamma[mask]
            self.A_fold[fold] += Zk.T @ (wk[:, None] * Zk)
            self.c_fold[fold] += Zk.T @ (wk * yk)
            self.B_fold[fold] += gk.T @ Zk
            self.b_fold[fold] += gk.T @ yk
            self.fold_count[fold] += int(mask.sum())

    def fit(self, without_fold: int | None = None) -> np.ndarray:
        """Coefficients of the surrogate: the minimizer of the profiled criterion with a ridge penalty."""
        if without_fold is None:
            A, c, B, b, count = self.A, self.c, self.B, self.b, self.count
        else:
            k = without_fold
            A, c = self.A - self.A_fold[k], self.c - self.c_fold[k]
            B, b = self.B - self.B_fold[k], self.b - self.b_fold[k]
            count = self.count - int(self.fold_count[k])
        gram = A - (B.T @ B) / float(count)
        rhs = c - (B.T @ b) / float(count)
        gram[np.diag_indices_from(gram)] += float(count) * RIDGE
        try:
            return np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(gram, rhs, rcond=None)[0]


# ---------------------------------------------------------------- the estimator
def _sample_pairs(rng: np.random.Generator, design: _Design, rows: int, q: np.ndarray):
    """`rows` / 2 coalitions with sizes drawn from the stratum masses of q, each followed by its complement."""
    n = design.n
    mass = design.counts * q
    mass = mass / float(mass.sum())
    X, q_rows = np.empty((rows, n), dtype=bool), np.empty(rows, dtype=np.float64)
    for pair, s in enumerate(rng.choice(np.arange(n + 1), size=rows // 2, p=mass)):
        s = int(s)
        subset = np.zeros(n, dtype=bool)
        if s > 0:
            subset[rng.choice(n, size=s, replace=False)] = True
        X[2 * pair], q_rows[2 * pair] = subset, q[s]
        X[2 * pair + 1], q_rows[2 * pair + 1] = ~subset, q[n - s]
    return X, q_rows


def _second_design(design: _Design, beta: np.ndarray, X, y, q_init: np.ndarray) -> np.ndarray:
    """Density that weights each size by the root mean square of its pilot residuals (pairs: of their difference)."""
    sizes = X.sum(axis=1).astype(np.int64)
    resid = y - design.predict(beta, X, sizes)
    pair_sq = (resid[0::2] - resid[1::2]) ** 2
    rss, pairs = np.zeros(design.n + 1), np.zeros(design.n + 1, dtype=np.int64)
    for ids in (sizes[0::2], sizes[1::2]):
        np.add.at(rss, ids, pair_sq)
        np.add.at(pairs, ids, 1)
    second_moment = np.full(design.n + 1, max(float(rss.sum()) / float(pairs.sum()), 1e-12))
    strong = pairs >= STAGE2_MIN_COUNT
    second_moment[strong] = rss[strong] / pairs[strong]
    second_moment = np.maximum(second_moment, 1e-12)
    second_moment = 0.5 * (second_moment + second_moment[::-1])
    factor = np.sqrt(design.stratum_weight) / design.counts * np.sqrt(second_moment)
    factor = np.where(design.sampled, np.maximum(factor, 0.0), 0.0)
    target = design.counts * factor
    target = target / float(target.sum())
    initial = design.counts * q_init
    target = (1.0 - STAGE2_FLOOR) * target + STAGE2_FLOOR * (initial / float(initial.sum()))
    density = np.zeros(design.n + 1)
    density[design.sampled] = target[design.sampled] / design.counts[design.sampled]
    return density


def _correction(design: _Design, beta: np.ndarray, X, y, q) -> np.ndarray:
    """Importance-weighted sum of the residuals of the surrogate, for every player."""
    out = np.zeros(design.n, dtype=np.float64)
    for start in range(0, len(y), READOUT_CHUNK):
        Xc, yc, qc = X[start:start + READOUT_CHUNK], y[start:start + READOUT_CHUNK], q[start:start + READOUT_CHUNK]
        sizes = Xc.sum(axis=1).astype(np.int64)
        out += (design.gamma(Xc, sizes) / qc[:, None]).T @ (yc - design.predict(beta, Xc, sizes))
    return out


def ease_fo(utility: Callable[[np.ndarray], np.ndarray], n: int, budget: int, seed: int) -> np.ndarray:
    """EASE-FO with (budget // n) * n utility evaluations, of which 2n + 2 are spent on the boundary coalitions.
    `utility` maps a boolean matrix of coalitions (rows) to their worths. Requires n >= 4."""
    design = _Design(n)
    rng = np.random.Generator(np.random.PCG64(seed))
    fold_rng = np.random.Generator(np.random.PCG64(seed + 9173))
    total = (budget // n) * n
    if total < len(design.boundary_X):
        raise ValueError(f"EASE-FO needs at least {len(design.boundary_X)} utility evaluations, got {total}")
    exact = design.boundary_gamma.T @ np.asarray(utility(design.boundary_X), dtype=np.float64)
    num_sample = ((total - len(design.boundary_X)) // 2) * 2
    pilot = (min(int(round(PILOT_FRACTION * num_sample)), num_sample) // 2) * 2

    stats = _Stats(design)
    X_all, y_all = np.empty((num_sample, n), dtype=bool), np.empty(num_sample, dtype=np.float64)
    q_all, folds_all = np.empty(num_sample, dtype=np.float64), np.empty(num_sample, dtype=np.int64)
    q_init = design.initial_density()
    done = 0

    def phase(rows: int, q: np.ndarray) -> None:
        nonlocal done
        remaining = rows
        while remaining > 0:
            cur = min(BATCH, remaining)
            X, q_rows = _sample_pairs(rng, design, cur, q)
            y = np.asarray(utility(X), dtype=np.float64)
            if np.any(q_rows <= 0.0):
                raise ValueError("encountered a non-positive sampling probability")
            folds = np.repeat(fold_rng.integers(FOLDS, size=cur // 2), 2)
            X_all[done:done + cur], y_all[done:done + cur] = X, y
            q_all[done:done + cur], folds_all[done:done + cur] = q_rows, folds
            stats.append(X, y, q_rows, folds)
            done += cur
            remaining -= cur

    phase(pilot, q_init)
    q_second = _second_design(design, stats.fit(), X_all[:pilot], y_all[:pilot], q_init) if pilot > 0 else q_init
    phase(num_sample - pilot, q_second)
    if num_sample <= 0:
        return exact

    # cross-fitting: the surrogate of the other fold, plus the weighted residuals of this fold
    estimate, scored = np.zeros(n, dtype=np.float64), 0
    for fold in np.unique(folds_all):
        held = int(stats.fold_count[fold])
        if held <= 0 or num_sample - held <= 0:
            continue
        beta = stats.fit(without_fold=fold)
        mask = folds_all == fold
        correction = _correction(design, beta, X_all[mask], y_all[mask], q_all[mask])
        estimate += float(held) * design.shapley_of_surrogate(beta) + correction
        scored += held
    if scored > 0:
        return exact + estimate / float(scored)
    beta = stats.fit()                                    # every observation fell in one fold
    correction = _correction(design, beta, X_all, y_all, q_all)
    return exact + design.shapley_of_surrogate(beta) + correction / float(num_sample)
