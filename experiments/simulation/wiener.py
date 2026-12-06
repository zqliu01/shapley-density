"""The signal-recovery games of the simulation study: the exact Shapley density, and the operations SHAPE runs on.

Model. Observations are x = s + e in R^d with Cov(s) = Sigma_s = Q diag(sig) Q' of rank r < d and
e ~ N(0, s2 I), s2 known, so that Sigma = Cov(x) = Q diag(ell) Q' with ell = sig + s2. The parameter is the
precision matrix Theta of x, the loss is the Gaussian negative log-likelihood
    l(x, Theta) = x' Theta x / 2 - log det Theta / 2,
and a fitted Theta gives the filter A = I - s2 Theta, whose utility is the negative mean squared error of
recovering the signal of a new observation,
    E(A) = -E||s - A x||^2 = -[tr((I - A) Sigma_s (I - A)') + s2 ||A||_F^2].

Learning procedures, with Theta_0 = I / s2 the precision of pure noise, at which the filter is zero:
    PRM            Theta_S = argmin_Theta int_S l dP + (lam / 2) ||Theta - Theta_0||_F^2,
    gradient flow  dTheta / dtau = -int_S grad l dP,  Theta(0) = Theta_0,  stopped at tau = T.

Spectral form. A coalition S enters through its mass m = P(S) and its second moment M = int_S x x' dP only, and
both fits are spectral functions of M: with M = V diag(L) V', Theta_S = V diag(th_j) V', where for each eigenvalue
    PRM            2 lam th^2 + (L - 2 lam th0) th - m = 0 (positive root),
    gradient flow  dth / dtau = m / (2 th) - L / 2,  th(0) = th0 = 1 / s2,
and the filter has the gain a = 1 - s2 th in that direction. The utility of the coalition is then
-sum_j [(1 - a_j)^2 c_j + s2 a_j^2] with c_j = v_j' Sigma_s v_j (`utility_from_spectrum`).

Shapley density. For both games the Shapley density is a quadratic function phi(z) = c0 + z' K z. The exact
(population) coefficients come from one-dimensional integrals over the diagonal t -> t P (`truth`). SHAPE, the
plug-in estimator, is the same functional of the sample: in the eigenbasis V of the sample second moment, with
Ss = V' Sigma_s V and S = V' Sigma V, Algorithms 1 and 2 of the paper give phi_hat(z) = c0 + zt' Kt zt, zt = V' z,
    Kt = kap_s o Ss + kap o S,      c0 = gam_s . diag(Ss) + gam . diag(S),
where the coefficient arrays depend on the sample eigenvalues alone (`coef_alg1`, `coef_alg2`). This holds because
every operator in the algorithms acts entrywise in that eigenbasis: the Hessian of the mass-one risk is
(H W)_ij = W_ij / (2 th_i th_j), the gradient of the utility in Theta is -2 s2 sym(Ss - A S), and
grad_Theta l(z, Theta) = (zt zt' - diag(1 / th)) / 2. The two algorithms are those of the package shapley_density;
`SpectralModel` supplies their operations in this entrywise form. tests/test_simulation.py checks the result
against direct matrix implementations of the two algorithms.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad, solve_ivp
from shapley_density import (
    Model,
    erm,
    erm_derivative,
    gradient_flow,
    gradient_flow_derivative,
    point_influence,
    standard_error,
)


@dataclass(frozen=True)
class Game:
    """A learning procedure with its tuning constant: PRM with penalty lam, or gradient flow with horizon T."""

    learner: str
    lam: float = 0.0
    T: float = 0.0

    def __post_init__(self) -> None:
        if self.learner not in ("erm", "flow"):
            raise ValueError(f"unknown learner {self.learner!r}")


# ----- scalar fits -------------------------------------------------------------------------------------------------
def erm_theta(L, m, lam, th0):
    """Positive root of 2 lam th^2 + (L - 2 lam th0) th - m = 0, with dth/dL and dth/dm (broadcasts)."""
    L, m = np.asarray(L, dtype=float), np.asarray(m, dtype=float)
    b = L - 2 * lam * th0
    r = np.sqrt(b * b + 8 * lam * m)
    pos = b > 0
    th = np.where(pos, 2 * m / np.where(pos, b + r, 1.0), (r - b) / (4 * lam))    # stable for either sign of b
    D = 4 * lam * th + b
    return th, -th / D, 1.0 / D


def flow_theta(L, m, th0, T, steps):
    """th(T) of dth/dtau = m / (2 th) - L / 2, th(0) = th0, by RK4 with `steps` steps (broadcasts)."""
    th = np.full(np.broadcast_shapes(np.shape(L), np.shape(m)), th0, dtype=float)
    h = T / steps

    def rhs(th):
        return m / (2 * th) - L / 2

    for _ in range(steps):
        k1 = rhs(th)
        k2 = rhs(th + 0.5 * h * k1)
        k3 = rhs(th + 0.5 * h * k2)
        k4 = rhs(th + h * k3)
        th = th + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return th


def flow_trajectory(ell, th0, T, rtol=1e-12, atol=1e-14):
    """Flow of the mass-one coalition with second-moment eigenvalues ell, with the sensitivities st_l = t dth/dL and
    st_m = t dth/dm at the coalition (t, t ell), in the time sig = t tau of this flow (they do not depend on t):
        dth/dsig = 1 / (2 th) - ell / 2,  dst_l/dsig = -st_l / (2 th^2) - 1/2,
        dst_m/dsig = -st_m / (2 th^2) + 1 / (2 th).
    Returns a dense solution of y = (th, st_l, st_m) on [0, T]."""
    ell = np.asarray(ell, dtype=float)
    p = len(ell)

    def rhs(_, y):
        th, sl, sm = y[:p], y[p:2 * p], y[2 * p:]
        c = -1 / (2 * th * th)
        return np.concatenate([1 / (2 * th) - ell / 2, c * sl - 0.5, c * sm + 1 / (2 * th)])

    y0 = np.concatenate([np.full(p, th0), np.zeros(2 * p)])
    return solve_ivp(rhs, (0, T), y0, method="DOP853", rtol=rtol, atol=atol, dense_output=True).sol


class SpectralOperations(Model):
    """What the two models of the signal-recovery games share, in the eigenbasis of the sample second moment, whose
    eigenvalues are `ell` (shape (..., d)). There Theta stays diagonal along both learning procedures and is held as
    its eigenvalues th, shape (..., d), and the Hessian of the mass-one risk acts on a d x d array entry by entry,
    (H W)_ij = W_ij / (2 th_i th_j), so that a product or a solve costs a few operations on d x d arrays.
    """

    def __init__(self, ell, s2: float, th0: float) -> None:
        self.ell, self.s2, self.th0 = np.asarray(ell, dtype=float), s2, th0
        self.square = self.ell.shape + self.ell.shape[-1:]

    def initial(self) -> np.ndarray:
        return np.full(self.ell.shape, self.th0)

    def step(self, th: np.ndarray, h: float) -> np.ndarray:
        return th + h * (1 / (2 * th) - self.ell / 2)

    def hessian_products(self, th: np.ndarray, ws: list) -> list:
        inverse = 1 / (2 * th[..., :, None] * th[..., None, :])
        return [inverse * w for w in ws]

    # Algorithm 1: the fit is the root of a quadratic, and the penalized Hessian is inverted entry by entry
    def fit(self, mass: float, penalty: float, start: np.ndarray) -> np.ndarray:
        return erm_theta(mass * self.ell, mass, penalty, self.th0)[0]

    def solve(self, th: np.ndarray, mass: float, penalty: float, vs: list) -> list:
        g = mass / (2 * th[..., :, None] * th[..., None, :]) + penalty
        return [v / g for v in vs]


class SpectralModel(SpectralOperations):
    """The operations that Algorithms 1 and 2 (shapley_density.erm and shapley_density.gradient_flow) need, for the
    signal-recovery games, in a form that depends on the sample through the eigenvalues `ell` alone. One run then
    serves every point, and several spectra can be run at once.

      direction   xi = w_s o Ss + w_p o S, held as its two coefficient arrays (w_s, w_p), each (..., d, d), where Ss
                  and S are Sigma_s and Sigma in the eigenbasis; the Hessian of the risk multiplies both arrays by
                  1 / (2 th_i th_j), and the gradient of the utility is (-2 s2, s2 (a_i + a_j)) with a = 1 - s2 th;
      density     phi(z) = c0 + zt' Kt zt with Kt = kap_s o Ss + kap o S and c0 = gam_s . diag(Ss) + gam . diag(S):
                  the result is the four coefficient arrays (kap_s, kap, gam_s, gam), which depend on ell alone.
                  The pairing of a direction with the loss gradient (zt zt' - diag(1 / th)) / 2 of a point is a
                  quadratic function of the point and is held as its coefficients: half of the direction for
                  (kap_s, kap) and minus half of its diagonal over th for (gam_s, gam).
    The two list entries are the two components of one direction, not two utilities, so the model gives no utility
    values.
    """

    def zero_directions(self) -> list:
        return [np.zeros(self.square), np.zeros(self.square)]

    def utility_gradients(self, th: np.ndarray) -> tuple[list, None]:
        a = 1 - self.s2 * th
        return [-2 * self.s2, self.s2 * (a[..., :, None] + a[..., None, :])], None

    def pairings(self, th: np.ndarray, ws: list) -> list:
        return [0.5 * w for w in ws] + [-0.5 * np.diagonal(w, axis1=-2, axis2=-1) / th for w in ws]

    def result(self, total: list) -> tuple:
        return tuple(total)


class SpectralTargetModel(SpectralOperations):
    """The operations of Algorithms 1 and 2 and of the exact route for standard errors (shapley_density.inference),
    in closed form, for one sample of the signal-recovery games. A target is a point, given in the eigenbasis as
    zt = V' z. Weight added at z moves the second moment by zt zt', which is not diagonal there, so the derivative
    of the parameter is a full d x d matrix, and a direction is held as the matrix itself, where `SpectralModel`
    holds its two coefficient arrays.

      direction   xi, a symmetric d x d matrix; the gradient of the utility is -2 s2 Ss + s2 (a_i + a_j) S_ij;
      density     phi(z) = c0 + zt' Kt zt, held as (Kt, c0): the pairing of xi with the loss gradient
                  (zt zt' - diag(1 / th)) / 2 of a point is xi / 2 for Kt and -sum_i xi_ii / (2 th_i) for c0;
      target      grad l_c = (zt zt' - diag(1 / th)) / 2 and Hess l_c = H, the Hessian of the mass-one risk, because
                  the Hessian of the loss is the same at every point (so the pairing of a direction with
                  Hess l(z) tau is the same for every point and goes to c0);
      utility     (Hess E) W = -s2^2 (W Ss + Ss W) - 2 s2^3 W;
      risk        D^3 L[A, B] = -(R A R B R + R B R A R) / 2 with R = diag(1 / th).
    """

    def __init__(self, ell, s2: float, th0: float, Ss: np.ndarray, S: np.ndarray) -> None:
        super().__init__(ell, s2, th0)
        self.Ss, self.S = Ss, S

    def zero_directions(self) -> list:
        return [np.zeros(self.square)]

    def utility_gradients(self, th: np.ndarray) -> tuple[list, None]:
        a = 1 - self.s2 * th
        return [-2 * self.s2 * self.Ss + self.s2 * (a[:, None] + a[None, :]) * self.S], None

    def pairings(self, th: np.ndarray, ws: list) -> list:
        return [0.5 * w for w in ws] + [-0.5 * np.sum(np.diagonal(w) / th) for w in ws]

    def result(self, total: list) -> tuple:
        return float(total[1]), total[0]

    def target_gradients(self, th: np.ndarray, targets: list) -> list:
        return [0.5 * (np.outer(zt, zt) - np.diag(1 / th)) for zt in targets]

    def target_hessian_products(self, th: np.ndarray, targets: list, vs: list) -> list:
        return [self.hessian_products(th, vs) for _ in targets]

    def utility_hessian_products(self, th: np.ndarray, taus: list) -> list:
        return [[-self.s2 ** 2 * (tau @ self.Ss + self.Ss @ tau) - 2 * self.s2 ** 3 * tau] for tau in taus]

    def third_derivative_products(self, th: np.ndarray, taus: list, vs: list) -> list:
        r = 1 / th

        def chain(A, B):                                               # R A R B R
            return r[:, None] * ((A * r) @ B) * r

        return [[-0.5 * (chain(tau, v) + chain(v, tau)) for v in vs] for tau in taus]

    def second_pairings(self, th: np.ndarray, vs: list, tau: np.ndarray) -> list:
        product = self.hessian_products(th, [tau])[0]
        return [0.0 for _ in vs] + [np.sum(v * product) for v in vs]


# ----- the setting -------------------------------------------------------------------------------------------------
class WienerSetting:
    """Dimension d, signal variances (the nonzero eigenvalues of Sigma_s) and noise variance s2.

    The signal directions are the first r columns of an orthogonal matrix Q: a rotation by 30 degrees for d = 2, and
    for d > 2 the Q factor of a Gaussian matrix drawn from `seed`.
    """

    def __init__(self, d: int, signal_variances, noise_variance: float = 0.2, seed: int = 2026):
        sig = np.asarray(signal_variances, dtype=float)
        self.d, self.s2 = d, noise_variance
        self.sig = np.concatenate([sig, np.zeros(d - len(sig))])
        self.ell = self.sig + noise_variance
        if d == 2:
            ang = np.deg2rad(30)
            self.Q = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        else:
            Q, R = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, d)))
            self.Q = Q * np.sign(np.diag(R))
        self.Sigma = (self.Q * self.ell) @ self.Q.T
        self.Sigma_s = (self.Q * self.sig) @ self.Q.T
        r = int(np.sum(self.sig > 0))
        self.Qr, self.sig_r = self.Q[:, :r], self.sig[:r]
        self.th0 = 1.0 / noise_variance

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return (rng.standard_normal((n, self.d)) * np.sqrt(self.ell)) @ self.Q.T

    # ----- fits and utilities --------------------------------------------------------------------------------------
    def fit_spectrum(self, L, m, game: Game, rk4_steps: int | None = None):
        """Gains a = 1 - s2 th of the filter fitted on a coalition with mass m and second-moment eigenvalues L."""
        if game.learner == "erm":
            th = erm_theta(L, m, game.lam, self.th0)[0]
        else:
            th = flow_theta(L, m, self.th0, game.T, rk4_steps)
        return 1 - self.s2 * th

    def utility_from_spectrum(self, a, c):
        """E(A) for A = V diag(a) V', with c_j = v_j' Sigma_s v_j (any leading shape)."""
        return -np.sum((1 - a) ** 2 * c + self.s2 * a * a, axis=-1)

    def coalition_utility(self, X: np.ndarray, game: Game, rk4_steps: int = 200, chunk: int = 2048):
        """Returns value(Z): the utilities U_n(S) of the coalitions given by the rows of the boolean matrix Z (B x n).

        Each coalition costs one eigendecomposition of its d x d second moment and one scalar fit per eigenvalue
        (a closed-form root for PRM, `rk4_steps` Runge-Kutta steps for the gradient flow).
        """
        n, d = X.shape
        Z2 = (X[:, :, None] * X[:, None, :]).reshape(n, d * d) / n

        def value(Z) -> np.ndarray:
            Z = np.atleast_2d(np.asarray(Z, dtype=bool))
            out = np.empty(len(Z))
            for lo in range(0, len(Z), chunk):
                Zb = Z[lo:lo + chunk]
                L, Vb = np.linalg.eigh((Zb.astype(float) @ Z2).reshape(-1, d, d))
                U = np.einsum("dr,bdi->bri", self.Qr, Vb)
                c = np.einsum("r,bri->bi", self.sig_r, U * U)
                m = Zb.sum(1, keepdims=True) / n
                a = self.fit_spectrum(np.maximum(L, 0.0), m, game, rk4_steps)
                out[lo:lo + chunk] = self.utility_from_spectrum(a, c)
            return out

        return value

    def gain(self, game: Game, rk4_steps: int | None = None) -> float:
        """U(P) - U(empty), with the flow solved accurately (rk4_steps None) or by RK4."""
        if game.learner == "erm":
            th = erm_theta(self.ell, 1.0, game.lam, self.th0)[0]
        elif rk4_steps is None:
            th = flow_trajectory(self.ell, self.th0, game.T)(game.T)[:self.d]
        else:
            th = flow_theta(self.ell, 1.0, self.th0, game.T, rk4_steps)
        return self.utility_from_spectrum(1 - self.s2 * th, self.sig) + self.sig.sum()

    # ----- coefficient arrays of SHAPE, as functions of the sample eigenvalues ---------------------------------
    def coef_alg1(self, ell, lam: float, K: int, scale: float | None = None):
        """Algorithm 1 (PRM) with K Gauss-Legendre nodes, after its change of variable with the scale c = `scale`,
        or directly in t when `scale` is None (the limit of a large c). ell has shape (..., d).

        The integrand of this game has no sharp transition near t = 0, so the two rules agree to rounding error
        at the 64 nodes of the study.
        """
        return erm(SpectralModel(ell, self.s2, self.th0), lam, K, scale)["density"]

    def coef_alg2(self, ell, T: float, N: int):
        """Algorithm 2 (gradient flow) with N steps of size T / N. ell has shape (..., d)."""
        return gradient_flow(SpectralModel(ell, self.s2, self.th0), T, N)["density"]

    def coef_exact(self, ell, game: Game, nodes: int = 4000, panels: int = 40):
        """The coefficient arrays of the plug-in without quadrature or discretization error (divided differences
        along the path), by composite Gauss-Legendre in t with geometric panels near 0. For tests; ell is a vector."""
        ell = np.asarray(ell, dtype=float)
        d = len(ell)
        edges = np.concatenate([[0.0], np.geomspace(1e-6, 1.0, panels)])
        x, wx = np.polynomial.legendre.leggauss(max(nodes // panels, 4))
        t = np.concatenate([lo + (hi - lo) * (x + 1) / 2 for lo, hi in zip(edges[:-1], edges[1:])])
        wt = np.concatenate([(hi - lo) / 2 * wx for lo, hi in zip(edges[:-1], edges[1:])])
        if game.learner == "erm":
            th, dl, dmm = erm_theta(t[:, None] * ell, t[:, None], game.lam, self.th0)
        else:
            y = flow_trajectory(ell, self.th0, game.T)(t * game.T).T
            th, dl, dmm = y[:, :d], y[:, d:2 * d] / t[:, None], y[:, 2 * d:] / t[:, None]
        a, da, dm = 1 - self.s2 * th, -self.s2 * dl, -self.s2 * dmm
        Li, Lj = t[:, None, None] * ell[None, :, None], t[:, None, None] * ell[None, None, :]
        ai, aj = a[:, :, None], a[:, None, :]
        close = np.abs(Li - Lj) < 1e-10 * np.maximum(Li, 1e-300)
        F = np.where(close, 0.5 * (da[:, :, None] + da[:, None, :]), (ai - aj) / np.where(close, 1.0, Li - Lj))
        kap_s = np.einsum("t,tij->ij", wt, 2 * F)
        kap = -np.einsum("t,tij->ij", wt, F * (ai + aj))
        gam_s = np.einsum("t,ti->i", wt, 2 * dm)
        gam = -np.einsum("t,ti->i", wt, 2 * a * dm)
        return kap_s, kap, gam_s, gam

    # ----- densities ---------------------------------------------------------------------------------------------
    @staticmethod
    def evaluate(coef, Z: np.ndarray) -> np.ndarray:
        """c0 + z' K z at the rows of Z."""
        c0, K = coef
        return c0 + np.einsum("ni,ij,nj->n", Z, K, Z)

    def sample_spectrum(self, X: np.ndarray):
        ell, V = np.linalg.eigh(X.T @ X / len(X))
        return ell, V, V.T @ self.Sigma_s @ V, V.T @ self.Sigma @ V

    def _coefs(self, ell, game: Game, knob: int, scale: float | None = None):
        if game.learner == "erm":
            return self.coef_alg1(ell, game.lam, knob, scale)
        return self.coef_alg2(ell, game.T, knob)

    def _coefs_of_rows(self, ells: np.ndarray, game: Game, knob: int, scale: float | None = None, group: int = 10):
        """`_coefs` for every row of `ells`, `group` rows to a run of the algorithm. The result does not depend on
        `group`; with ten rows the arrays of a run (group x d x d) stay within the cache of one processor core,
        which matters when many tasks run side by side."""
        runs = [self._coefs(ells[i:i + group], game, knob, scale) for i in range(0, len(ells), group)]
        return tuple(np.concatenate([run[j] for run in runs]) for j in range(4))

    @staticmethod
    def _assemble(coefs, Ss, S, V):
        kap_s, kap, gam_s, gam = coefs
        Kt = kap_s * Ss + kap * S
        return gam_s @ np.diag(Ss) + gam @ np.diag(S), V @ Kt @ V.T

    def shape(self, X: np.ndarray, game: Game, knob: int, scale: float | None = None):
        """SHAPE as coefficients (c0, K): Algorithm 1 with K = knob nodes and the scale `scale` of its change of
        variable, or Algorithm 2 with N = knob steps."""
        ell, V, Ss, S = self.sample_spectrum(X)
        return self._assemble(self._coefs(ell, game, knob, scale), Ss, S, V)

    def shape_exact(self, X: np.ndarray, game: Game):
        """The plug-in estimator itself, without the numerical error of the algorithms. For tests."""
        ell, V, Ss, S = self.sample_spectrum(X)
        return self._assemble(self.coef_exact(ell, game), Ss, S, V)

    def truth(self, game: Game):
        """Coefficients (c0, K) of the population Shapley density, with K diagonal in Q, by adaptive quadrature in t
        (in sig = t T for the flow, where the integrand is regular at 0)."""
        uniq, inv = np.unique(self.ell, return_inverse=True)
        sig_u = np.array([self.sig[inv == k][0] for k in range(len(uniq))])
        mult = np.bincount(inv)
        kdiag, c0 = np.zeros(len(uniq)), 0.0
        opts = dict(epsabs=1e-14, epsrel=1e-12, limit=1000)
        if game.learner == "erm":
            for k, (l, s) in enumerate(zip(uniq, sig_u)):
                def path(t, l=l):
                    th, dl, dmm = erm_theta(t * l, t, game.lam, self.th0)
                    return 1 - self.s2 * th, -self.s2 * dl, -self.s2 * dmm
                kdiag[k] = quad(lambda t, l=l, s=s, path=path: 2 * (s - l * path(t)[0]) * path(t)[1], 0, 1, **opts)[0]
                c0 += mult[k] * quad(lambda t, l=l, s=s, path=path: 2 * (s - l * path(t)[0]) * path(t)[2],
                                     0, 1, **opts)[0]
        else:
            traj = flow_trajectory(uniq, self.th0, game.T)
            p = len(uniq)
            for k, (l, s) in enumerate(zip(uniq, sig_u)):
                def g(sig, col, k=k, l=l, s=s):
                    y = traj(sig)
                    a = 1 - self.s2 * y[k]
                    return 2 * (s - l * a) * (-self.s2 * y[col * p + k]) / sig
                kdiag[k] = quad(lambda u, g=g: g(u, 1), 0, game.T, **opts)[0]
                c0 += mult[k] * quad(lambda u, g=g: g(u, 2), 0, game.T, **opts)[0]
        return c0, (self.Q * kdiag[inv]) @ self.Q.T

    def truth_sd(self, coef) -> float:
        """Standard deviation of c0 + x' K x under x ~ N(0, Sigma): Var(x' K x) = 2 tr((K Sigma)^2)."""
        KS = coef[1] @ self.Sigma
        return float(np.sqrt(2.0 * np.trace(KS @ KS)))

    # ----- standard errors -----------------------------------------------------------------------------------------
    def shape_se(self, X: np.ndarray, game: Game, knob: int, points: np.ndarray | None = None, eps: float = 1e-6,
                 scale: float | None = None):
        """SHAPE and its standard error sigma_hat(z) / sqrt(n), at the sample points or at the rows of `points`.

        The estimated influence function psi_z(z_j) is the derivative of the computed estimate phi_hat(z) as the
        sample second moment M moves in the direction z_j z_j' - M, which is how the empirical distribution moves
        when mass is added at z_j. With M = V diag(ell) V', this direction changes ell by diag(D_j),
        D_j = V' (z_j z_j' - M) V, and rotates V by Omega_j with entries (D_j)_ab / (ell_b - ell_a), which moves Ss
        and S by [Ss, Omega] and [S, Omega] and Kt by [Omega, Kt]. The derivatives of the coefficient arrays in each
        eigenvalue come from central differences, with the d perturbed eigenvalue vectors batched ten to a run of
        the algorithm. Returns (estimates, standard errors, (c0, K)).
        """
        ell, V, Ss, S = self.sample_spectrum(X)
        n, d = X.shape
        kap_s, kap, gam_s, gam = self._coefs(ell, game, knob, scale)
        Kt = kap_s * Ss + kap * S
        c0 = gam_s @ np.diag(Ss) + gam @ np.diag(S)
        step = eps * np.max(ell)
        up = self._coefs_of_rows(ell[None, :] + step * np.eye(d), game, knob, scale)
        dn = self._coefs_of_rows(ell[None, :] - step * np.eye(d), game, knob, scale)
        dmaps = [(u - v) / (2 * step) for u, v in zip(up, dn)]                 # (d, d, d) and (d, d): d / d ell_k
        Zt = X @ V
        dl = Zt ** 2 - ell                                                     # diag(D_j), (n, d)
        gap = ell[None, :] - ell[:, None]                                      # ell_b - ell_a
        small = np.abs(gap) < 1e-14 * np.max(ell)
        inv_gap = np.where(small, 0.0, 1.0 / np.where(small, 1.0, gap))
        Om = Zt[:, :, None] * Zt[:, None, :] * inv_gap                         # (n, d, d)
        dkap_s = np.einsum("jk,kab->jab", dl, dmaps[0])
        dkap = np.einsum("jk,kab->jab", dl, dmaps[1])
        dSs = Ss @ Om - Om @ Ss
        dS = S @ Om - Om @ S
        dKt = dkap_s * Ss + dkap * S + kap_s * dSs + kap * dS
        B = Om @ Kt - Kt @ Om + dKt                                            # derivative of K in the eigenbasis
        dc0 = dl @ (np.einsum("ki,i->k", dmaps[2], np.diag(Ss)) + np.einsum("ki,i->k", dmaps[3], np.diag(S))) \
            + gam_s @ np.diagonal(dSs, axis1=1, axis2=2).T + gam @ np.diagonal(dS, axis1=1, axis2=2).T
        Pt = Zt if points is None else points @ V
        Z2 = (Pt[:, :, None] * Pt[:, None, :]).reshape(len(Pt), d * d)
        psi = dc0[None, :] + Z2 @ B.reshape(n, d * d).T                        # psi[i, j] = psi_{z_i}(z_j)
        est = c0 + np.einsum("ni,ij,nj->n", Pt, Kt, Pt)
        se = np.sqrt(np.mean(psi ** 2, axis=1) / n)
        return est, se, (c0, V @ Kt @ V.T)

    def shape_se_targets(self, X: np.ndarray, game: Game, knob: int, points: np.ndarray, scale: float | None = None):
        """As `shape_se` at the rows of `points`, by the exact route of the package (shapley_density.inference) on
        the closed-form operations of `SpectralTargetModel`, with one target for each point.

        The algorithm runs together with its derivative in the weight of each point. The influence function of a
        point is that derivative at the sample points, centred. The cost grows with the number of points, where
        `shape_se` handles every point in one pass. Returns (estimates, standard errors, (c0, K)).
        """
        ell, V, Ss, S = self.sample_spectrum(X)
        model = SpectralTargetModel(ell, self.s2, self.th0, Ss, S)
        Zt, Pt = X @ V, points @ V
        if game.learner == "erm":
            res = erm_derivative(model, game.lam, list(Pt), knob, scale)
        else:
            res = gradient_flow_derivative(model, game.T, knob, list(Pt))
        c0, Kt = res["density"]
        psi = np.stack([point_influence(self.evaluate(coef, Zt)) for coef in res["derivatives"]], axis=1)
        return self.evaluate((c0, Kt), Pt), standard_error(psi), (c0, V @ Kt @ V.T)
