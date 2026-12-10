"""Every operation of `Model` for any differentiable loss, by automatic differentiation (PyTorch).

A problem that has a better form for some operations derives from `AutodiffModel` and overrides those: the
operations call each other through the model, so that a faster Hessian-vector product, for example, also speeds
up the solves and the fits. An override must compute the same quantity as the method it replaces.

The parameter is one flat tensor. The model is described by

  point_losses(theta, start, stop) -> (m,)  the losses of the training points start, ..., stop - 1;
  utilities                                 a dict name -> (number of items, items(theta, start, stop) -> (m,)):
                                            each utility is the mean of its items (for a held-out log-likelihood,
                                            the log-likelihoods of the held-out observations);
and optionally
  weights                                   the weights m of the n training points, ones by default: the training
                                            risk is mean_i m_i l(z_i, theta), and `reweighted` gives the same model
                                            with other weights;
  risk(theta) -> scalar                     the training risk computed in another way, for example in one batch
                                            on the device. It replaces the weighted mean of the point losses, so
                                            it must carry its own weights.

Gradients of the risk and of the utilities use reverse mode, Hessian-vector products a second reverse pass that
shares the first among the directions, and the pairing of a direction with the loss gradient of every point uses
forward mode, so that no per-point gradient is ever stored. Points and items are processed in chunks.

The model also supplies the operations of the exact route for standard errors (shapley_density.inference). There a
target is an array of n weights d, whose loss is mean_i d_i l(z_i, theta), or a function theta -> loss for a point
outside the sample. The third derivative of the risk uses a third reverse pass, and the pairing of two directions
with the loss Hessian of every point uses forward mode twice.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import torch
from torch.func import jvp, vmap

from .model import Model


class AutodiffModel(Model):
    def __init__(self, theta0: torch.Tensor, point_losses: Callable, n_points: int,
                 utilities: dict[str, tuple[int, Callable]], weights=None, risk: Callable | None = None,
                 chunk: int = 64) -> None:
        if risk is not None and weights is not None:
            raise ValueError("give either weights or a risk that carries its own weights, not both")
        self.theta0, self.point_losses, self.n = theta0, point_losses, n_points
        self.utilities, self.chunk = utilities, chunk
        self.weights = None if weights is None else self._per_point(weights, "weights")
        self._risk = risk

    def _per_point(self, values, name: str) -> torch.Tensor:
        """`values` as a tensor of shape (n,), one value per training point. A column or a row of n values is
        flattened; any other shape is refused, because it would broadcast against the losses of the points."""
        x = torch.as_tensor(values, dtype=self.theta0.dtype, device=self.theta0.device)
        if x.numel() != self.n or x.squeeze().ndim > 1:
            raise ValueError(f"{name} must hold one value for each of the {self.n} training points; "
                             f"got shape {tuple(x.shape)}")
        return x.reshape(-1)

    def _losses(self, theta: torch.Tensor, i: int, j: int) -> torch.Tensor:
        """The losses of the training points i, ..., j - 1, checked to have shape (j - i,)."""
        losses = self.point_losses(theta, i, j)
        if losses.shape != (j - i,):
            raise ValueError(f"point_losses must return one loss per point, a tensor of shape ({j - i},) for points "
                             f"{i} to {j - 1}; got shape {tuple(losses.shape)}")
        return losses

    def risk(self, theta: torch.Tensor) -> torch.Tensor:
        """The training risk at theta: the risk given to the model, or else the weighted mean of the point losses.
        A subclass may define it in another way."""
        return self.weighted_mean_loss(theta) if self._risk is None else self._risk(theta)

    @property
    def own_risk(self) -> bool:
        """Whether the risk is computed in another way than from the point losses and the weights."""
        return self._risk is not None or type(self).risk is not AutodiffModel.risk

    def weighted_mean_loss(self, theta: torch.Tensor) -> torch.Tensor:
        """The training risk mean_i m_i l(z_i, theta), from the losses of the points."""
        total = 0.0
        for i in range(0, self.n, self.chunk):
            j = min(i + self.chunk, self.n)
            losses = self._losses(theta, i, j)
            total = total + (losses if self.weights is None else self.weights[i:j] * losses).sum()
        return total / self.n

    def reweighted(self, weights) -> AutodiffModel:
        """A model with the same point losses and utilities and with the weights m of the training points. It is a
        plain `AutodiffModel`: operations that a subclass overrides are not carried over, because a closed form may
        depend on the weights."""
        if self.own_risk:
            raise ValueError("this model has its own risk; build the reweighted model with the reweighted risk")
        return AutodiffModel(self.theta0, self.point_losses, self.n, self.utilities, weights, None, self.chunk)

    # ----- parameters -------------------------------------------------------------------------------------------
    def initial(self) -> torch.Tensor:
        return self.theta0.clone()

    def step(self, theta: torch.Tensor, h: float) -> torch.Tensor:
        th = theta.detach().requires_grad_(True)
        g = torch.autograd.grad(self.risk(th), th)[0]
        return (theta - h * g).detach()

    def store(self, theta: torch.Tensor) -> torch.Tensor:
        return theta.cpu()

    def load(self, stored: torch.Tensor) -> torch.Tensor:
        return stored.to(self.theta0.device)

    def sync(self) -> None:
        if self.theta0.device.type == "cuda":
            torch.cuda.synchronize()

    def finite(self, theta: torch.Tensor) -> bool:
        return bool(torch.isfinite(theta).all())

    # ----- directions -------------------------------------------------------------------------------------------
    def zero_directions(self) -> list[torch.Tensor]:
        return [torch.zeros_like(self.theta0) for _ in self.utilities]

    def hessian_products(self, theta: torch.Tensor, vs: list[torch.Tensor]) -> list[torch.Tensor]:
        th = theta.detach().requires_grad_(True)
        g = torch.autograd.grad(self.risk(th), th, create_graph=True)[0]
        if not g.requires_grad:                               # a risk that is affine in theta: its Hessian is zero
            return [torch.zeros_like(theta) for _ in vs]
        return [torch.autograd.grad(g @ v, th, retain_graph=j < len(vs) - 1)[0] for j, v in enumerate(vs)]

    def utility_gradients(self, theta: torch.Tensor) -> tuple[list[torch.Tensor], list[float]]:
        gradients, values = [], []
        for count, items in self.utilities.values():
            g, total = torch.zeros_like(theta), 0.0
            for i in range(0, count, self.chunk):
                th = theta.detach().requires_grad_(True)
                s = items(th, i, min(i + self.chunk, count)).sum()
                g += torch.autograd.grad(s, th)[0]
                total += float(s.detach())
            gradients.append(g / count)
            values.append(total / count)
        return gradients, values

    def utility_values(self, theta: torch.Tensor) -> dict[str, float]:
        """The utilities at theta."""
        return {name: float(torch.cat([items(theta, i, min(i + self.chunk, count))
                                       for i in range(0, count, self.chunk)]).mean())
                for name, (count, items) in self.utilities.items()}

    # ----- the density ------------------------------------------------------------------------------------------
    @staticmethod
    def _double(x: torch.Tensor) -> torch.Tensor:
        """In double precision: on the device, or on the CPU for a device without float64 (Apple MPS)."""
        return x.cpu().double() if x.device.type == "mps" else x.double()

    def pairings(self, theta: torch.Tensor, vs: list[torch.Tensor]) -> list[torch.Tensor]:
        """<v, grad l(z, theta)> for every training point z (rows) and every direction v (columns), in double
        precision and on the device of the parameter."""
        V = torch.stack(vs)
        out = []
        for i in range(0, self.n, self.chunk):
            j = min(i + self.chunk, self.n)
            out.append(vmap(lambda v: jvp(lambda th: self._losses(th, i, j), (theta,), (v,))[1])(V).detach().T)  # noqa: B023
        return [self._double(torch.cat(out))]

    def result(self, total: list[torch.Tensor]):
        """The density at the training points: an array with one row per point and one column per utility."""
        return total[0].cpu().numpy()

    # ----- Algorithm 1 ------------------------------------------------------------------------------------------
    def solve(self, theta: torch.Tensor, mass: float, penalty: float, vs: list[torch.Tensor], tol: float = 1e-10,
              max_iter: int = 500) -> list[torch.Tensor]:
        """(mass * H(theta) + penalty * I)^{-1} v for each v, by conjugate gradients on all of them together.

        A system is finished when its residual is below `tol` times the norm of v, or below what the precision of
        the parameter allows, and is then left alone while the others go on. The solution for v = 0 is 0. A warning
        is given if `max_iter` iterations do not finish every system.
        """
        def apply(ps):
            return [mass * hp + penalty * p for hp, p in zip(self.hessian_products(theta, ps), ps)]

        tol = max(tol, 50 * torch.finfo(self.theta0.dtype).eps)
        xs = [torch.zeros_like(v) for v in vs]
        rs = [v.clone() for v in vs]
        ps = [v.clone() for v in vs]
        rr = [(r * r).sum() for r in rs]
        norms = [torch.linalg.norm(v) for v in vs]

        def unfinished() -> list[int]:
            return [j for j in range(len(vs)) if torch.sqrt(rr[j]) > tol * norms[j]]

        for _ in range(max_iter):
            active = unfinished()
            if not active:
                break
            for j, Ap in zip(active, apply([ps[j] for j in active])):
                alpha = rr[j] / (ps[j] * Ap).sum()
                xs[j], rs[j] = xs[j] + alpha * ps[j], rs[j] - alpha * Ap
                new = (rs[j] * rs[j]).sum()
                ps[j] = rs[j] + (new / rr[j]) * ps[j]
                rr[j] = new
        else:
            left = unfinished()
            if left:
                worst = max(float(torch.sqrt(rr[j]) / norms[j]) for j in left)
                warnings.warn(f"conjugate gradients stopped after {max_iter} iterations with a relative residual of "
                              f"{worst:.1e} (tolerance {tol:.1e})", RuntimeWarning, stacklevel=2)
        return xs

    def fit(self, mass: float, penalty: float, start: torch.Tensor, tol: float = 1e-9, max_iter: int = 100):
        """The minimizer of mass * risk + penalty / 2 * ||theta - theta_0||^2, by Newton's method: conjugate
        gradients for the step, and halving until the objective is finite and does not increase by more than its
        own rounding error.

        The gradient is the sum of two terms that cancel at the minimizer, mass times the gradient of the risk and
        the gradient of the penalty. The fit is finished when its norm is at most `tol` times the sum of the norms
        of the two terms, where `tol` is not smaller than the rounding error in the precision of the parameter.
        The rule is relative, so the fit does not change when the risk and the penalty are multiplied by the same
        constant. If no step is accepted or `max_iter` steps do not finish it, the last accepted parameter is
        returned with a warning.
        """
        def objective(th):
            with torch.no_grad():
                return float(mass * self.risk(th) + 0.5 * penalty * ((th - self.theta0) ** 2).sum())

        eps = torch.finfo(self.theta0.dtype).eps
        theta = start.detach()
        finished = False
        for _ in range(max_iter):
            th = theta.detach().requires_grad_(True)
            g_risk, g_penalty = mass * torch.autograd.grad(self.risk(th), th)[0], penalty * (theta - self.theta0)
            g = g_risk + g_penalty
            norm = float(torch.linalg.norm(g))
            reach = max(tol, 50 * eps) * float(torch.linalg.norm(g_risk) + torch.linalg.norm(g_penalty))
            if norm <= reach:
                finished = True
                break
            move = self.solve(theta, mass, penalty, [-g])[0]
            size, f0, candidate = 1.0, objective(theta), None
            slack = 100 * eps * abs(f0)                       # close to the minimum a good step changes f by less
            while size > 1e-12:
                trial = theta + size * move
                f1 = objective(trial)
                if f1 == f1 and f1 <= f0 + slack:             # finite (not NaN) and not larger
                    candidate = trial
                    break
                size /= 2
            if candidate is None:                             # no step lowers the objective: keep theta
                break
            theta = candidate
        if not finished:
            warnings.warn(f"the fit at mass {mass:g} stopped with a gradient of norm {norm:.1e} "
                          f"(tolerance {reach:.1e})", RuntimeWarning, stacklevel=2)
        return theta

    # ----- standard errors: the operations of the exact route (shapley_density.inference) -----------------------
    # A target is an array of n weights d, whose loss is mean_i d_i l(z_i, theta), or a function theta -> loss.
    def _target_pieces(self, target) -> list[Callable]:
        """The loss of a target as functions of theta whose sum it is, one for each chunk of points with weight."""
        if callable(target):
            return [target]
        d = self._per_point(target, "a target given as weights") / self.n
        return [lambda th, i=i: (d[i:i + self.chunk] * self._losses(th, i, min(i + self.chunk, self.n))).sum()
                for i in range(0, self.n, self.chunk) if bool((d[i:i + self.chunk] != 0).any())]

    @staticmethod
    def _grad(value: torch.Tensor, th: torch.Tensor, differentiable: bool = False) -> torch.Tensor:
        """Gradient of a scalar in th, and zero if the scalar does not depend on th."""
        if not value.requires_grad:
            return torch.zeros_like(th)
        g = torch.autograd.grad(value, th, create_graph=differentiable, retain_graph=True, allow_unused=True)[0]
        return torch.zeros_like(th) if g is None else g

    def _products(self, pieces: list[Callable], theta: torch.Tensor, vs: list[torch.Tensor]) -> list[torch.Tensor]:
        """Hessian of the sum of the pieces at theta, times each v."""
        totals = [torch.zeros_like(theta) for _ in vs]
        for piece in pieces:
            th = theta.detach().requires_grad_(True)
            g = self._grad(piece(th), th, differentiable=True)
            for total, v in zip(totals, vs):
                total += self._grad(g @ v, th)
        return totals

    def target_gradients(self, theta: torch.Tensor, targets: list) -> list[torch.Tensor]:
        gradients = []
        for target in targets:
            total = torch.zeros_like(theta)
            for piece in self._target_pieces(target):
                th = theta.detach().requires_grad_(True)
                total += self._grad(piece(th), th)
            gradients.append(total)
        return gradients

    def target_hessian_products(self, theta: torch.Tensor, targets: list, vs: list[torch.Tensor]) -> list[list]:
        return [self._products(self._target_pieces(target), theta, vs) for target in targets]

    def utility_hessian_products(self, theta: torch.Tensor, taus: list[torch.Tensor]) -> list[list]:
        """For each tau, the Hessian of every utility at theta times tau."""
        by_utility = []
        for count, items in self.utilities.values():
            pieces = [lambda th, i=i, count=count, items=items: items(th, i, min(i + self.chunk, count)).sum() / count
                      for i in range(0, count, self.chunk)]
            by_utility.append(self._products(pieces, theta, taus))
        return [[products[c] for products in by_utility] for c in range(len(taus))]

    def third_derivative_products(self, theta: torch.Tensor, taus: list[torch.Tensor],
                                  vs: list[torch.Tensor]) -> list[list]:
        """D^3 L(theta)[tau, v] for each tau and each v: a third reverse pass through H(theta) tau, which shares
        the first pass among all of them and the second among the directions v."""
        th = theta.detach().requires_grad_(True)
        g = self._grad(self.risk(th), th, differentiable=True)
        out = []
        for tau in taus:
            product = self._grad(g @ tau, th, differentiable=True)
            out.append([self._grad(product @ v, th) for v in vs])
        return out

    def second_pairings(self, theta: torch.Tensor, vs: list[torch.Tensor], tau: torch.Tensor) -> list[torch.Tensor]:
        """<v, Hess l(z, theta) tau> for every training point z (rows) and every direction v (columns), by forward
        mode along tau and then along v."""
        V = torch.stack(vs)
        out = []
        for i in range(0, self.n, self.chunk):
            j = min(i + self.chunk, self.n)

            def along_tau(th, i=i, j=j):
                return jvp(lambda t: self._losses(t, i, j), (th,), (tau,))[1]

            out.append(vmap(lambda v: jvp(along_tau, (theta,), (v,))[1])(V).detach().T)  # noqa: B023
        return [self._double(torch.cat(out))]
