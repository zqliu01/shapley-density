"""The operations that the algorithms ask of a model.

The algorithms never look inside a parameter. `theta` is whatever the model uses for a parameter value, and a
"direction" whatever it uses for an element of the parameter space; the algorithms only add and scale directions,
so arrays and tensors both work. A model carries several directions at once, as a list: one for each utility, or
one for each component into which it chooses to split a direction.

The density is a sum, over the steps or the nodes, of pairings of a direction with the loss gradient of every
point. The model computes each pairing and the algorithm scales and adds them. A pairing is a list of arrays in
whatever form the model holds a density: the values at the sample points, or the coefficients of a function of the
point when the pairing has a closed form.

There are two ways to write a model.
  - Derive from `AutodiffModel`. It supplies every operation for a differentiable loss by automatic
    differentiation, and a subclass overrides the operations for which the problem has a better form.
  - Derive from `Model` and supply the operations in a representation of your own. The simulation study of the
    paper does this for Gaussian models.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

FLOW_OPERATIONS = ("step", "zero_directions", "hessian_products")
ERM_OPERATIONS = ("fit", "solve")
EXACT_OPERATIONS = ("target_gradients", "target_hessian_products", "utility_hessian_products",
                    "third_derivative_products", "second_pairings")


class Model(ABC):
    """A model: the operations of the algorithms, each a derivative or a solve at a given parameter. A model keeps
    nothing between calls.

    What a model must supply depends on what is run with it, and each function checks this before it starts.
      every function               initial, utility_gradients, pairings
      gradient_flow                step, zero_directions, hessian_products
      erm                          fit, solve
      gradient_flow_derivative     those of gradient_flow and the five operations of the exact standard errors
      erm_derivative               those of erm and the five operations of the exact standard errors
    The remaining operations have defaults.
    """

    # ----- every function -------------------------------------------------------------------------------------------
    @abstractmethod
    def initial(self):
        """theta_0, the parameter before training."""

    @abstractmethod
    def utility_gradients(self, theta) -> tuple[list, list | None]:
        """The gradients of the utilities at theta, as a list like the list of directions, and the values of the
        utilities there. The values may be None; `gradient_flow` then returns no G."""

    @abstractmethod
    def pairings(self, theta, vs: list) -> list:
        """<v, gradient of the loss of every point at theta> for each direction v, as a list of new arrays in the
        form in which the model holds a density."""

    def result(self, total: list):
        """What a function returns from a sum of pairings. By default the sum itself."""
        return total

    # ----- Algorithm 2, gradient flow -------------------------------------------------------------------------------
    def step(self, theta, h: float):
        """theta - h * (gradient of the training risk at theta): one step of gradient descent, as a new object.
        The algorithm keeps the parameters of the path, so a step must not change theta in place."""
        raise NotImplementedError

    def zero_directions(self) -> list:
        """The list of zero directions. The backward recursion updates them in place, so they must be new objects
        on every call."""
        raise NotImplementedError

    def hessian_products(self, theta, vs: list) -> list:
        """[H(theta) v for v in vs], with H the Hessian of the training risk. It must also accept the derivative of
        a parameter in the weight of a target, which is an element of the parameter space like a direction."""
        raise NotImplementedError

    # ----- Algorithm 1, penalized risk minimization -----------------------------------------------------------------
    def fit(self, mass: float, penalty: float, start):
        """The minimizer of mass * risk + penalty / 2 * ||theta - theta_0||^2. `start` is the fit at the previous
        node, or theta_0 at the first one."""
        raise NotImplementedError

    def solve(self, theta, mass: float, penalty: float, vs: list) -> list:
        """[(mass * H(theta) + penalty * I)^{-1} v for v in vs]."""
        raise NotImplementedError

    # ----- exact standard errors ------------------------------------------------------------------------------------
    # A target is a direction in which the weights of the training risk move, with a loss l_c; see `inference`.
    def target_gradients(self, theta, targets: list) -> list:
        """[grad l_c(theta) for each target]."""
        raise NotImplementedError

    def target_hessian_products(self, theta, targets: list, vs: list) -> list:
        """[[Hess l_c(theta) v for v in vs] for each target]."""
        raise NotImplementedError

    def utility_hessian_products(self, theta, taus: list) -> list:
        """For each tau, the Hessians of the utilities at theta times tau, as a list like the list of directions."""
        raise NotImplementedError

    def third_derivative_products(self, theta, taus: list, vs: list) -> list:
        """[[D^3 L(theta)[tau, v] for v in vs] for tau in taus], with D^3 L the third derivative of the training
        risk."""
        raise NotImplementedError

    def second_pairings(self, theta, vs: list, tau) -> list:
        """<v, Hess l(z, theta) tau> for every point z and each v, in the form of `pairings`."""
        raise NotImplementedError

    # ----- optional -------------------------------------------------------------------------------------------------
    def store(self, theta):
        """A parameter as it is kept at a checkpoint, for example off the device. By default the parameter."""
        return theta

    def load(self, stored):
        """The parameter back from `store`."""
        return stored

    def sync(self) -> None:
        """Waits for pending work on the device, before a time is read. By default nothing."""
        return None

    def finite(self, theta) -> bool:
        """Whether a gradient descent run that ends at theta has stayed finite. By default not checked."""
        return True


def require(model, operations: tuple[str, ...], by: str) -> None:
    """Raises, before `by` computes anything, if the model does not supply these operations."""
    if not isinstance(model, Model):
        raise TypeError(f"{by} takes a model that derives from shapley_density.Model, not {type(model).__name__}")
    missing = [name for name in operations if getattr(type(model), name) is getattr(Model, name)]
    if missing:
        raise NotImplementedError(f"{by} needs {', '.join(missing)}, which {type(model).__name__} does not supply")
