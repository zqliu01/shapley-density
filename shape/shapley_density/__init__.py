"""SHAPE, the plug-in estimator of the Shapley density: Algorithm 1 (penalized risk minimization) and Algorithm 2
(gradient flow) of the paper, and their standard errors.

    from shapley_density import AutodiffModel, Model, erm, gradient_flow
    from shapley_density import erm_derivative, gradient_flow_derivative, reweighting_derivative
    from shapley_density import group_influence, point_influence, standard_error

`AutodiffModel` needs PyTorch and is imported on first use; the algorithms themselves need only NumPy.
"""

from .algorithms import erm, gradient_flow
from .inference import (
    erm_derivative,
    gradient_flow_derivative,
    group_influence,
    point_influence,
    reweighting_derivative,
    standard_error,
)
from .model import Model

__all__ = ["AutodiffModel", "Model", "erm", "erm_derivative", "gradient_flow", "gradient_flow_derivative",
           "group_influence", "point_influence", "reweighting_derivative", "standard_error"]
__version__ = "0.1.0"


def __getattr__(name: str):
    if name == "AutodiffModel":
        try:
            from .autodiff import AutodiffModel
        except ModuleNotFoundError as error:
            if error.name != "torch":
                raise
            raise ImportError('AutodiffModel needs PyTorch: pip install "shapley-density[autodiff]"') from error

        return AutodiffModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
