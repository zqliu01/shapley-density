# shapley_density

This package implements SHAPE, the plug-in estimator of the Shapley density from the paper *Shapley Density: A
Population Approach to Data Valuation*. SHAPE estimates the value of every training point for a learning task from
one or a few training runs, without retraining on subsets. The package provides Algorithm 1 (penalized
risk minimization, `erm`) and Algorithm 2 (gradient flow, `gradient_flow`), together with their standard errors.

## Installation

```
pip install -e .                 # needs NumPy
pip install -e ".[autodiff]"     # adds AutodiffModel, which needs PyTorch
```

## Example

A logistic regression valued by the log-likelihood of a held-out set:

```python
import numpy as np
import torch
from shapley_density import (AutodiffModel, erm, gradient_flow, gradient_flow_derivative,
                             group_influence, standard_error)

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
beta = torch.tensor([1.0, -1.0, 0.5])
X, X_test = torch.randn(200, 3), torch.randn(500, 3)
y, y_test = torch.bernoulli(torch.sigmoid(X @ beta)), torch.bernoulli(torch.sigmoid(X_test @ beta))

def log_likelihood(theta, X, y):
    logits = X @ theta
    return y * logits - torch.nn.functional.softplus(logits)

model = AutodiffModel(
    theta0=torch.zeros(3),
    point_losses=lambda theta, i, j: -log_likelihood(theta, X[i:j], y[i:j]),
    n_points=len(X),
    utilities={"held-out": (len(X_test), lambda theta, i, j: log_likelihood(theta, X_test[i:j], y_test[i:j]))},
)
density = gradient_flow(model, horizon=5.0, steps=200)["density"]    # Algorithm 2, shape (200, 1)
density_erm = erm(model, penalty=0.1)["density"]                       # Algorithm 1

group = np.zeros(len(X)); group[:50] = 1                               # the first 50 training points
res = gradient_flow_derivative(model, horizon=5.0, steps=200, targets=[group])
value = group @ res["density"] / len(X)
se = standard_error(group_influence(res["derivatives"][0], res["density"], group))
```

The density has one row per training point and one column per utility. The value of a group is the mean of its
rows times its share of the sample. `erm_derivative` gives the standard errors for Algorithm 1, `point_influence`
gives those of the density at a single point, and `standard_error(psi, clusters=labels)` returns clustered
standard errors. `reweighting_derivative` obtains the same derivatives from two additional training runs per
target, without third derivatives of the risk, which makes it the practical choice for large networks.

## Other models

`AutodiffModel` computes every operation by automatic differentiation. A subclass of `AutodiffModel` can replace
operations that have closed forms, and a subclass of `Model` can use its own parameterization. The operations that
a model supplies are documented in `shapley_density/model.py`. For a small penalty, `erm(..., scale=c)` applies the
change of variable of Algorithm 1, and `gradient_flow(..., segment=s)` reduces memory on long runs by storing every
s-th step of the trajectory.

## Tests

```
pip install -e ".[test]"
pytest
```
