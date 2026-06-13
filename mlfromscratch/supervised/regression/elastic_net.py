"""
mlfromscratch.supervised.regression.elastic_net
==================================================

Elastic Net regression (combined L1 + L2 regularisation).
"""

from __future__ import division, print_function

import numpy as np

from mlfromscratch.supervised.regression._base import (
    RegressionModel,
    L1L2Regularization,
)
from mlfromscratch.utils.data_manipulation import normalize, polynomial_features


class ElasticNet(RegressionModel):
    """Elastic Net regression.

    Combines L1 and L2 penalties with a mixing parameter ``l1_ratio``.

    Parameters
    ----------
    degree : int, default=1
        Polynomial feature expansion degree.
    alpha : float, default=0.05
        Overall regularisation strength.  Alias: ``reg_factor``.
    l1_ratio : float, default=0.5
        Mixing parameter.  ``l1_ratio=1`` → pure Lasso, ``l1_ratio=0`` → pure Ridge.
    n_iterations : int, default=3000
    learning_rate : float, default=0.01

    See Also
    --------
    sklearn.linear_model.ElasticNet : Scikit-learn equivalent.
    """

    def __init__(
        self,
        degree: int = 1,
        alpha: float = 0.05,
        l1_ratio: float = 0.5,
        n_iterations: int = 3000,
        learning_rate: float = 0.01,
        reg_factor: float = None,  # backward-compat alias
    ):
        self.degree = degree
        self.l1_ratio = l1_ratio
        if reg_factor is not None:
            alpha = reg_factor
        self.alpha = alpha
        super().__init__(n_iterations=n_iterations, learning_rate=learning_rate)
        self.regularization = L1L2Regularization(alpha=alpha, l1_ratio=l1_ratio)

    def _transform_X(self, X: np.ndarray) -> np.ndarray:
        return normalize(polynomial_features(X, degree=self.degree))
