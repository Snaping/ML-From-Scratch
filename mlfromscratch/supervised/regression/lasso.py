"""
mlfromscratch.supervised.regression.lasso
============================================

Lasso (L1-regularised) regression with polynomial feature expansion.
"""

from __future__ import division, print_function

import numpy as np

from mlfromscratch.supervised.regression._base import (
    RegressionModel,
    L1Regularization,
)
from mlfromscratch.utils.data_manipulation import normalize, polynomial_features


class LassoRegression(RegressionModel):
    """Lasso regression (L1-regularised).

    Performs both feature selection (via L1 penalty driving coefficients
    to zero) and shrinkage.

    Parameters
    ----------
    degree : int, default=1
        Polynomial feature expansion degree.
    alpha : float, default=0.05
        Regularisation strength.  Alias: ``reg_factor``.
    n_iterations : int, default=3000
    learning_rate : float, default=0.01

    See Also
    --------
    sklearn.linear_model.Lasso : Scikit-learn equivalent.
    """

    def __init__(
        self,
        degree: int = 1,
        alpha: float = 0.05,
        n_iterations: int = 3000,
        learning_rate: float = 0.01,
        reg_factor: float = None,  # backward-compat alias
    ):
        self.degree = degree
        if reg_factor is not None:
            alpha = reg_factor
        self.alpha = alpha
        super().__init__(n_iterations=n_iterations, learning_rate=learning_rate)
        self.regularization = L1Regularization(alpha=alpha)

    def _transform_X(self, X: np.ndarray) -> np.ndarray:
        return normalize(polynomial_features(X, degree=self.degree))
