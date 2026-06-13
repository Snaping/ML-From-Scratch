"""
mlfromscratch.supervised.regression.polynomial
=================================================

Polynomial regression and polynomial ridge regression.
"""

from __future__ import division, print_function

import numpy as np

from mlfromscratch.supervised.regression._base import (
    RegressionModel,
    L2Regularization,
    _NO_REG,
)
from mlfromscratch.utils.data_manipulation import normalize, polynomial_features


class PolynomialRegression(RegressionModel):
    """Polynomial regression.

    Applies a polynomial feature transformation of the specified degree
    before fitting a linear model.

    Parameters
    ----------
    degree : int, default=2
        Degree of the polynomial feature expansion.
    n_iterations : int, default=3000
    learning_rate : float, default=0.001
    """

    def __init__(
        self,
        degree: int = 2,
        n_iterations: int = 3000,
        learning_rate: float = 0.001,
    ):
        self.degree = degree
        super().__init__(n_iterations=n_iterations, learning_rate=learning_rate)
        self.regularization = _NO_REG

    def _transform_X(self, X: np.ndarray) -> np.ndarray:
        return polynomial_features(X, degree=self.degree)


class PolynomialRidgeRegression(RegressionModel):
    """Polynomial ridge regression.

    Combines polynomial feature expansion with L2 regularisation.

    Parameters
    ----------
    degree : int, default=2
    alpha : float, default=1.0
        Regularisation strength.  Alias: ``reg_factor``.
    n_iterations : int, default=3000
    learning_rate : float, default=0.01
    """

    def __init__(
        self,
        degree: int = 2,
        alpha: float = 1.0,
        n_iterations: int = 3000,
        learning_rate: float = 0.01,
        reg_factor: float = None,  # backward-compat alias
    ):
        self.degree = degree
        if reg_factor is not None:
            alpha = reg_factor
        self.alpha = alpha
        super().__init__(n_iterations=n_iterations, learning_rate=learning_rate)
        self.regularization = L2Regularization(alpha=alpha)

    def _transform_X(self, X: np.ndarray) -> np.ndarray:
        return normalize(polynomial_features(X, degree=self.degree))
