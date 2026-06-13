"""
mlfromscratch.supervised.regression.linear
============================================

Ordinary linear regression, with optional gradient descent or
closed-form (least-squares) fitting.
"""

from __future__ import division, print_function

import numpy as np

from mlfromscratch.supervised.regression._base import (
    RegressionModel,
    _NO_REG,
)
from mlfromscratch.utils.validation import check_array, check_X_y, check_is_fitted


class LinearRegression(RegressionModel):
    """Ordinary Least Squares linear regression.

    Parameters
    ----------
    n_iterations : int, default=100
        Number of gradient-descent steps (only used when
        ``gradient_descent=True``).
    learning_rate : float, default=0.001
        Step size for gradient descent.
    gradient_descent : bool, default=True
        If ``False``, use the closed-form least-squares solution
        (Moore-Penrose pseudo-inverse).

    Attributes
    ----------
    w_ : np.ndarray
        Fitted weight vector (bias at index 0).
    training_errors_ : list of float
        MSE at each iteration (gradient-descent mode only).

    See Also
    --------
    sklearn.linear_model.LinearRegression : Scikit-learn equivalent.
    """

    def __init__(
        self,
        n_iterations: int = 100,
        learning_rate: float = 0.001,
        gradient_descent: bool = True,
    ):
        self.gradient_descent = gradient_descent
        super().__init__(n_iterations=n_iterations, learning_rate=learning_rate)
        # No regularisation
        self.regularization = _NO_REG

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegression":
        """Fit the linear model.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        y : np.ndarray of shape (n_samples,)

        Returns
        -------
        self
        """
        if not self.gradient_descent:
            # Closed-form: least squares via SVD
            X, y = check_X_y(X, y, add_bias=True)
            XtX = X.T.dot(X)
            U, S, V = np.linalg.svd(XtX)
            S = np.diag(S)
            XtX_inv = V.dot(np.linalg.pinv(S)).dot(U.T)
            self.w_ = XtX_inv.dot(X.T).dot(y)
            self._fitted = True
            self.training_errors_ = []
            return self
        return super().fit(X, y)
