"""Ordinary least squares / gradient-descent linear regression."""
from __future__ import division

import numpy as np

from ._base import LinearModelGD


class LinearRegression(LinearModelGD):
    """Ordinary linear regression.

    Two training modes are available:

    * ``gradient_descent=True`` (default) - batch gradient descent (inherited
      from :class:`LinearModelGD`).
    * ``gradient_descent=False`` - a closed-form least-squares solution using
      the Moore-Penrose pseudo-inverse (matches scikit-learn's
      ``LinearRegression`` up to floating-point tolerance).

    Parameters
    ----------
    max_iter : int, default=100
        Number of gradient-descent iterations (ignored in least-squares mode).
    learning_rate : float, default=1e-3
        Gradient-descent step size (ignored in least-squares mode).
    gradient_descent : bool, default=True
        Whether to fit by gradient descent (otherwise least squares).
    """

    def __init__(self, max_iter=100, learning_rate=1e-3, gradient_descent=True):
        self.gradient_descent = gradient_descent
        super(LinearRegression, self).__init__(
            max_iter=max_iter, learning_rate=learning_rate
        )

    def fit(self, X, y):
        if self.gradient_descent:
            return super(LinearRegression, self).fit(X, y)

        # Closed-form least squares via the pseudo-inverse of (X^T X).
        # numpy.linalg.svd returns ``Vh`` (= V^T), so the pseudo-inverse is
        # ``Vh.T @ pinv(S) @ U.T``. (The original mlfromscratch implementation
        # omitted the transpose on Vh, which yields incorrect coefficients;
        # the corrected form below matches numpy.lstsq / scikit-learn.)
        X = np.insert(np.asarray(X, dtype=float), 0, 1, axis=1)
        y = np.asarray(y, dtype=float)
        U, S, Vh = np.linalg.svd(X.T.dot(X))
        S = np.diag(S)
        X_sq_reg_inv = Vh.T.dot(np.linalg.pinv(S)).dot(U.T)
        w = X_sq_reg_inv.dot(X.T).dot(y)

        self.training_errors_ = []
        self.w_ = w
        self.intercept_ = w[0]
        self.coef_ = w[1:]
        return self
