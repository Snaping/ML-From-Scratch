"""Gradient-descent base class for linear regression models."""
from __future__ import division

import math

import numpy as np

from mlfromscratch.base import BaseEstimator, RegressorMixin, check_is_fitted
from mlfromscratch.utils.optimization import GradientDescentOptimizer


class LinearModelGD(BaseEstimator, RegressorMixin):
    """Base class for linear models trained by batch gradient descent.

    The model fits ``y = X . coef_ + intercept_`` by minimising the
    (regularised) squared error. A bias column of ones is prepended
    internally, so ``intercept_`` is learned jointly with ``coef_``.

    Subclasses set ``self.regularization`` to an object exposing
    ``__call__(w)`` (the penalty value) and ``grad(w)`` (its gradient); the
    default is no regularization.

    Parameters
    ----------
    max_iter : int, default=100
        Number of gradient-descent iterations.
    learning_rate : float, default=1e-3
        Step size used when updating the weights.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Estimated coefficients (excluding the bias term).
    intercept_ : float
        Estimated bias term.
    training_errors_ : list of float
        Mean (regularised) loss recorded at each iteration.
    """

    def __init__(self, max_iter=100, learning_rate=1e-3):
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        # Default: no regularization. Functions carry a ``grad`` attribute,
        # mirroring the regularization objects in utils.
        self.regularization = lambda w: 0
        self.regularization.grad = lambda w: 0

    def _init_weights(self, n_features):
        """Initialise weights uniformly in [-1/sqrt(N), 1/sqrt(N)]."""
        limit = 1 / math.sqrt(n_features)
        return np.random.uniform(-limit, limit, (n_features,))

    def fit(self, X, y):
        """Fit the linear model by gradient descent."""
        X = np.insert(np.asarray(X, dtype=float), 0, 1, axis=1)
        y = np.asarray(y, dtype=float)
        regularization = self.regularization

        # Gradient and loss of the (regularised) 0.5 * squared error. The
        # gradient is the sum over samples, matching the original mlfromscratch
        # formulation, so default learning rates behave identically.
        def grad_func(w):
            return -(y - X.dot(w)).dot(X) + regularization.grad(w)

        def loss_func(w):
            return np.mean(0.5 * (y - X.dot(w)) ** 2 + regularization(w))

        optimizer = GradientDescentOptimizer(
            learning_rate=self.learning_rate, max_iter=self.max_iter
        )
        w = optimizer.optimize(self._init_weights(X.shape[1]), grad_func, loss_func)

        self.training_errors_ = optimizer.loss_history_
        self.w_ = w
        self.intercept_ = w[0]
        self.coef_ = w[1:]
        return self

    def predict(self, X):
        """Predict target values for samples in ``X``."""
        check_is_fitted(self, "w_")
        X = np.insert(np.asarray(X, dtype=float), 0, 1, axis=1)
        return X.dot(self.w_)
