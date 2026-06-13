"""Logistic regression classifier (gradient descent or Newton's method)."""
from __future__ import division

import math

import numpy as np

from mlfromscratch.base import BaseEstimator, ClassifierMixin, check_is_fitted
from mlfromscratch.utils import make_diagonal


def _sigmoid(x):
    """Numerically stable logistic sigmoid."""
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


class LogisticRegression(BaseEstimator, ClassifierMixin):
    """Binary logistic regression classifier.

    Mirrors the original mlfromscratch implementation (no separate intercept
    term; scale/normalise inputs beforehand) while moving the iteration count
    into the constructor as ``max_iter`` and exposing a scikit-learn-style
    ``fit``/``predict``/``score`` API.

    Parameters
    ----------
    learning_rate : float, default=0.1
        Step size for the gradient-descent updates.
    max_iter : int, default=4000
        Number of training iterations.
    gradient_descent : bool, default=True
        If True, optimise by gradient descent; otherwise use a Newton's-method
        batch update (iteratively reweighted least squares).

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Learned weights.
    classes_ : ndarray
        The class labels seen during fit (expected to be ``{0, 1}``).
    """

    def __init__(self, learning_rate=0.1, max_iter=4000, gradient_descent=True):
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.gradient_descent = gradient_descent

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.classes_ = np.unique(y)

        n_features = X.shape[1]
        limit = 1 / math.sqrt(n_features)
        param = np.random.uniform(-limit, limit, (n_features,))

        for _ in range(self.max_iter):
            y_pred = _sigmoid(X.dot(param))
            if self.gradient_descent:
                param -= self.learning_rate * -(y - y_pred).dot(X)
            else:
                # Newton's method / IRLS batch update.
                grad = _sigmoid(X.dot(param)) * (1 - _sigmoid(X.dot(param)))
                diag_gradient = make_diagonal(grad)
                param = np.linalg.pinv(
                    X.T.dot(diag_gradient).dot(X)
                ).dot(X.T).dot(diag_gradient.dot(X).dot(param) + y - y_pred)

        self.coef_ = param
        self.param_ = param
        return self

    def predict(self, X):
        check_is_fitted(self, "param_")
        X = np.asarray(X, dtype=float)
        return np.round(_sigmoid(X.dot(self.param_))).astype(int)
