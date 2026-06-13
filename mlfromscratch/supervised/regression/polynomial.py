"""Polynomial regression (linear model on polynomial features)."""
from __future__ import division

from mlfromscratch.utils import polynomial_features
from ._base import LinearModelGD


class PolynomialRegression(LinearModelGD):
    """Non-linear regression via a polynomial expansion of the features.

    The features are expanded to the given ``degree`` and an ordinary
    (unregularised) linear model is fitted on the expanded features.

    Parameters
    ----------
    degree : int, default=2
        Degree of the polynomial feature expansion.
    max_iter : int, default=3000
        Number of gradient-descent iterations.
    learning_rate : float, default=1e-3
        Gradient-descent step size.
    """

    def __init__(self, degree=2, max_iter=3000, learning_rate=1e-3):
        self.degree = degree
        super(PolynomialRegression, self).__init__(
            max_iter=max_iter, learning_rate=learning_rate
        )

    def fit(self, X, y):
        X = polynomial_features(X, degree=self.degree)
        return super(PolynomialRegression, self).fit(X, y)

    def predict(self, X):
        X = polynomial_features(X, degree=self.degree)
        return super(PolynomialRegression, self).predict(X)
