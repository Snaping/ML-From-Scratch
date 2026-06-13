"""Lasso regression (L1-regularised linear regression).

Note (preserved behaviour): the original mlfromscratch ``LassoRegression``
bakes a polynomial-feature expansion + L2 normalisation into ``fit``/
``predict``. That behaviour is kept here but made explicit through the
``degree`` parameter, which now defaults to ``1`` (i.e. linear).
"""
from __future__ import division

from mlfromscratch.utils import normalize, polynomial_features
from ._regularization import l1_regularization
from ._base import LinearModelGD


class Lasso(LinearModelGD):
    """Linear model trained with an L1 prior as regulariser.

    Parameters
    ----------
    alpha : float, default=1.0
        L1 regularization strength (induces sparse coefficients).
    degree : int, default=1
        Degree of the polynomial feature expansion applied before fitting.
    max_iter : int, default=3000
        Number of gradient-descent iterations.
    learning_rate : float, default=0.01
        Gradient-descent step size.
    """

    def __init__(self, alpha=1.0, degree=1, max_iter=3000, learning_rate=0.01):
        self.alpha = alpha
        self.degree = degree
        super(Lasso, self).__init__(max_iter=max_iter, learning_rate=learning_rate)
        self.regularization = l1_regularization(alpha=alpha)

    def fit(self, X, y):
        X = normalize(polynomial_features(X, degree=self.degree))
        return super(Lasso, self).fit(X, y)

    def predict(self, X):
        X = normalize(polynomial_features(X, degree=self.degree))
        return super(Lasso, self).predict(X)
