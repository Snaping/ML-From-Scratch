"""Elastic Net regression (combined L1 + L2 regularisation).

Like :class:`~mlfromscratch.supervised.regression.lasso.Lasso`, the original
implementation applies a polynomial expansion + normalisation inside
``fit``/``predict``; that behaviour is preserved and exposed via ``degree``.
"""
from __future__ import division

from mlfromscratch.utils import normalize, polynomial_features
from ._regularization import l1_l2_regularization
from ._base import LinearModelGD


class ElasticNet(LinearModelGD):
    """Linear regression with combined L1 and L2 priors as regulariser.

    Parameters
    ----------
    alpha : float, default=1.0
        Overall regularization strength.
    l1_ratio : float, default=0.5
        Mixing parameter, ``0 <= l1_ratio <= 1``. ``l1_ratio=1`` is L1 only,
        ``l1_ratio=0`` is L2 only.
    degree : int, default=1
        Degree of the polynomial feature expansion applied before fitting.
    max_iter : int, default=3000
        Number of gradient-descent iterations.
    learning_rate : float, default=0.01
        Gradient-descent step size.
    """

    def __init__(self, alpha=1.0, l1_ratio=0.5, degree=1, max_iter=3000,
                 learning_rate=0.01):
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.degree = degree
        super(ElasticNet, self).__init__(max_iter=max_iter, learning_rate=learning_rate)
        self.regularization = l1_l2_regularization(alpha=alpha, l1_ratio=l1_ratio)

    def fit(self, X, y):
        X = normalize(polynomial_features(X, degree=self.degree))
        return super(ElasticNet, self).fit(X, y)

    def predict(self, X):
        X = normalize(polynomial_features(X, degree=self.degree))
        return super(ElasticNet, self).predict(X)
