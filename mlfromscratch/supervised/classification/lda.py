"""
mlfromscratch.supervised.classification.lda
===============================================

Linear Discriminant Analysis (binary) and Multi-Class LDA.
"""

from __future__ import division, print_function

import matplotlib.pyplot as plt
import numpy as np

from mlfromscratch.base.estimator import ClassifierMixin, TransformerMixin
from mlfromscratch.utils import calculate_covariance_matrix
from mlfromscratch.utils.validation import check_is_fitted


class LDA(ClassifierMixin, TransformerMixin):
    """Linear Discriminant Analysis (Fisher's linear discriminant).

    For binary classification and dimensionality reduction.

    Attributes
    ----------
    w_ : np.ndarray
        Projection vector.
    """

    def fit(self, X, y):
        X1 = X[y == 0]
        X2 = X[y == 1]

        cov1 = calculate_covariance_matrix(X1)
        cov2 = calculate_covariance_matrix(X2)
        cov_tot = cov1 + cov2

        mean1 = X1.mean(0)
        mean2 = X2.mean(0)
        mean_diff = np.atleast_1d(mean1 - mean2)

        self.w_ = np.linalg.pinv(cov_tot).dot(mean_diff)
        self._fitted = True
        return self

    def transform(self, X, y=None):
        check_is_fitted(self)
        return X.dot(self.w_)

    def predict(self, X):
        check_is_fitted(self)
        return np.array([1 * (sample.dot(self.w_) < 0) for sample in X])


class MultiClassLDA(TransformerMixin):
    """Multi-class LDA for dimensionality reduction.

    Parameters
    ----------
    n_components : int, default=2
        Number of discriminant directions.
    solver : str, default='svd'
    """

    def __init__(self, n_components=2, solver="svd"):
        self.n_components = n_components
        self.solver = solver

    def _calculate_scatter_matrices(self, X, y):
        n_features = X.shape[1]
        labels = np.unique(y)

        SW = np.zeros((n_features, n_features))
        for label in labels:
            _X = X[y == label]
            SW += (len(_X) - 1) * calculate_covariance_matrix(_X)

        total_mean = np.mean(X, axis=0)
        SB = np.zeros((n_features, n_features))
        for label in labels:
            _X = X[y == label]
            _mean = np.mean(_X, axis=0)
            SB += len(_X) * np.outer(_mean - total_mean, _mean - total_mean)

        return SW, SB

    def fit(self, X, y=None):
        """Compute the discriminant directions.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        y : np.ndarray of shape (n_samples,)

        Returns
        -------
        self
        """
        SW, SB = self._calculate_scatter_matrices(X, y)
        A = np.linalg.inv(SW).dot(SB)
        eigenvalues, eigenvectors = np.linalg.eigh(A)
        idx = eigenvalues.argsort()[::-1]
        self.components_ = eigenvectors[:, idx][:, : self.n_components]
        self._fitted = True
        return self

    def transform(self, X, y=None):
        check_is_fitted(self)
        return X.dot(self.components_)

    def plot_in_2d(self, X, y, title=None):
        X_transformed = self.transform(X)
        plt.scatter(X_transformed[:, 0], X_transformed[:, 1], c=y)
        if title:
            plt.title(title)
        plt.show()
