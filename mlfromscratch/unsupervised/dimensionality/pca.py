"""Principal Component Analysis."""
from __future__ import division

import numpy as np

from mlfromscratch.base import BaseEstimator, TransformerMixin, check_is_fitted
from mlfromscratch.utils import calculate_covariance_matrix


class PCA(BaseEstimator, TransformerMixin):
    """Principal Component Analysis (PCA).

    Linear dimensionality reduction by projecting the (mean-centred) data onto
    the directions of greatest variance, found as the leading eigenvectors of
    the covariance matrix.

    Parameters
    ----------
    n_components : int
        Number of principal components to keep.

    Attributes
    ----------
    components_ : ndarray of shape (n_components, n_features)
        Principal axes (rows), ordered by decreasing explained variance.
    explained_variance_ : ndarray of shape (n_components,)
        Variance explained by each selected component.
    mean_ : ndarray of shape (n_features,)
        Per-feature mean estimated from the training data.
    """

    def __init__(self, n_components):
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        covariance_matrix = calculate_covariance_matrix(X)
        # Covariance is symmetric -> use eigh for real, ordered eigenpairs.
        eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        self.components_ = eigenvectors[:, : self.n_components].T
        self.explained_variance_ = eigenvalues[: self.n_components]
        return self

    def transform(self, X):
        """Project ``X`` onto the fitted principal components."""
        check_is_fitted(self, "components_")
        X = np.asarray(X, dtype=float)
        return (X - self.mean_).dot(self.components_.T)
