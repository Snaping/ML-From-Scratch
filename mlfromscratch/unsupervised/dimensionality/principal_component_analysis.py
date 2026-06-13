"""
mlfromscratch.unsupervised.dimensionality.principal_component_analysis
======================================================================

Principal Component Analysis (PCA).
"""

from __future__ import division, print_function

import numpy as np

from mlfromscratch.base.estimator import TransformerMixin
from mlfromscratch.utils.validation import check_is_fitted


class PCA(TransformerMixin):
    """Principal Component Analysis.

    Linear dimensionality reduction by projecting the data onto the
    directions of maximum variance (the principal components).  The
    eigendecomposition of the covariance matrix is used to find the
    principal axes.

    Parameters
    ----------
    n_components : int
        Number of components to keep.  Must be ``>= 1`` and ``<=`` the
        number of features in the training data.

    Attributes
    ----------
    components_ : np.ndarray of shape (n_components, n_features)
        The principal axes (eigenvectors), sorted by decreasing
        eigenvalue.
    explained_variance_ : np.ndarray of shape (n_components,)
        The eigenvalue (variance) explained by each component.

    Examples
    --------
    >>> import numpy as np
    >>> from mlfromscratch.unsupervised.dimensionality import PCA
    >>> np.random.seed(0)
    >>> X = np.random.randn(50, 5)
    >>> pca = PCA(n_components=2)
    >>> X_reduced = pca.fit_transform(X)
    >>> X_reduced.shape
    (50, 2)
    """

    def __init__(self, n_components=2):
        self.n_components = n_components

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, X, y=None):
        """Compute the principal components.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Training data.
        y : ignored

        Returns
        -------
        self
        """
        from mlfromscratch.utils.data_operation import calculate_covariance_matrix

        X = np.asarray(X, dtype=np.float64)
        covariance_matrix = calculate_covariance_matrix(X)

        eigenvalues, eigenvectors = np.linalg.eig(covariance_matrix)

        # Sort by decreasing eigenvalue
        idx = eigenvalues.argsort()[::-1]
        eigenvalues = eigenvalues[idx][: self.n_components]
        eigenvectors = np.atleast_1d(eigenvectors[:, idx])[:, : self.n_components]

        self.components_ = eigenvectors
        self.explained_variance_ = eigenvalues.real
        self._fitted = True
        return self

    def transform(self, X):
        """Project data onto the principal components.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Data to transform.

        Returns
        -------
        X_transformed : np.ndarray of shape (n_samples, n_components)
            Data projected onto the principal axes.
        """
        check_is_fitted(self)
        X = np.asarray(X, dtype=np.float64)
        return X.dot(self.components_)
