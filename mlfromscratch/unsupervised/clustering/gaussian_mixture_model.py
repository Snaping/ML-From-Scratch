"""
mlfromscratch.unsupervised.clustering.gaussian_mixture_model
=============================================================

Gaussian Mixture Model (GMM) clustering using the EM algorithm.
"""

from __future__ import division, print_function

import math

import numpy as np

from mlfromscratch.base.estimator import ClusterMixin
from mlfromscratch.utils.validation import check_is_fitted


class GaussianMixtureModel(ClusterMixin):
    """Gaussian Mixture Model clustering via Expectation-Maximisation.

    Models the data as a mixture of *n_clusters* multivariate Gaussian
    distributions and uses the EM algorithm to find the parameters
    (means, covariances, mixing weights) that maximise the data
    likelihood.

    Parameters
    ----------
    n_clusters : int, default=2
        The number of Gaussian components (clusters).
    max_iterations : int, default=2000
        Maximum number of EM iterations.
    tolerance : float, default=1e-8
        Convergence threshold on the change in responsibilities.

    Attributes
    ----------
    means_ : np.ndarray of shape (n_clusters, n_features)
        Mean of each Gaussian component.
    covariances_ : list of np.ndarray
        Covariance matrix of each component.
    weights_ : np.ndarray of shape (n_clusters,)
        Mixing weights (prior probabilities).

    Examples
    --------
    >>> import numpy as np
    >>> from mlfromscratch.unsupervised.clustering import GaussianMixtureModel
    >>> np.random.seed(42)
    >>> X = np.vstack([np.random.randn(30, 2) + 3, np.random.randn(30, 2) - 3])
    >>> gmm = GaussianMixtureModel(n_clusters=2)
    >>> labels = gmm.fit_predict(X)
    >>> labels.shape
    (60,)
    """

    def __init__(self, n_clusters=2, max_iterations=2000, tolerance=1e-8):
        self.n_clusters = n_clusters
        self.max_iterations = max_iterations
        self.tolerance = tolerance

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _init_random_gaussians(self, X):
        """Initialise Gaussian parameters randomly from data samples.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        """
        from mlfromscratch.utils.data_operation import calculate_covariance_matrix

        n_samples = X.shape[0]
        self.weights_ = (1.0 / self.n_clusters) * np.ones(self.n_clusters)
        self.means_ = np.zeros((self.n_clusters, X.shape[1]))
        self.covariances_ = []
        for i in range(self.n_clusters):
            self.means_[i] = X[np.random.choice(n_samples)]
            self.covariances_.append(calculate_covariance_matrix(X))

    def _multivariate_gaussian(self, X, mean, cov):
        """Evaluate the multivariate Gaussian PDF for each sample.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        mean : np.ndarray of shape (n_features,)
        cov : np.ndarray of shape (n_features, n_features)

        Returns
        -------
        likelihoods : np.ndarray of shape (n_samples,)
        """
        n_features = X.shape[1]
        determinant = np.linalg.det(cov)
        likelihoods = np.zeros(X.shape[0])
        for i, sample in enumerate(X):
            coeff = 1.0 / (
                math.pow(2.0 * math.pi, n_features / 2) * math.sqrt(determinant)
            )
            diff = sample - mean
            exponent = math.exp(
                -0.5 * diff.T.dot(np.linalg.pinv(cov)).dot(diff)
            )
            likelihoods[i] = coeff * exponent
        return likelihoods

    def _get_likelihoods(self, X):
        """Compute likelihoods under each component.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        likelihoods : np.ndarray of shape (n_samples, n_clusters)
        """
        n_samples = X.shape[0]
        likelihoods = np.zeros((n_samples, self.n_clusters))
        for i in range(self.n_clusters):
            likelihoods[:, i] = self._multivariate_gaussian(
                X, self.means_[i], self.covariances_[i]
            )
        return likelihoods

    def _expectation(self, X):
        """E-step: compute responsibilities.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        max_resp : np.ndarray of shape (n_samples,)
            Maximum responsibility per sample (for convergence check).
        """
        weighted = self._get_likelihoods(X) * self.weights_
        total = np.sum(weighted, axis=1, keepdims=True)
        self.responsibility_ = weighted / total
        self.sample_assignments_ = self.responsibility_.argmax(axis=1)
        return np.max(self.responsibility_, axis=1)

    def _maximization(self, X):
        """M-step: update parameters.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        """
        n_samples = X.shape[0]
        for i in range(self.n_clusters):
            resp = self.responsibility_[:, i:i + 1]
            resp_sum = resp.sum()
            mean = (resp * X).sum(axis=0) / resp_sum
            covariance = (X - mean).T.dot((X - mean) * resp) / resp_sum
            self.means_[i] = mean
            self.covariances_[i] = covariance
        self.weights_ = self.responsibility_.sum(axis=0) / n_samples

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, X, y=None):
        """Fit the GMM using EM.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Training data.
        y : ignored

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=np.float64)
        self._init_random_gaussians(X)

        prev_max_resp = None
        for _ in range(self.max_iterations):
            max_resp = self._expectation(X)
            self._maximization(X)

            if prev_max_resp is not None:
                diff = np.linalg.norm(max_resp - prev_max_resp)
                if diff <= self.tolerance:
                    break
            prev_max_resp = max_resp

        # Final E-step to set assignments
        self._expectation(X)
        self._fitted = True
        return self

    def predict(self, X):
        """Return cluster labels (hard assignments).

        If the model has not been fitted, calls :meth:`fit` first via
        :meth:`fit_predict`.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Input samples.

        Returns
        -------
        labels : np.ndarray of shape (n_samples,)
            Cluster label for each sample.
        """
        if not getattr(self, "_fitted", False):
            return self.fit_predict(X)

        check_is_fitted(self)
        X = np.asarray(X, dtype=np.float64)
        self._expectation(X)
        return self.sample_assignments_.copy()
