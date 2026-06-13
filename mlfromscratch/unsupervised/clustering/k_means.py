"""
mlfromscratch.unsupervised.clustering.k_means
==============================================

K-Means clustering algorithm.
"""

from __future__ import division, print_function

import numpy as np

from mlfromscratch.base.estimator import ClusterMixin
from mlfromscratch.utils.validation import check_is_fitted


class KMeans(ClusterMixin):
    """K-Means clustering.

    Forms *n_clusters* clusters by iteratively reassigning samples to the
    nearest centroid and then recomputing centroids as the mean of each
    cluster.  Converges when centroids no longer change or after
    *max_iterations* iterations.

    Parameters
    ----------
    n_clusters : int, default=2
        The number of clusters to form.
    max_iterations : int, default=500
        Maximum number of iterations.

    Attributes
    ----------
    centroids_ : np.ndarray of shape (n_clusters, n_features)
        Cluster centroids after fitting.
    clusters_ : list of list of int
        ``clusters_[i]`` contains the sample indices in cluster *i*.

    Examples
    --------
    >>> import numpy as np
    >>> from mlfromscratch.unsupervised.clustering import KMeans
    >>> np.random.seed(42)
    >>> X = np.vstack([np.random.randn(20, 2) + 3, np.random.randn(20, 2) - 3])
    >>> km = KMeans(n_clusters=2)
    >>> labels = km.fit_predict(X)
    >>> labels.shape
    (40,)
    """

    def __init__(self, n_clusters=2, max_iterations=500):
        self.n_clusters = n_clusters
        self.max_iterations = max_iterations

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _init_random_centroids(self, X):
        """Initialise centroids as *n_clusters* random samples from *X*.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Input data.

        Returns
        -------
        centroids : np.ndarray of shape (n_clusters, n_features)
        """
        n_samples = X.shape[0]
        indices = np.random.choice(n_samples, size=self.n_clusters, replace=False)
        return X[indices].copy()

    def _create_clusters(self, centroids, X):
        """Assign each sample to the nearest centroid.

        Parameters
        ----------
        centroids : np.ndarray of shape (n_clusters, n_features)
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        clusters : list of list of int
        """
        n_samples = X.shape[0]
        clusters = [[] for _ in range(self.n_clusters)]
        for sample_i, sample in enumerate(X):
            centroid_i = self.closest_point(sample, centroids)
            clusters[centroid_i].append(sample_i)
        return clusters

    def _calculate_centroids(self, clusters, X):
        """Recompute centroids as cluster means.

        Parameters
        ----------
        clusters : list of list of int
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        centroids : np.ndarray of shape (n_clusters, n_features)
        """
        n_features = X.shape[1]
        centroids = np.zeros((self.n_clusters, n_features))
        for i, cluster in enumerate(clusters):
            if cluster:
                centroids[i] = np.mean(X[cluster], axis=0)
            else:
                # Re-initialise empty cluster to a random sample
                centroids[i] = X[np.random.choice(X.shape[0])]
        return centroids

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, X, y=None):
        """Fit the K-Means model.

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
        centroids = self._init_random_centroids(X)

        for _ in range(self.max_iterations):
            clusters = self._create_clusters(centroids, X)
            prev_centroids = centroids.copy()
            centroids = self._calculate_centroids(clusters, X)
            if np.array_equal(centroids, prev_centroids):
                break

        self.centroids_ = centroids
        self.clusters_ = clusters
        self._fitted = True
        return self

    def predict(self, X):
        """Return cluster labels for each sample.

        If the model has not been fitted, calls :meth:`fit` first via
        :meth:`fit_predict`.  For already-fitted models, assigns each
        sample to the nearest centroid.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Input samples.

        Returns
        -------
        labels : np.ndarray of shape (n_samples,)
            Index of the closest cluster for each sample.
        """
        if not getattr(self, "_fitted", False):
            return self.fit_predict(X)

        check_is_fitted(self)
        X = np.asarray(X, dtype=np.float64)
        n_samples = X.shape[0]
        clusters = [[] for _ in range(self.n_clusters)]
        for sample_i, sample in enumerate(X):
            centroid_i = self.closest_point(sample, self.centroids_)
            clusters[centroid_i].append(sample_i)
        return self._get_cluster_labels(clusters, n_samples)
