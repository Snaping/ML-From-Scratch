"""
mlfromscratch.unsupervised.clustering.partitioning_around_medoids
=================================================================

Partitioning Around Medoids (PAM) clustering algorithm.
"""

from __future__ import division, print_function

import numpy as np

from mlfromscratch.base.estimator import ClusterMixin
from mlfromscratch.utils.validation import check_is_fitted


class PAM(ClusterMixin):
    """Partitioning Around Medoids (PAM / K-Medoids).

    Forms *n_clusters* clusters by first assigning samples to the closest
    medoid, then iteratively swapping medoids with non-medoid samples
    whenever the total cost (sum of distances from samples to their
    medoid) decreases.

    Parameters
    ----------
    n_clusters : int, default=2
        The number of clusters to form.

    Attributes
    ----------
    medoids_ : np.ndarray of shape (n_clusters, n_features)
        The medoid samples after fitting.
    clusters_ : list of list of int
        ``clusters_[i]`` contains sample indices belonging to cluster *i*.

    Examples
    --------
    >>> import numpy as np
    >>> from mlfromscratch.unsupervised.clustering import PAM
    >>> np.random.seed(42)
    >>> X = np.vstack([np.random.randn(15, 2) + 3, np.random.randn(15, 2) - 3])
    >>> pam = PAM(n_clusters=2)
    >>> labels = pam.fit_predict(X)
    >>> labels.shape
    (30,)
    """

    def __init__(self, n_clusters=2):
        self.n_clusters = n_clusters

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _init_random_medoids(self, X):
        """Pick *n_clusters* random samples as initial medoids.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        medoids : np.ndarray of shape (n_clusters, n_features)
        """
        n_samples = X.shape[0]
        indices = np.random.choice(n_samples, size=self.n_clusters, replace=False)
        return X[indices].copy()

    def _create_clusters(self, X, medoids):
        """Assign each sample to the nearest medoid.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        medoids : np.ndarray of shape (n_clusters, n_features)

        Returns
        -------
        clusters : list of list of int
        """
        clusters = [[] for _ in range(self.n_clusters)]
        for sample_i, sample in enumerate(X):
            medoid_i = self.closest_point(sample, medoids)
            clusters[medoid_i].append(sample_i)
        return clusters

    def _calculate_cost(self, X, clusters, medoids):
        """Compute total distance from samples to their medoid.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        clusters : list of list of int
        medoids : np.ndarray of shape (n_clusters, n_features)

        Returns
        -------
        cost : float
        """
        cost = 0.0
        for i, cluster in enumerate(clusters):
            medoid = medoids[i]
            for sample_i in cluster:
                cost += np.sqrt(np.sum((X[sample_i] - medoid) ** 2))
        return cost

    def _get_non_medoids(self, X, medoids):
        """Return samples that are not currently medoids.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        medoids : np.ndarray of shape (n_clusters, n_features)

        Returns
        -------
        non_medoids : list of np.ndarray
        """
        medoid_set = {tuple(m) for m in medoids}
        return [sample for sample in X if tuple(sample) not in medoid_set]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, X, y=None):
        """Fit the PAM model.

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
        medoids = self._init_random_medoids(X)
        clusters = self._create_clusters(X, medoids)
        cost = self._calculate_cost(X, clusters, medoids)

        while True:
            best_medoids = medoids
            lowest_cost = cost
            non_medoids = self._get_non_medoids(X, medoids)

            for medoid in medoids:
                for sample in non_medoids:
                    new_medoids = medoids.copy()
                    # Replace the current medoid with the candidate
                    mask = np.all(new_medoids == medoid, axis=1)
                    new_medoids[mask] = sample
                    new_clusters = self._create_clusters(X, new_medoids)
                    new_cost = self._calculate_cost(X, new_clusters, new_medoids)
                    if new_cost < lowest_cost:
                        lowest_cost = new_cost
                        best_medoids = new_medoids

            if lowest_cost < cost:
                cost = lowest_cost
                medoids = best_medoids
            else:
                break

        final_clusters = self._create_clusters(X, medoids)
        self.medoids_ = medoids
        self.clusters_ = final_clusters
        self._fitted = True
        return self

    def predict(self, X):
        """Return cluster labels for each sample.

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
        n_samples = X.shape[0]
        clusters = [[] for _ in range(self.n_clusters)]
        for sample_i, sample in enumerate(X):
            medoid_i = self.closest_point(sample, self.medoids_)
            clusters[medoid_i].append(sample_i)
        return self._get_cluster_labels(clusters, n_samples)
