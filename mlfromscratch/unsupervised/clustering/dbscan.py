"""
mlfromscratch.unsupervised.clustering.dbscan
=============================================

Density-Based Spatial Clustering of Applications with Noise (DBSCAN).
"""

from __future__ import division, print_function

import numpy as np

from mlfromscratch.base.estimator import ClusterMixin
from mlfromscratch.utils.validation import check_is_fitted


class DBSCAN(ClusterMixin):
    """Density-based clustering (DBSCAN).

    Expands clusters from core samples that have more than *min_samples*
    neighbours within a radius *eps*.  Samples that are reachable from a
    core sample but are not themselves core samples are border points;
    samples that are not reachable from any core sample are labelled as
    noise (cluster index ``-1``).

    Parameters
    ----------
    eps : float, default=1.0
        The maximum distance between two samples for them to be
        considered neighbours.
    min_samples : int, default=5
        The number of neighbours required for a sample to be
        considered a core point.

    Attributes
    ----------
    labels_ : np.ndarray of shape (n_samples,)
        Cluster labels for each sample.  ``-1`` indicates noise.
    n_clusters_ : int
        Number of clusters found (excluding noise).

    Examples
    --------
    >>> import numpy as np
    >>> from mlfromscratch.unsupervised.clustering import DBSCAN
    >>> np.random.seed(0)
    >>> X = np.vstack([np.random.randn(20, 2), np.random.randn(20, 2) + 5])
    >>> db = DBSCAN(eps=1.5, min_samples=3)
    >>> labels = db.fit_predict(X)
    """

    def __init__(self, eps=1.0, min_samples=5):
        self.eps = eps
        self.min_samples = min_samples

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_neighbors(self, sample_i):
        """Return indices of samples within *eps* of sample *sample_i*.

        Parameters
        ----------
        sample_i : int
            Index of the query sample.

        Returns
        -------
        neighbors : np.ndarray of int
        """
        diffs = self._X - self._X[sample_i]
        dists = np.sqrt(np.sum(diffs ** 2, axis=1))
        return np.where(dists < self.eps)[0]

    def _expand_cluster(self, sample_i, neighbors):
        """Recursively expand a cluster from a core sample.

        Parameters
        ----------
        sample_i : int
            Index of the core sample.
        neighbors : np.ndarray of int
            Neighbours of *sample_i*.

        Returns
        -------
        cluster : list of int
            Sample indices belonging to the expanded cluster.
        """
        cluster = [sample_i]
        for neighbor_i in neighbors:
            if neighbor_i in self._visited:
                continue
            self._visited.add(neighbor_i)
            nn = self._get_neighbors(neighbor_i)
            if len(nn) >= self.min_samples:
                expanded = self._expand_cluster(neighbor_i, nn)
                cluster.extend(expanded)
            else:
                cluster.append(neighbor_i)
        return cluster

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, X, y=None):
        """Run DBSCAN clustering.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Input data.
        y : ignored

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=np.float64)
        self._X = X
        n_samples = X.shape[0]

        self._visited = set()
        clusters = []

        for sample_i in range(n_samples):
            if sample_i in self._visited:
                continue
            neighbors = self._get_neighbors(sample_i)
            if len(neighbors) >= self.min_samples:
                self._visited.add(sample_i)
                new_cluster = self._expand_cluster(sample_i, neighbors)
                clusters.append(new_cluster)

        # Build label array; noise gets label -1
        labels = np.full(n_samples, fill_value=-1, dtype=np.int64)
        for cluster_idx, member_indices in enumerate(clusters):
            for sample_idx in member_indices:
                labels[sample_idx] = cluster_idx

        self.labels_ = labels
        self.n_clusters_ = len(clusters)
        self._fitted = True

        # Clean up temporary state
        del self._X
        del self._visited
        return self

    def predict(self, X):
        """Return cluster labels.

        If the model has not been fitted yet, calls :meth:`fit` first
        via :meth:`fit_predict`.  For already-fitted models the stored
        labels are returned (DBSCAN is a transductive algorithm and
        does not natively support out-of-sample prediction).

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Input samples.

        Returns
        -------
        labels : np.ndarray of shape (n_samples,)
            Cluster label for each sample.  ``-1`` indicates noise.
        """
        if not getattr(self, "_fitted", False):
            return self.fit_predict(X)

        check_is_fitted(self)
        return self.labels_.copy()
