"""DBSCAN density-based clustering.

Ported from the original ``mlfromscratch.unsupervised_learning.dbscan`` with
two changes:

* a scikit-learn-style ``fit`` / ``fit_predict`` API (the original only had
  ``predict``);
* a corrected ``_get_neighbors``: the original enumerated a *filtered* view of
  the data, so the returned neighbour indices were offset and did not refer to
  the right samples. Here neighbour indices refer to the original rows.

Note: outliers are labelled ``len(clusters)`` (the original convention), which
differs from scikit-learn's ``-1``.
"""
from __future__ import division

import numpy as np

from mlfromscratch.base import BaseEstimator, ClusterMixin, check_is_fitted
from mlfromscratch.utils import euclidean_distance


class DBSCAN(BaseEstimator, ClusterMixin):
    """Density-Based Spatial Clustering of Applications with Noise.

    Parameters
    ----------
    eps : float, default=0.5
        Maximum distance for two samples to be considered neighbours.
    min_samples : int, default=5
        Number of neighbours required for a sample to be a core point.

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
        Cluster index for each sample; outliers are labelled ``len(clusters)``.
    """

    def __init__(self, eps=0.5, min_samples=5):
        self.eps = eps
        self.min_samples = min_samples

    def _get_neighbors(self, sample_i):
        """Indices of samples within ``eps`` of ``sample_i`` (excluding itself)."""
        neighbors = []
        for i in range(len(self.X)):
            if i == sample_i:
                continue
            if euclidean_distance(self.X[sample_i], self.X[i]) < self.eps:
                neighbors.append(i)
        return np.array(neighbors)

    def _expand_cluster(self, sample_i, neighbors):
        cluster = [sample_i]
        for neighbor_i in neighbors:
            if neighbor_i not in self.visited_samples:
                self.visited_samples.append(neighbor_i)
                self.neighbors[neighbor_i] = self._get_neighbors(neighbor_i)
                if len(self.neighbors[neighbor_i]) >= self.min_samples:
                    expanded_cluster = self._expand_cluster(
                        neighbor_i, self.neighbors[neighbor_i]
                    )
                    cluster = cluster + expanded_cluster
                else:
                    cluster.append(neighbor_i)
        return cluster

    def _get_cluster_labels(self):
        labels = np.full(shape=self.X.shape[0], fill_value=len(self.clusters))
        for cluster_i, cluster in enumerate(self.clusters):
            for sample_i in cluster:
                labels[sample_i] = cluster_i
        return labels

    def fit(self, X):
        self.X = np.asarray(X, dtype=float)
        self.clusters = []
        self.visited_samples = []
        self.neighbors = {}
        n_samples = np.shape(self.X)[0]
        for sample_i in range(n_samples):
            if sample_i in self.visited_samples:
                continue
            self.neighbors[sample_i] = self._get_neighbors(sample_i)
            if len(self.neighbors[sample_i]) >= self.min_samples:
                self.visited_samples.append(sample_i)
                new_cluster = self._expand_cluster(
                    sample_i, self.neighbors[sample_i]
                )
                self.clusters.append(new_cluster)
        self.labels_ = self._get_cluster_labels()
        return self
