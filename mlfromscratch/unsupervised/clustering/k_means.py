"""K-Means clustering."""
from __future__ import division

import numpy as np

from mlfromscratch.base import BaseEstimator, ClusterMixin, check_is_fitted
from mlfromscratch.utils import euclidean_distance


class KMeans(BaseEstimator, ClusterMixin):
    """K-Means clustering.

    Forms ``n_clusters`` clusters by iteratively assigning samples to the
    nearest centroid and recomputing centroids as cluster means, until the
    centroids stop moving or ``max_iter`` is reached.

    Parameters
    ----------
    n_clusters : int, default=2
        Number of clusters to form.
    max_iter : int, default=500
        Maximum number of iterations.

    Attributes
    ----------
    cluster_centers_ : ndarray of shape (n_clusters, n_features)
        Coordinates of the cluster centroids.
    labels_ : ndarray of shape (n_samples,)
        Cluster index for each training sample.
    """

    def __init__(self, n_clusters=2, max_iter=500):
        self.n_clusters = n_clusters
        self.max_iter = max_iter

    def _init_random_centroids(self, X):
        n_samples, n_features = np.shape(X)
        centroids = np.zeros((self.n_clusters, n_features))
        for i in range(self.n_clusters):
            centroids[i] = X[np.random.choice(range(n_samples))]
        return centroids

    def _closest_centroid(self, sample, centroids):
        closest_i = 0
        closest_dist = float("inf")
        for i, centroid in enumerate(centroids):
            distance = euclidean_distance(sample, centroid)
            if distance < closest_dist:
                closest_i = i
                closest_dist = distance
        return closest_i

    def _create_clusters(self, centroids, X):
        clusters = [[] for _ in range(self.n_clusters)]
        for sample_i, sample in enumerate(X):
            clusters[self._closest_centroid(sample, centroids)].append(sample_i)
        return clusters

    def _calculate_centroids(self, clusters, X):
        n_features = np.shape(X)[1]
        centroids = np.zeros((self.n_clusters, n_features))
        for i, cluster in enumerate(clusters):
            if cluster:
                centroids[i] = np.mean(X[cluster], axis=0)
        return centroids

    def _get_cluster_labels(self, clusters, X):
        labels = np.zeros(np.shape(X)[0])
        for cluster_i, cluster in enumerate(clusters):
            for sample_i in cluster:
                labels[sample_i] = cluster_i
        return labels

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        centroids = self._init_random_centroids(X)
        clusters = self._create_clusters(centroids, X)
        for _ in range(self.max_iter):
            clusters = self._create_clusters(centroids, X)
            prev_centroids = centroids
            centroids = self._calculate_centroids(clusters, X)
            if not (centroids - prev_centroids).any():
                break
        self.cluster_centers_ = centroids
        self.labels_ = self._get_cluster_labels(clusters, X).astype(int)
        return self

    def predict(self, X):
        """Assign each sample in ``X`` to the nearest fitted centroid."""
        check_is_fitted(self, "cluster_centers_")
        X = np.asarray(X, dtype=float)
        return np.array(
            [self._closest_centroid(sample, self.cluster_centers_) for sample in X]
        )
