"""
Tests for clustering models -- KMeans and DBSCAN compared with sklearn.
"""

import numpy as np
import pytest

from mlfromscratch.base import NotFittedError
from mlfromscratch.unsupervised.clustering import DBSCAN, KMeans


# ---------------------------------------------------------------------------
# KMeans
# ---------------------------------------------------------------------------

class TestKMeans:
    def test_fit_returns_self(self, cluster_data):
        model = KMeans(n_clusters=2)
        result = model.fit(cluster_data)
        assert result is model

    def test_predict_shape(self, cluster_data):
        model = KMeans(n_clusters=2)
        model.fit(cluster_data)
        labels = model.predict(cluster_data)
        assert labels.shape == (cluster_data.shape[0],)

    def test_fit_predict(self, cluster_data):
        model = KMeans(n_clusters=2)
        labels = model.fit_predict(cluster_data)
        assert labels.shape == (cluster_data.shape[0],)

    def test_n_clusters(self, cluster_data):
        model = KMeans(n_clusters=2)
        model.fit(cluster_data)
        labels = model.predict(cluster_data)
        assert len(np.unique(labels)) == 2

    def test_get_params(self):
        model = KMeans(n_clusters=3, max_iterations=100)
        params = model.get_params()
        assert params["n_clusters"] == 3
        assert params["max_iterations"] == 100

    def test_set_params(self):
        model = KMeans()
        model.set_params(n_clusters=5)
        assert model.n_clusters == 5

    def test_vs_sklearn(self, cluster_data):
        """Both should find 2 clusters with similar grouping."""
        from sklearn.cluster import KMeans as SklearnKMeans

        np.random.seed(42)
        model = KMeans(n_clusters=2, max_iterations=100)
        model.fit(cluster_data)
        labels_ours = model.predict(cluster_data)

        sk_model = SklearnKMeans(n_clusters=2, n_init=1, random_state=42)
        sk_model.fit(cluster_data)
        labels_sk = sk_model.predict(cluster_data)

        # Cluster labels may be permuted, so compare using adjusted Rand-like
        # logic: check that samples in the same cluster in ours are also
        # in the same cluster in sklearn.
        from sklearn.metrics import adjusted_rand_score

        ari = adjusted_rand_score(labels_ours, labels_sk)
        # Well-separated clusters should give high ARI
        assert ari > 0.5

    def test_centroids_exist(self, cluster_data):
        model = KMeans(n_clusters=2)
        model.fit(cluster_data)
        assert hasattr(model, "centroids_")
        assert model.centroids_.shape == (2, 2)


# ---------------------------------------------------------------------------
# DBSCAN
# ---------------------------------------------------------------------------

class TestDBSCAN:
    def test_fit_returns_self(self, cluster_data):
        model = DBSCAN(eps=2.0, min_samples=3)
        result = model.fit(cluster_data)
        assert result is model

    def test_predict_shape(self, cluster_data):
        model = DBSCAN(eps=2.0, min_samples=3)
        model.fit(cluster_data)
        labels = model.predict(cluster_data)
        assert labels.shape == (cluster_data.shape[0],)

    def test_fit_predict(self, cluster_data):
        model = DBSCAN(eps=2.0, min_samples=3)
        labels = model.fit_predict(cluster_data)
        assert labels.shape == (cluster_data.shape[0],)

    def test_finds_clusters(self, cluster_data):
        model = DBSCAN(eps=2.0, min_samples=3)
        model.fit(cluster_data)
        # Well-separated clusters should find at least 2 clusters
        assert model.n_clusters_ >= 2

    def test_get_params(self):
        model = DBSCAN(eps=1.5, min_samples=4)
        params = model.get_params()
        assert params["eps"] == 1.5
        assert params["min_samples"] == 4

    def test_set_params(self):
        model = DBSCAN()
        model.set_params(eps=2.5)
        assert model.eps == 2.5

    def test_vs_sklearn(self, cluster_data):
        from sklearn.cluster import DBSCAN as SklearnDBSCAN
        from sklearn.metrics import adjusted_rand_score

        model = DBSCAN(eps=2.0, min_samples=3)
        model.fit(cluster_data)
        labels_ours = model.labels_

        sk_model = SklearnDBSCAN(eps=2.0, min_samples=3)
        labels_sk = sk_model.fit_predict(cluster_data)

        ari = adjusted_rand_score(labels_ours, labels_sk)
        assert ari > 0.5

    def test_labels_attribute(self, cluster_data):
        model = DBSCAN(eps=2.0, min_samples=3)
        model.fit(cluster_data)
        assert hasattr(model, "labels_")
        assert hasattr(model, "n_clusters_")
