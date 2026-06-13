"""Tests for the clustering estimators (KMeans, DBSCAN)."""
import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from mlfromscratch.unsupervised.clustering import DBSCAN, KMeans


def test_kmeans_recovers_blobs(blobs):
    X, y = blobs
    np.random.seed(0)
    model = KMeans(n_clusters=3, max_iter=300).fit(X)
    assert adjusted_rand_score(y, model.labels_) > 0.95
    assert model.cluster_centers_.shape == (3, X.shape[1])


def test_kmeans_predict_matches_labels(blobs):
    X, _ = blobs
    np.random.seed(0)
    model = KMeans(n_clusters=3, max_iter=300).fit(X)
    assert np.array_equal(model.predict(X), model.labels_)
    assert model.predict(X[:5]).shape == (5,)


def test_dbscan_separates_moons(moons):
    X, y = moons
    model = DBSCAN(eps=0.2, min_samples=5).fit(X)
    # The two moons should be recovered as two dense clusters.
    assert len(set(model.labels_.tolist())) >= 2
    assert adjusted_rand_score(y, model.labels_) > 0.9
    assert np.array_equal(
        DBSCAN(eps=0.2, min_samples=5).fit_predict(X), model.labels_
    )


def test_dbscan_labels_outliers_with_cluster_count():
    rng = np.random.RandomState(0)
    cluster_a = rng.randn(10, 2) * 0.1 + np.array([0.0, 0.0])
    cluster_b = rng.randn(10, 2) * 0.1 + np.array([5.0, 0.0])
    outlier = np.array([[50.0, 50.0]])
    X = np.vstack([cluster_a, cluster_b, outlier])

    model = DBSCAN(eps=0.5, min_samples=3).fit(X)
    # Two dense clusters form (labels {0, 1}); the lone point is an outlier,
    # labelled len(clusters) == 2 (the documented non-sklearn convention).
    cluster_labels = set(model.labels_[:-1].tolist())
    assert cluster_labels == {0, 1}
    assert model.labels_[-1] == 2
