"""Tests for PCA dimensionality reduction (cross-checked against sklearn)."""
import numpy as np
import pytest
from sklearn.decomposition import PCA as SKPCA

from mlfromscratch.base import NotFittedError
from mlfromscratch.unsupervised.dimensionality import PCA


@pytest.fixture
def correlated_data():
    rng = np.random.RandomState(0)
    return rng.randn(200, 5) @ rng.randn(5, 5)


def test_pca_components_match_sklearn(correlated_data):
    X = correlated_data
    ours = PCA(n_components=3).fit(X)
    sk = SKPCA(n_components=3).fit(X)
    # Eigenvectors are only defined up to sign -> compare absolute values.
    assert np.allclose(np.abs(ours.components_), np.abs(sk.components_), atol=1e-6)


def test_pca_explained_variance_matches_sklearn(correlated_data):
    X = correlated_data
    ours = PCA(n_components=3).fit(X)
    sk = SKPCA(n_components=3).fit(X)
    assert np.allclose(ours.explained_variance_, sk.explained_variance_, rtol=1e-3)


def test_pca_explained_variance_is_descending(correlated_data):
    ev = PCA(n_components=4).fit(correlated_data).explained_variance_
    assert np.all(np.diff(ev) <= 0)


def test_pca_transform_shape(correlated_data):
    Xt = PCA(n_components=2).fit_transform(correlated_data)
    assert Xt.shape == (correlated_data.shape[0], 2)


def test_pca_transform_before_fit_raises(correlated_data):
    with pytest.raises(NotFittedError):
        PCA(n_components=2).transform(correlated_data)
