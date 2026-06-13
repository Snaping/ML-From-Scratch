"""Shared, deterministically seeded fixtures for the test suite.

All datasets are generated with a fixed ``random_state`` so the behavioural
thresholds asserted in the tests are reproducible. Feature standardisation is
done with numpy (not sklearn) to keep the fixtures dependency-light; sklearn is
still used for the reference estimators inside the tests themselves.
"""
import numpy as np
import pytest
from sklearn.datasets import (
    make_blobs,
    make_classification,
    make_moons,
    make_regression,
)
from sklearn.model_selection import train_test_split


def _standardize(X):
    """Zero-mean, unit-variance per column (guards against zero variance).

    ``np.where`` is used for the zero-variance guard so the helper works for
    both 2-D feature matrices and 1-D targets (where ``std`` is a scalar and
    boolean index assignment would fail).
    """
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    return (X - mean) / std


@pytest.fixture
def regression_raw():
    """Raw regression problem for closed-form (least-squares) comparisons."""
    X, y = make_regression(n_samples=80, n_features=4, noise=8.0, random_state=0)
    return X, y


@pytest.fixture
def regression_scaled():
    """Standardised regression problem so summed-gradient GD converges."""
    X, y = make_regression(n_samples=80, n_features=4, noise=5.0, random_state=1)
    return _standardize(X), _standardize(y)


@pytest.fixture
def poly_data():
    """1-D smooth cubic target for polynomial-regression tests."""
    rng = np.random.RandomState(0)
    x = np.linspace(-1.0, 1.0, 80)
    y = 1.0 + 2.0 * x - 1.5 * x ** 2 + 0.8 * x ** 3 + rng.normal(0, 0.02, x.shape)
    return x.reshape(-1, 1), y


@pytest.fixture
def classification_split():
    """Standardised binary classification, split into train/test ({0,1})."""
    X, y = make_classification(
        n_samples=120,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_clusters_per_class=1,
        class_sep=1.5,
        random_state=0,
    )
    X = _standardize(X)
    return train_test_split(X, y, test_size=0.25, random_state=0)


@pytest.fixture
def classification_pm1():
    """Smaller standardised binary problem with labels in {-1, +1} for SVM."""
    X, y = make_classification(
        n_samples=70,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_clusters_per_class=1,
        class_sep=2.0,
        random_state=2,
    )
    X = _standardize(X)
    y = np.where(y == 0, -1, 1)
    return train_test_split(X, y, test_size=0.3, random_state=0)


@pytest.fixture
def blobs():
    """Three well-separated gaussian blobs for clustering."""
    return make_blobs(
        n_samples=150, centers=3, cluster_std=0.6, random_state=42
    )


@pytest.fixture
def moons():
    """Two interleaving half-moons for density-based clustering."""
    return make_moons(n_samples=150, noise=0.05, random_state=0)
