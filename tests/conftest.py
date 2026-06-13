"""
Shared pytest fixtures for all tests.
"""

import numpy as np
import pytest
from sklearn.datasets import make_regression, make_classification


@pytest.fixture
def regression_data():
    """Small regression dataset for fast tests."""
    np.random.seed(42)
    X, y = make_regression(
        n_samples=100, n_features=5, noise=0.1, random_state=42
    )
    return X, y


@pytest.fixture
def regression_data_small():
    """Very small regression dataset for quick smoke tests."""
    np.random.seed(42)
    X, y = make_regression(
        n_samples=50, n_features=3, noise=0.5, random_state=42
    )
    return X, y


@pytest.fixture
def classification_data():
    """Small binary classification dataset."""
    np.random.seed(42)
    X, y = make_classification(
        n_samples=100,
        n_features=5,
        n_informative=4,
        n_redundant=0,
        n_classes=2,
        random_state=42,
    )
    return X, y


@pytest.fixture
def classification_data_small():
    """Very small classification dataset for quick smoke tests."""
    np.random.seed(42)
    X, y = make_classification(
        n_samples=50,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_classes=2,
        random_state=42,
    )
    return X, y


@pytest.fixture
def cluster_data():
    """Small clustering dataset with well-separated clusters."""
    np.random.seed(42)
    # Two well-separated clusters
    c1 = np.random.randn(30, 2) + np.array([5, 5])
    c2 = np.random.randn(30, 2) + np.array([-5, -5])
    X = np.vstack([c1, c2])
    return X
