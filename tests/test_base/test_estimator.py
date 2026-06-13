"""
Tests for BaseEstimator and all mixins.
"""

import numpy as np
import pytest

from mlfromscratch.base import (
    BaseEstimator,
    ClassifierMixin,
    ClusterMixin,
    NotFittedError,
    RegressorMixin,
    TransformerMixin,
)


# ---------------------------------------------------------------------------
# Concrete test doubles (BaseEstimator is abstract)
# ---------------------------------------------------------------------------

class DummyRegressor(RegressorMixin):
    """Minimal regressor for testing."""

    def __init__(self, alpha=1.0, n_iterations=10):
        self.alpha = alpha
        self.n_iterations = n_iterations

    def fit(self, X, y=None):
        self._fitted = True
        return self

    def predict(self, X):
        return np.zeros(X.shape[0])


class DummyClassifier(ClassifierMixin):
    """Minimal classifier for testing."""

    def __init__(self, lr=0.01):
        self.lr = lr

    def fit(self, X, y=None):
        self._fitted = True
        return self

    def predict(self, X):
        return np.zeros(X.shape[0], dtype=int)


class DummyClusterer(ClusterMixin):
    """Minimal clusterer for testing."""

    def __init__(self, n_clusters=3):
        self.n_clusters = n_clusters

    def fit(self, X, y=None):
        self._fitted = True
        return self

    def predict(self, X):
        return np.zeros(X.shape[0], dtype=int)


class DummyTransformer(TransformerMixin):
    """Minimal transformer for testing."""

    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X, y=None):
        self._fitted = True
        return self

    def transform(self, X):
        return X[:, : self.n_components]


# ---------------------------------------------------------------------------
# Tests: get_params / set_params / repr
# ---------------------------------------------------------------------------

class TestBaseEstimator:
    def test_get_params(self):
        m = DummyRegressor(alpha=0.5, n_iterations=20)
        params = m.get_params()
        assert params == {"alpha": 0.5, "n_iterations": 20}

    def test_get_params_default(self):
        m = DummyRegressor()
        params = m.get_params()
        assert params == {"alpha": 1.0, "n_iterations": 10}

    def test_set_params(self):
        m = DummyRegressor()
        result = m.set_params(alpha=99)
        assert result is m
        assert m.alpha == 99

    def test_set_params_invalid(self):
        m = DummyRegressor()
        with pytest.raises(ValueError, match="Invalid parameter"):
            m.set_params(nonexistent=42)

    def test_repr_with_params(self):
        m = DummyRegressor(alpha=0.5)
        r = repr(m)
        assert "DummyRegressor" in r
        assert "alpha=0.5" in r

    def test_repr_no_params(self):
        """Estimator with no params should still have a valid repr."""

        class NoParams(RegressorMixin):
            def fit(self, X, y=None):
                return self

            def predict(self, X):
                return np.zeros(X.shape[0])

        m = NoParams()
        r = repr(m)
        assert r == "NoParams()"

    def test_fit_returns_self(self):
        m = DummyRegressor()
        result = m.fit(np.zeros((5, 2)), np.zeros(5))
        assert result is m


# ---------------------------------------------------------------------------
# Tests: RegressorMixin
# ---------------------------------------------------------------------------

class TestRegressorMixin:
    def test_score_r2(self):
        m = DummyRegressor()
        m.fit(None)
        X = np.array([[1], [2], [3]])
        y = np.array([1.0, 2.0, 3.0])
        # predict returns zeros, so R2 should be very negative
        score = m.score(X, y)
        assert isinstance(score, float)
        assert score < 0  # predicting zeros on nonzero y

    def test_score_perfect(self):
        """A model that predicts exactly should score 1.0."""

        class PerfectRegressor(RegressorMixin):
            def __init__(self):
                pass

            def fit(self, X, y=None):
                self._y = y
                self._fitted = True
                return self

            def predict(self, X):
                return self._y

        m = PerfectRegressor()
        y = np.array([1.0, 2.0, 3.0])
        m.fit(None, y)
        assert m.score(None, y) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Tests: ClassifierMixin
# ---------------------------------------------------------------------------

class TestClassifierMixin:
    def test_score_accuracy(self):
        m = DummyClassifier()
        m.fit(None)
        X = np.zeros((4, 2))
        y = np.array([0, 0, 1, 1])
        # predict returns all zeros => 2/4 correct
        score = m.score(X, y)
        assert score == pytest.approx(0.5)

    def test_score_returns_float(self):
        m = DummyClassifier()
        m.fit(None)
        score = m.score(np.zeros((3, 2)), np.array([0, 0, 0]))
        assert isinstance(score, float)


# ---------------------------------------------------------------------------
# Tests: ClusterMixin
# ---------------------------------------------------------------------------

class TestClusterMixin:
    def test_fit_predict(self):
        m = DummyClusterer()
        X = np.zeros((5, 2))
        labels = m.fit_predict(X)
        assert labels.shape == (5,)

    def test_fit_predict_returns_array(self):
        m = DummyClusterer()
        labels = m.fit_predict(np.zeros((10, 3)))
        assert isinstance(labels, np.ndarray)

    def test_closest_point(self):
        sample = np.array([0.0, 0.0])
        points = np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 3.0]])
        assert ClusterMixin.closest_point(sample, points) == 0

    def test_get_cluster_labels(self):
        clusters = [[0, 2], [1, 3]]
        labels = ClusterMixin._get_cluster_labels(clusters, 4)
        assert labels[0] == 0
        assert labels[1] == 1
        assert labels[2] == 0
        assert labels[3] == 1


# ---------------------------------------------------------------------------
# Tests: TransformerMixin
# ---------------------------------------------------------------------------

class TestTransformerMixin:
    def test_fit_transform(self):
        m = DummyTransformer(n_components=2)
        X = np.random.randn(10, 5)
        result = m.fit_transform(X)
        assert result.shape == (10, 2)

    def test_fit_transform_returns_array(self):
        m = DummyTransformer()
        result = m.fit_transform(np.random.randn(5, 3))
        assert isinstance(result, np.ndarray)
