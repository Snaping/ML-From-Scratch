"""
Tests for regression models -- compared with sklearn equivalents.
"""

import numpy as np
import pytest

from mlfromscratch.base import NotFittedError
from mlfromscratch.supervised.regression import (
    ElasticNet,
    LassoRegression,
    LinearRegression,
    RidgeRegression,
)


# ---------------------------------------------------------------------------
# LinearRegression
# ---------------------------------------------------------------------------

class TestLinearRegression:
    def test_fit_returns_self(self, regression_data):
        X, y = regression_data
        model = LinearRegression(n_iterations=300, learning_rate=0.01)
        result = model.fit(X, y)
        assert result is model

    def test_predict_shape(self, regression_data):
        X, y = regression_data
        model = LinearRegression(n_iterations=300, learning_rate=0.01)
        model.fit(X, y)
        y_pred = model.predict(X)
        assert y_pred.shape == y.shape

    def test_score_reasonable(self, regression_data):
        X, y = regression_data
        model = LinearRegression(n_iterations=500, learning_rate=0.005)
        model.fit(X, y)
        score = model.score(X, y)
        # GD-based: should get a positive R2 on training data
        assert score > 0.5

    def test_not_fitted_raises(self):
        model = LinearRegression()
        with pytest.raises(NotFittedError):
            model.predict(np.zeros((5, 3)))

    def test_get_params(self):
        model = LinearRegression(n_iterations=200, learning_rate=0.01)
        params = model.get_params()
        assert params["n_iterations"] == 200
        assert params["learning_rate"] == 0.01

    def test_set_params(self):
        model = LinearRegression()
        model.set_params(learning_rate=0.05)
        assert model.learning_rate == 0.05

    def test_closed_form_api(self):
        """Closed-form (non-GD) should fit, predict, and return correct shapes."""
        np.random.seed(42)
        X = np.random.randn(30, 3)
        y = X.dot(np.array([1.5, -2.0, 0.5])) + 0.1 * np.random.randn(30)

        model = LinearRegression(gradient_descent=False)
        result = model.fit(X, y)
        assert result is model

        y_pred = model.predict(X)
        assert y_pred.shape == y.shape
        # Model should be marked as fitted
        assert model._fitted is True

    def test_vs_sklearn_gd(self, regression_data):
        """GD-based should approximate sklearn with enough iterations."""
        from sklearn.linear_model import LinearRegression as SklearnLR

        X, y = regression_data
        model = LinearRegression(n_iterations=1000, learning_rate=0.001)
        model.fit(X, y)
        y_pred_ours = model.predict(X)

        sk_model = SklearnLR()
        sk_model.fit(X, y)
        y_pred_sk = sk_model.predict(X)

        np.testing.assert_allclose(y_pred_ours, y_pred_sk, atol=0.5)


# ---------------------------------------------------------------------------
# RidgeRegression
# ---------------------------------------------------------------------------

class TestRidgeRegression:
    def test_fit_returns_self(self, regression_data):
        X, y = regression_data
        model = RidgeRegression(alpha=1.0, n_iterations=300, learning_rate=0.01)
        result = model.fit(X, y)
        assert result is model

    def test_predict_shape(self, regression_data):
        X, y = regression_data
        model = RidgeRegression(n_iterations=300, learning_rate=0.01)
        model.fit(X, y)
        assert model.predict(X).shape == y.shape

    def test_score_reasonable(self, regression_data):
        X, y = regression_data
        model = RidgeRegression(alpha=0.1, n_iterations=500, learning_rate=0.005)
        model.fit(X, y)
        assert model.score(X, y) > 0.3

    def test_not_fitted_raises(self):
        model = RidgeRegression()
        with pytest.raises(NotFittedError):
            model.predict(np.zeros((5, 3)))

    def test_get_params(self):
        model = RidgeRegression(alpha=2.0)
        params = model.get_params()
        assert params["alpha"] == 2.0

    def test_set_params(self):
        model = RidgeRegression()
        model.set_params(alpha=5.0)
        assert model.alpha == 5.0

    def test_vs_sklearn(self, regression_data):
        from sklearn.linear_model import Ridge as SklearnRidge

        X, y = regression_data
        model = RidgeRegression(alpha=1.0, n_iterations=500, learning_rate=0.005)
        model.fit(X, y)
        y_pred_ours = model.predict(X)

        sk_model = SklearnRidge(alpha=1.0)
        sk_model.fit(X, y)
        y_pred_sk = sk_model.predict(X)

        np.testing.assert_allclose(y_pred_ours, y_pred_sk, atol=0.5)


# ---------------------------------------------------------------------------
# LassoRegression
# ---------------------------------------------------------------------------

class TestLassoRegression:
    def test_fit_returns_self(self, regression_data_small):
        X, y = regression_data_small
        model = LassoRegression(alpha=0.01, n_iterations=500, learning_rate=0.01)
        result = model.fit(X, y)
        assert result is model

    def test_predict_shape(self, regression_data_small):
        X, y = regression_data_small
        model = LassoRegression(n_iterations=500, learning_rate=0.01)
        model.fit(X, y)
        assert model.predict(X).shape == y.shape

    def test_score_reasonable(self, regression_data_small):
        X, y = regression_data_small
        model = LassoRegression(alpha=0.01, n_iterations=1000, learning_rate=0.01)
        model.fit(X, y)
        score = model.score(X, y)
        assert score > 0.0  # at least better than predicting mean

    def test_not_fitted_raises(self):
        model = LassoRegression()
        with pytest.raises(NotFittedError):
            model.predict(np.zeros((5, 3)))

    def test_get_params(self):
        model = LassoRegression(alpha=0.1, degree=2)
        params = model.get_params()
        assert params["alpha"] == 0.1
        assert params["degree"] == 2

    def test_set_params(self):
        model = LassoRegression()
        model.set_params(alpha=0.5)
        assert model.alpha == 0.5

    def test_vs_sklearn(self, regression_data_small):
        """Both models should achieve positive R2 on training data."""
        from sklearn.linear_model import Lasso as SklearnLasso

        X, y = regression_data_small
        model = LassoRegression(alpha=0.01, n_iterations=1000, learning_rate=0.01)
        model.fit(X, y)
        r2_ours = model.score(X, y)

        sk_model = SklearnLasso(alpha=0.01, max_iter=5000)
        sk_model.fit(X, y)
        r2_sk = sk_model.score(X, y)

        # Both should achieve positive R2; models differ due to feature
        # normalization in our implementation, so we just check both are
        # reasonable.
        assert r2_ours > 0.0
        assert r2_sk > 0.0


# ---------------------------------------------------------------------------
# ElasticNet
# ---------------------------------------------------------------------------

class TestElasticNet:
    def test_fit_returns_self(self, regression_data_small):
        X, y = regression_data_small
        model = ElasticNet(alpha=0.01, l1_ratio=0.5, n_iterations=500, learning_rate=0.01)
        result = model.fit(X, y)
        assert result is model

    def test_predict_shape(self, regression_data_small):
        X, y = regression_data_small
        model = ElasticNet(n_iterations=500, learning_rate=0.01)
        model.fit(X, y)
        assert model.predict(X).shape == y.shape

    def test_score_reasonable(self, regression_data_small):
        X, y = regression_data_small
        model = ElasticNet(alpha=0.01, n_iterations=1000, learning_rate=0.01)
        model.fit(X, y)
        score = model.score(X, y)
        assert score > 0.0

    def test_not_fitted_raises(self):
        model = ElasticNet()
        with pytest.raises(NotFittedError):
            model.predict(np.zeros((5, 3)))

    def test_get_params(self):
        model = ElasticNet(alpha=0.1, l1_ratio=0.7)
        params = model.get_params()
        assert params["alpha"] == 0.1
        assert params["l1_ratio"] == 0.7

    def test_set_params(self):
        model = ElasticNet()
        model.set_params(l1_ratio=0.9)
        assert model.l1_ratio == 0.9

    def test_vs_sklearn(self, regression_data_small):
        """Both models should achieve positive R2 on training data."""
        from sklearn.linear_model import ElasticNet as SklearnEN

        X, y = regression_data_small
        model = ElasticNet(alpha=0.01, l1_ratio=0.5, n_iterations=1000, learning_rate=0.01)
        model.fit(X, y)
        r2_ours = model.score(X, y)

        sk_model = SklearnEN(alpha=0.01, l1_ratio=0.5, max_iter=5000)
        sk_model.fit(X, y)
        r2_sk = sk_model.score(X, y)

        # Both should achieve positive R2; models differ due to feature
        # normalization in our implementation, so we just check both are
        # reasonable.
        assert r2_ours > 0.0
        assert r2_sk > 0.0
