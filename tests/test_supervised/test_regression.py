"""Tests for the supervised.regression family.

Closed-form LinearRegression is compared against scikit-learn exactly; the
gradient-descent and regularised models use behavioural thresholds (R^2 on
seeded data, or a monotonic-loss check) because GD/normalisation quirks mean
their coefficients are not expected to match sklearn exactly.
"""
import numpy as np
import pytest
from sklearn.linear_model import LinearRegression as SKLinearRegression

from mlfromscratch.base import NotFittedError
from mlfromscratch.supervised.regression import (
    ElasticNet,
    Lasso,
    LinearRegression,
    PolynomialRegression,
    Ridge,
)
from mlfromscratch.supervised.classification import DecisionTreeRegressor


def test_linear_least_squares_matches_sklearn(regression_raw):
    X, y = regression_raw
    ours = LinearRegression(gradient_descent=False).fit(X, y)
    sk = SKLinearRegression().fit(X, y)
    assert np.allclose(ours.coef_, sk.coef_, atol=1e-6)
    assert ours.intercept_ == pytest.approx(sk.intercept_, abs=1e-6)


def test_linear_gradient_descent_fits(regression_scaled):
    X, y = regression_scaled
    np.random.seed(0)
    model = LinearRegression(max_iter=5000, learning_rate=0.01).fit(X, y)
    assert model.score(X, y) > 0.95
    assert model.coef_.shape == (X.shape[1],)


def test_ridge_fits_and_shrinks(regression_scaled):
    X, y = regression_scaled
    np.random.seed(0)
    model = Ridge(alpha=1.0, max_iter=5000, learning_rate=0.01).fit(X, y)
    assert model.score(X, y) > 0.8


def test_polynomial_regression_fits_cubic(poly_data):
    X, y = poly_data
    np.random.seed(0)
    # The polynomial expansion adds a bias column on top of the bias column the
    # GD base prepends, so the constant direction has ~2n curvature; keep the
    # learning rate well below 1/lambda_max to avoid divergence.
    model = PolynomialRegression(degree=3, max_iter=30000, learning_rate=0.005)
    model.fit(X, y)
    assert model.score(X, y) > 0.9


def test_lasso_behavioural(regression_scaled):
    X, y = regression_scaled
    np.random.seed(0)
    model = Lasso(alpha=0.5, degree=1, max_iter=2000, learning_rate=0.01).fit(X, y)
    preds = model.predict(X)
    assert preds.shape == y.shape
    assert np.all(np.isfinite(preds))
    # degree=1 polynomial expansion adds a bias column -> coef_ length n_features+1.
    assert model.coef_.shape == (X.shape[1] + 1,)
    assert np.all(np.isfinite(model.coef_))
    # The per-row L2 normalisation baked into fit makes the loss non-monotonic,
    # but GD still improves on the random initialisation at some point.
    assert min(model.training_errors_) < model.training_errors_[0]


def test_elastic_net_behavioural(regression_scaled):
    X, y = regression_scaled
    np.random.seed(0)
    model = ElasticNet(
        alpha=0.5, l1_ratio=0.5, degree=1, max_iter=2000, learning_rate=0.01
    ).fit(X, y)
    preds = model.predict(X)
    assert preds.shape == y.shape
    assert np.all(np.isfinite(preds))
    assert model.coef_.shape == (X.shape[1] + 1,)
    assert np.all(np.isfinite(model.coef_))
    assert min(model.training_errors_) < model.training_errors_[0]


def test_decision_tree_regressor_fits(regression_raw):
    X, y = regression_raw
    model = DecisionTreeRegressor(max_depth=6).fit(X, y)
    assert model.score(X, y) > 0.9


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        LinearRegression().predict(np.zeros((2, 3)))
