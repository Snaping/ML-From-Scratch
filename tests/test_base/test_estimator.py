"""Tests for the BaseEstimator API, mixins, and check_is_fitted."""
import numpy as np
import pytest

from mlfromscratch.base import (
    BaseEstimator,
    ClassifierMixin,
    ClusterMixin,
    NotFittedError,
    RegressorMixin,
    TransformerMixin,
    check_is_fitted,
)
from mlfromscratch.supervised.regression import LinearRegression, Ridge
from mlfromscratch.supervised.classification import GaussianNB, KNeighborsClassifier
from mlfromscratch.unsupervised.clustering import KMeans
from mlfromscratch.unsupervised.dimensionality import PCA


def test_get_params_reads_constructor_signature():
    params = Ridge(alpha=2.0, max_iter=50, learning_rate=0.01).get_params()
    assert params == {"alpha": 2.0, "max_iter": 50, "learning_rate": 0.01}


def test_set_params_updates_and_returns_self():
    est = Ridge(alpha=1.0)
    returned = est.set_params(alpha=5.0)
    assert returned is est
    assert est.alpha == 5.0


def test_set_params_rejects_unknown_parameter():
    with pytest.raises(ValueError):
        Ridge().set_params(not_a_param=1)


def test_repr_lists_class_and_params():
    text = repr(Ridge(alpha=2.0, max_iter=50, learning_rate=0.01))
    assert text.startswith("Ridge(")
    assert "alpha=2.0" in text


def test_estimator_type_tags():
    assert LinearRegression._estimator_type == "regressor"
    assert GaussianNB._estimator_type == "classifier"
    assert KMeans._estimator_type == "clusterer"


def test_check_is_fitted_before_and_after_fit():
    est = KNeighborsClassifier()
    with pytest.raises(NotFittedError):
        check_is_fitted(est)
    est.fit(np.array([[0.0], [1.0]]), np.array([0, 1]))
    check_is_fitted(est)  # should not raise


def test_check_is_fitted_with_named_attribute():
    class Dummy(BaseEstimator):
        pass

    dummy = Dummy()
    with pytest.raises(NotFittedError):
        check_is_fitted(dummy, "coef_")
    dummy.coef_ = np.zeros(3)
    check_is_fitted(dummy, "coef_")


def test_regressor_mixin_score_is_r2(regression_raw):
    X, y = regression_raw
    score = LinearRegression(gradient_descent=False).fit(X, y).score(X, y)
    # Closed-form least squares -> high R^2 (capped by the fixture's noise).
    assert score > 0.9


def test_classifier_mixin_score_is_accuracy(classification_split):
    X_train, X_test, y_train, y_test = classification_split
    score = GaussianNB().fit(X_train, y_train).score(X_test, y_test)
    assert 0.0 <= score <= 1.0
    assert score > 0.8


def test_transformer_mixin_fit_transform(regression_raw):
    X, _ = regression_raw
    transformed = PCA(n_components=2).fit_transform(X)
    assert transformed.shape == (X.shape[0], 2)


def test_cluster_mixin_fit_predict(blobs):
    X, _ = blobs
    np.random.seed(0)
    km = KMeans(n_clusters=3)
    labels = km.fit_predict(X)
    assert labels.shape == (X.shape[0],)
    assert np.array_equal(labels, km.labels_)
