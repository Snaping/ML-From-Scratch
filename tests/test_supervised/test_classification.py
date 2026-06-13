"""Tests for the supervised.classification core.

Deterministic estimators (GaussianNB, KNeighborsClassifier) are compared to
scikit-learn for an exact prediction match; the iterative / randomised ones
(LogisticRegression, RandomForest, SVC) use accuracy thresholds on seeded data.
"""
import numpy as np
import pytest
from sklearn.naive_bayes import GaussianNB as SKGaussianNB
from sklearn.neighbors import KNeighborsClassifier as SKKNeighbors

from mlfromscratch.base import NotFittedError
from mlfromscratch.supervised.classification import (
    DecisionTreeClassifier,
    GaussianNB,
    KNeighborsClassifier,
    LogisticRegression,
    RandomForestClassifier,
    SVC,
)


def _accuracy(y_true, y_pred):
    return np.mean(np.asarray(y_true) == np.asarray(y_pred))


def test_logistic_regression_fits(classification_split):
    X_train, X_test, y_train, y_test = classification_split
    np.random.seed(0)
    model = LogisticRegression(learning_rate=0.01, max_iter=3000).fit(X_train, y_train)
    assert _accuracy(y_test, model.predict(X_test)) > 0.85


def test_decision_tree_classifier_fits(classification_split):
    X_train, X_test, y_train, y_test = classification_split
    model = DecisionTreeClassifier(max_depth=6).fit(X_train, y_train)
    preds = model.predict(X_test)
    assert isinstance(preds, np.ndarray)
    assert _accuracy(y_train, model.predict(X_train)) > 0.95
    assert _accuracy(y_test, preds) > 0.75


def test_random_forest_fits(classification_split):
    X_train, X_test, y_train, y_test = classification_split
    np.random.seed(0)
    model = RandomForestClassifier(n_estimators=15, max_depth=6).fit(X_train, y_train)
    assert _accuracy(y_test, model.predict(X_test)) > 0.75


def test_gaussian_nb_matches_sklearn(classification_split):
    X_train, X_test, y_train, y_test = classification_split
    ours = GaussianNB().fit(X_train, y_train).predict(X_test)
    sk = SKGaussianNB().fit(X_train, y_train).predict(X_test)
    assert np.array_equal(ours.astype(int), sk.astype(int))


def test_knn_matches_sklearn(classification_split):
    X_train, X_test, y_train, y_test = classification_split
    ours = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train).predict(X_test)
    sk = SKKNeighbors(n_neighbors=5).fit(X_train, y_train).predict(X_test)
    assert np.array_equal(ours.astype(int), sk.astype(int))


def test_svc_fits(classification_pm1):
    X_train, X_test, y_train, y_test = classification_pm1
    model = SVC(kernel="rbf", C=1.0).fit(X_train, y_train)
    assert _accuracy(y_test, model.predict(X_test)) > 0.8


def test_svc_rejects_unknown_kernel(classification_pm1):
    X_train, _, y_train, _ = classification_pm1
    with pytest.raises(ValueError):
        SVC(kernel="not_a_kernel").fit(X_train, y_train)


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        GaussianNB().predict(np.zeros((2, 3)))
