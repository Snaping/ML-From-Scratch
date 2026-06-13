"""
Tests for classification models -- compared with sklearn equivalents.
"""

import numpy as np
import pytest

from mlfromscratch.base import NotFittedError
from mlfromscratch.supervised.classification import (
    ClassificationTree,
    KNN,
    LogisticRegression,
    NaiveBayes,
)


# ---------------------------------------------------------------------------
# LogisticRegression
# ---------------------------------------------------------------------------

class TestLogisticRegression:
    def test_fit_returns_self(self, classification_data):
        X, y = classification_data
        model = LogisticRegression(learning_rate=0.1, n_iterations=500)
        result = model.fit(X, y)
        assert result is model

    def test_predict_shape(self, classification_data):
        X, y = classification_data
        model = LogisticRegression(n_iterations=500)
        model.fit(X, y)
        y_pred = model.predict(X)
        assert y_pred.shape == y.shape

    def test_predict_values_binary(self, classification_data):
        X, y = classification_data
        model = LogisticRegression(n_iterations=500)
        model.fit(X, y)
        y_pred = model.predict(X)
        assert set(np.unique(y_pred)).issubset({0, 1})

    def test_score_reasonable(self, classification_data):
        X, y = classification_data
        model = LogisticRegression(n_iterations=2000, learning_rate=0.1)
        model.fit(X, y)
        score = model.score(X, y)
        assert score > 0.55  # GD-based logistic regression on separable data

    def test_not_fitted_raises(self):
        model = LogisticRegression()
        with pytest.raises(NotFittedError):
            model.predict(np.zeros((5, 3)))

    def test_get_params(self):
        model = LogisticRegression(learning_rate=0.5, n_iterations=100)
        params = model.get_params()
        assert params["learning_rate"] == 0.5
        assert params["n_iterations"] == 100

    def test_set_params(self):
        model = LogisticRegression()
        model.set_params(n_iterations=200)
        assert model.n_iterations == 200

    def test_vs_sklearn(self, classification_data):
        from sklearn.linear_model import LogisticRegression as SklearnLR

        X, y = classification_data
        model = LogisticRegression(learning_rate=0.1, n_iterations=2000)
        model.fit(X, y)
        y_pred_ours = model.predict(X)

        sk_model = SklearnLR(max_iter=1000, solver="lbfgs")
        sk_model.fit(X, y)
        y_pred_sk = sk_model.predict(X)

        # Both should agree on most predictions
        accuracy = np.mean(y_pred_ours == y_pred_sk)
        assert accuracy > 0.7


# ---------------------------------------------------------------------------
# NaiveBayes
# ---------------------------------------------------------------------------

class TestNaiveBayes:
    def test_fit_returns_self(self, classification_data):
        X, y = classification_data
        model = NaiveBayes()
        result = model.fit(X, y)
        assert result is model

    def test_predict_shape(self, classification_data):
        X, y = classification_data
        model = NaiveBayes()
        model.fit(X, y)
        y_pred = model.predict(X)
        assert y_pred.shape == y.shape

    def test_score_reasonable(self, classification_data):
        X, y = classification_data
        model = NaiveBayes()
        model.fit(X, y)
        score = model.score(X, y)
        assert score > 0.5

    def test_not_fitted_raises(self):
        model = NaiveBayes()
        with pytest.raises(NotFittedError):
            model.predict(np.zeros((5, 3)))

    def test_vs_sklearn(self, classification_data):
        from sklearn.naive_bayes import GaussianNB

        X, y = classification_data
        model = NaiveBayes()
        model.fit(X, y)
        y_pred_ours = model.predict(X)

        sk_model = GaussianNB()
        sk_model.fit(X, y)
        y_pred_sk = sk_model.predict(X)

        # Should agree on most predictions
        accuracy = np.mean(y_pred_ours == y_pred_sk)
        assert accuracy > 0.8


# ---------------------------------------------------------------------------
# KNN
# ---------------------------------------------------------------------------

class TestKNN:
    def test_fit_returns_self(self, classification_data):
        X, y = classification_data
        model = KNN(n_neighbors=5)
        result = model.fit(X, y)
        assert result is model

    def test_predict_shape(self, classification_data_small):
        X, y = classification_data_small
        model = KNN(n_neighbors=3)
        model.fit(X, y)
        y_pred = model.predict(X)
        assert y_pred.shape == y.shape

    def test_score_reasonable(self, classification_data_small):
        X, y = classification_data_small
        model = KNN(n_neighbors=3)
        model.fit(X, y)
        score = model.score(X, y)
        # KNN on training data should be high (1-NN would be perfect)
        assert score > 0.7

    def test_not_fitted_raises(self):
        model = KNN(n_neighbors=3)
        with pytest.raises(NotFittedError):
            model.predict(np.zeros((5, 3)))

    def test_get_params(self):
        model = KNN(n_neighbors=7)
        params = model.get_params()
        assert params["n_neighbors"] == 7

    def test_set_params(self):
        model = KNN()
        model.set_params(n_neighbors=10)
        assert model.n_neighbors == 10

    def test_vs_sklearn(self, classification_data_small):
        from sklearn.neighbors import KNeighborsClassifier

        X, y = classification_data_small
        model = KNN(n_neighbors=5)
        model.fit(X, y)
        y_pred_ours = model.predict(X)

        sk_model = KNeighborsClassifier(n_neighbors=5)
        sk_model.fit(X, y)
        y_pred_sk = sk_model.predict(X)

        # KNN should match exactly
        np.testing.assert_array_equal(y_pred_ours, y_pred_sk)


# ---------------------------------------------------------------------------
# ClassificationTree
# ---------------------------------------------------------------------------

class TestClassificationTree:
    def test_fit_returns_self(self, classification_data_small):
        X, y = classification_data_small
        model = ClassificationTree(max_depth=5)
        result = model.fit(X, y)
        assert result is model

    def test_predict_shape(self, classification_data_small):
        X, y = classification_data_small
        model = ClassificationTree(max_depth=5)
        model.fit(X, y)
        y_pred = model.predict(X)
        # predict returns a list from DecisionTree.predict
        assert len(y_pred) == len(y)

    def test_score_reasonable(self, classification_data_small):
        X, y = classification_data_small
        model = ClassificationTree(max_depth=10)
        model.fit(X, y)
        y_pred = np.array(model.predict(X))
        from mlfromscratch.utils.metrics import accuracy_score
        acc = accuracy_score(y, y_pred)
        # Decision tree on training data should be high
        assert acc > 0.7

    def test_not_fitted_raises(self):
        model = ClassificationTree()
        with pytest.raises(NotFittedError):
            model.predict(np.zeros((5, 3)))

    def test_vs_sklearn(self, classification_data_small):
        """Both should achieve reasonable accuracy, even if predictions differ."""
        from sklearn.tree import DecisionTreeClassifier as SklearnTree
        from mlfromscratch.utils.metrics import accuracy_score

        X, y = classification_data_small
        model = ClassificationTree(max_depth=5)
        model.fit(X, y)
        y_pred_ours = np.array(model.predict(X))

        sk_model = SklearnTree(max_depth=5)
        sk_model.fit(X, y)
        y_pred_sk = sk_model.predict(X)

        acc_ours = accuracy_score(y, y_pred_ours)
        acc_sk = accuracy_score(y, y_pred_sk)

        # Both should achieve decent accuracy on training data
        assert acc_ours > 0.6
        assert acc_sk > 0.6
