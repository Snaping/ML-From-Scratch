"""Tests for the additive metrics, cross-checked against scikit-learn."""
import numpy as np
import pytest
from sklearn.metrics import (
    accuracy_score as sk_accuracy,
    confusion_matrix as sk_confusion,
    f1_score as sk_f1,
    mean_absolute_error as sk_mae,
    mean_squared_error as sk_mse,
    precision_score as sk_precision,
    r2_score as sk_r2,
    recall_score as sk_recall,
)

from mlfromscratch.utils.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

Y_TRUE = np.array([0, 1, 1, 0, 1, 1, 0, 0, 1, 0])
Y_PRED = np.array([0, 1, 0, 0, 1, 1, 1, 0, 1, 0])
R_TRUE = np.array([3.0, -0.5, 2.0, 7.0, 1.1])
R_PRED = np.array([2.5, 0.0, 2.0, 8.0, 1.3])


def test_accuracy_matches_sklearn():
    assert accuracy_score(Y_TRUE, Y_PRED) == pytest.approx(sk_accuracy(Y_TRUE, Y_PRED))


def test_mse_matches_sklearn():
    assert mean_squared_error(R_TRUE, R_PRED) == pytest.approx(sk_mse(R_TRUE, R_PRED))


def test_mae_matches_sklearn():
    assert mean_absolute_error(R_TRUE, R_PRED) == pytest.approx(sk_mae(R_TRUE, R_PRED))


def test_r2_matches_sklearn():
    assert r2_score(R_TRUE, R_PRED) == pytest.approx(sk_r2(R_TRUE, R_PRED))


def test_r2_constant_target_returns_zero():
    assert r2_score(np.array([4.0, 4.0, 4.0]), np.array([1.0, 2.0, 3.0])) == 0.0


def test_confusion_matrix_matches_sklearn():
    assert np.array_equal(confusion_matrix(Y_TRUE, Y_PRED), sk_confusion(Y_TRUE, Y_PRED))


def test_precision_recall_f1_binary_match_sklearn():
    assert precision_score(Y_TRUE, Y_PRED) == pytest.approx(sk_precision(Y_TRUE, Y_PRED))
    assert recall_score(Y_TRUE, Y_PRED) == pytest.approx(sk_recall(Y_TRUE, Y_PRED))
    assert f1_score(Y_TRUE, Y_PRED) == pytest.approx(sk_f1(Y_TRUE, Y_PRED))


def test_precision_recall_f1_macro_match_sklearn():
    assert precision_score(Y_TRUE, Y_PRED, average="macro") == pytest.approx(
        sk_precision(Y_TRUE, Y_PRED, average="macro")
    )
    assert recall_score(Y_TRUE, Y_PRED, average="macro") == pytest.approx(
        sk_recall(Y_TRUE, Y_PRED, average="macro")
    )
    assert f1_score(Y_TRUE, Y_PRED, average="macro") == pytest.approx(
        sk_f1(Y_TRUE, Y_PRED, average="macro")
    )
