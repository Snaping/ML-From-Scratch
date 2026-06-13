"""
Tests for metrics -- compare with sklearn equivalents.
"""

import numpy as np
import pytest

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


# ---------------------------------------------------------------------------
# Classification metrics
# ---------------------------------------------------------------------------

class TestAccuracyScore:
    def test_perfect(self):
        assert accuracy_score([0, 1, 2], [0, 1, 2]) == pytest.approx(1.0)

    def test_half(self):
        assert accuracy_score([0, 0, 1, 1], [0, 0, 0, 0]) == pytest.approx(0.5)

    def test_vs_sklearn(self):
        from sklearn.metrics import accuracy_score as sk_acc

        y_true = [0, 1, 1, 0, 1, 0, 1, 1]
        y_pred = [0, 1, 0, 0, 1, 1, 1, 1]
        assert accuracy_score(y_true, y_pred) == pytest.approx(
            sk_acc(y_true, y_pred)
        )


class TestConfusionMatrix:
    def test_basic(self):
        cm = confusion_matrix([0, 0, 1, 1], [0, 1, 0, 1])
        assert cm.shape == (2, 2)
        assert cm[0, 0] == 1  # TN
        assert cm[0, 1] == 1  # FP
        assert cm[1, 0] == 1  # FN
        assert cm[1, 1] == 1  # TP

    def test_vs_sklearn(self):
        from sklearn.metrics import confusion_matrix as sk_cm

        y_true = [0, 1, 1, 0, 1, 0]
        y_pred = [0, 1, 0, 0, 1, 1]
        np.testing.assert_array_equal(
            confusion_matrix(y_true, y_pred),
            sk_cm(y_true, y_pred),
        )


class TestPrecisionScore:
    def test_binary(self):
        # TP=2, FP=1 => precision = 2/3
        p = precision_score([1, 1, 0, 0], [1, 1, 1, 0])
        assert p == pytest.approx(2.0 / 3.0)

    def test_vs_sklearn(self):
        from sklearn.metrics import precision_score as sk_prec

        y_true = [0, 1, 1, 0, 1, 0, 1]
        y_pred = [0, 1, 0, 0, 1, 1, 1]
        assert precision_score(y_true, y_pred) == pytest.approx(
            sk_prec(y_true, y_pred)
        )


class TestRecallScore:
    def test_binary(self):
        # TP=2, FN=1 => recall = 2/3
        r = recall_score([1, 1, 1, 0], [1, 1, 0, 0])
        assert r == pytest.approx(2.0 / 3.0)

    def test_vs_sklearn(self):
        from sklearn.metrics import recall_score as sk_rec

        y_true = [0, 1, 1, 0, 1, 0, 1]
        y_pred = [0, 1, 0, 0, 1, 1, 1]
        assert recall_score(y_true, y_pred) == pytest.approx(
            sk_rec(y_true, y_pred)
        )


class TestF1Score:
    def test_binary(self):
        f = f1_score([1, 1, 0, 0], [1, 0, 0, 0])
        # precision=1.0, recall=0.5 => f1 = 2*1*0.5/(1+0.5) = 2/3
        assert f == pytest.approx(2.0 / 3.0)

    def test_vs_sklearn(self):
        from sklearn.metrics import f1_score as sk_f1

        y_true = [0, 1, 1, 0, 1, 0, 1]
        y_pred = [0, 1, 0, 0, 1, 1, 1]
        assert f1_score(y_true, y_pred) == pytest.approx(
            sk_f1(y_true, y_pred)
        )


# ---------------------------------------------------------------------------
# Regression metrics
# ---------------------------------------------------------------------------

class TestMeanSquaredError:
    def test_perfect(self):
        assert mean_squared_error([1, 2, 3], [1, 2, 3]) == pytest.approx(0.0)

    def test_known_value(self):
        # errors: [1, 0, 1] => MSE = (1+0+1)/3 = 2/3
        assert mean_squared_error([1, 2, 3], [2, 2, 2]) == pytest.approx(2.0 / 3.0)

    def test_vs_sklearn(self):
        from sklearn.metrics import mean_squared_error as sk_mse

        y_true = [1.0, 2.0, 3.0, 4.0, 5.0]
        y_pred = [1.1, 2.2, 2.9, 4.1, 4.8]
        assert mean_squared_error(y_true, y_pred) == pytest.approx(
            sk_mse(y_true, y_pred)
        )


class TestMeanAbsoluteError:
    def test_perfect(self):
        assert mean_absolute_error([1, 2, 3], [1, 2, 3]) == pytest.approx(0.0)

    def test_known_value(self):
        # errors: [1, 0, 1] => MAE = (1+0+1)/3 = 2/3
        assert mean_absolute_error([1, 2, 3], [2, 2, 2]) == pytest.approx(2.0 / 3.0)


class TestR2Score:
    def test_perfect(self):
        assert r2_score([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)

    def test_predicting_mean(self):
        """Predicting the mean should give R2 close to 0."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.full_like(y_true, np.mean(y_true))
        assert r2_score(y_true, y_pred) == pytest.approx(0.0, abs=1e-10)

    def test_vs_sklearn(self):
        from sklearn.metrics import r2_score as sk_r2

        y_true = [1.0, 2.0, 3.0, 4.0, 5.0]
        y_pred = [1.1, 2.2, 2.9, 4.1, 4.8]
        assert r2_score(y_true, y_pred) == pytest.approx(
            sk_r2(y_true, y_pred)
        )
