"""
Tests for validation utilities.
"""

import numpy as np
import pytest

from mlfromscratch.base import NotFittedError
from mlfromscratch.utils.validation import (
    check_array,
    check_X_y,
    check_is_fitted,
    check_classification_targets,
    column_or_1d,
)


class TestCheckArray:
    def test_basic(self):
        X = check_array([[1, 2], [3, 4]])
        assert X.shape == (2, 2)
        assert X.dtype == np.float64

    def test_1d_to_2d(self):
        X = check_array([1, 2, 3], ensure_2d=True)
        assert X.shape == (3, 1)

    def test_add_bias(self):
        X = check_array([[1, 2], [3, 4]], add_bias=True)
        assert X.shape == (2, 3)
        np.testing.assert_array_equal(X[:, 0], [1.0, 1.0])

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            check_array([])

    def test_dtype(self):
        X = check_array([[1, 2]], dtype=np.float32)
        assert X.dtype == np.float32


class TestCheckXY:
    def test_basic(self):
        X, y = check_X_y([[1, 2], [3, 4]], [0, 1])
        assert X.shape == (2, 2)
        assert y.shape == (2,)

    def test_inconsistent_samples(self):
        with pytest.raises(ValueError, match="inconsistent"):
            check_X_y([[1, 2], [3, 4]], [0, 1, 2])

    def test_add_bias(self):
        X, y = check_X_y([[1, 2], [3, 4]], [0, 1], add_bias=True)
        assert X.shape == (2, 3)
        np.testing.assert_array_equal(X[:, 0], [1.0, 1.0])

    def test_y_2d(self):
        X, y = check_X_y([[1], [2]], [3, 4], y_2d=True)
        assert y.shape == (2, 1)

    def test_1d_X_reshaped(self):
        X, y = check_X_y([1, 2, 3], [4, 5, 6])
        assert X.shape == (3, 1)


class TestCheckIsFitted:
    def test_not_fitted_raises(self):
        class Dummy:
            pass

        with pytest.raises(NotFittedError):
            check_is_fitted(Dummy())

    def test_fitted_passes(self):
        class Dummy:
            _fitted = True

        check_is_fitted(Dummy())  # should not raise

    def test_specific_attributes(self):
        class Dummy:
            pass

        d = Dummy()
        with pytest.raises(NotFittedError, match="weights_"):
            check_is_fitted(d, attributes=["weights_"])

    def test_specific_attributes_present(self):
        class Dummy:
            weights_ = np.array([1, 2])

        check_is_fitted(Dummy(), attributes=["weights_"])  # should not raise


class TestColumnOr1d:
    def test_2d_single_column(self):
        y = column_or_1d(np.array([[1], [2], [3]]))
        assert y.ndim == 1
        assert y.shape == (3,)

    def test_already_1d(self):
        y = column_or_1d([1, 2, 3])
        assert y.ndim == 1

    def test_2d_multi_column_unchanged(self):
        y = column_or_1d(np.array([[1, 2], [3, 4]]))
        assert y.ndim == 2


class TestCheckClassificationTargets:
    def test_integer_labels(self):
        y = check_classification_targets([0, 1, 2, 1])
        assert len(y) == 4

    def test_continuous_raises(self):
        with pytest.raises(ValueError, match="continuous"):
            check_classification_targets([0.1, 0.5, 0.9])

    def test_float_integers_ok(self):
        """Float values that are whole numbers should pass."""
        y = check_classification_targets([0.0, 1.0, 2.0])
        assert len(y) == 3
