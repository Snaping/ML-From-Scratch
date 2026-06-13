"""Tests for the additive validation helpers."""
import numpy as np
import pytest

from mlfromscratch.base import NotFittedError
from mlfromscratch.utils.validation import (
    check_array,
    check_consistent_length,
    check_is_fitted,
    check_X_y,
)


def test_check_array_reshapes_1d_to_2d():
    out = check_array([1.0, 2.0, 3.0])
    assert out.shape == (3, 1)


def test_check_array_keeps_2d():
    out = check_array([[1.0, 2.0], [3.0, 4.0]])
    assert out.shape == (2, 2)


def test_check_array_rejects_empty():
    with pytest.raises(ValueError):
        check_array(np.empty((0, 3)))


def test_check_array_rejects_nan():
    with pytest.raises(ValueError):
        check_array([[1.0, np.nan]])


def test_check_array_rejects_inf():
    with pytest.raises(ValueError):
        check_array([[1.0, np.inf]])


def test_check_array_casts_to_float():
    out = check_array([[1, 2], [3, 4]])
    assert out.dtype == np.dtype(float)


def test_check_consistent_length_ok():
    check_consistent_length(np.zeros(5), np.ones(5), None)  # no raise


def test_check_consistent_length_mismatch():
    with pytest.raises(ValueError):
        check_consistent_length(np.zeros(5), np.ones(4))


def test_check_X_y_returns_arrays():
    X, y = check_X_y([[1.0], [2.0], [3.0]], [0, 1, 0])
    assert X.shape == (3, 1)
    assert y.shape == (3,)


def test_check_X_y_length_mismatch():
    with pytest.raises(ValueError):
        check_X_y([[1.0], [2.0]], [0, 1, 0])


def test_check_is_fitted_reexport_raises():
    class Dummy:
        pass

    with pytest.raises(NotFittedError):
        check_is_fitted(Dummy(), "coef_")
