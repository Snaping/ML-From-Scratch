"""
mlfromscratch.utils.validation
===============================

Input validation and data-checking utilities.

These helpers centralise the repetitive type-checking, shape-checking
and optional bias-column insertion that was previously scattered across
every model's ``fit()`` method.

Key functions
-------------
``check_array``
    Validate a single array and optionally prepend a bias column.
``check_X_y``
    Validate an (X, y) pair for supervised learning.
``check_is_fitted``
    Raise ``NotFittedError`` if a model has not been fitted.
``column_or_1d``
    Squeeze a single-column 2-D array to 1-D.
``check_classification_targets``
    Ensure targets are discrete (not continuous floats).
"""

from __future__ import division

from typing import Optional, Sequence, Union

import numpy as np

from mlfromscratch.base.exceptions import NotFittedError


def check_array(
    X,
    add_bias: bool = False,
    ensure_2d: bool = True,
    dtype=np.float64,
) -> np.ndarray:
    """Validate and optionally augment an input array.

    Parameters
    ----------
    X : array-like
        Input data.
    add_bias : bool, default=False
        If ``True``, prepend a column of ones (intercept / bias feature).
        This replaces the inline ``np.insert(X, 0, 1, axis=1)`` calls
        that appeared in ``regression.py``, ``bayesian_regression.py``, etc.
    ensure_2d : bool, default=True
        If ``True`` and *X* is 1-D, reshape to ``(n, 1)``.
    dtype : dtype, default=np.float64
        Target data type.

    Returns
    -------
    X : np.ndarray
        Validated (and possibly augmented) array.

    Raises
    ------
    ValueError
        If *X* is empty.
    """
    X = np.array(X, dtype=dtype)
    if X.size == 0:
        raise ValueError("Input array X must not be empty.")
    if ensure_2d and X.ndim == 1:
        X = X.reshape(-1, 1)
    if add_bias:
        X = np.insert(X, 0, 1.0, axis=1)
    return X


def check_X_y(
    X,
    y,
    add_bias: bool = False,
    y_2d: bool = False,
    dtype=np.float64,
):
    """Validate an (X, y) pair for supervised learning.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Feature matrix.
    y : array-like of shape (n_samples,) or (n_samples, n_outputs)
        Target values.
    add_bias : bool, default=False
        Prepend a bias column of ones to *X*.
    y_2d : bool, default=False
        If ``True``, reshape 1-D *y* to ``(n, 1)``.
    dtype : dtype, default=np.float64
        Target data type for both *X* and *y*.

    Returns
    -------
    X : np.ndarray
    y : np.ndarray

    Raises
    ------
    ValueError
        If the number of samples in *X* and *y* do not match.
    """
    X = np.array(X, dtype=dtype)
    y = np.array(y, dtype=dtype)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if y_2d and y.ndim == 1:
        y = y.reshape(-1, 1)
    if X.shape[0] != y.shape[0]:
        raise ValueError(
            f"X and y have inconsistent numbers of samples: "
            f"X.shape[0]={X.shape[0]}, y.shape[0]={y.shape[0]}."
        )
    if add_bias:
        X = np.insert(X, 0, 1.0, axis=1)
    return X, y


def check_is_fitted(estimator, attributes: Optional[Sequence[str]] = None) -> None:
    """Raise ``NotFittedError`` if the estimator has not been fitted.

    Parameters
    ----------
    estimator : BaseEstimator
        The estimator instance to check.
    attributes : sequence of str, optional
        Specific attribute names to check.  If ``None``, the estimator's
        ``_fitted`` flag is checked.

    Raises
    ------
    NotFittedError
        If the estimator is not fitted.
    """
    if attributes is not None:
        for attr in attributes:
            if not hasattr(estimator, attr):
                raise NotFittedError(
                    f"This {type(estimator).__name__} instance is not fitted yet. "
                    f"Call 'fit' before using '{attr}'."
                )
    else:
        if not getattr(estimator, "_fitted", False):
            raise NotFittedError(
                f"This {type(estimator).__name__} instance is not fitted yet. "
                f"Call 'fit' with appropriate arguments before using this method."
            )


def column_or_1d(y) -> np.ndarray:
    """Squeeze a single-column 2-D array to 1-D.

    Parameters
    ----------
    y : array-like
        Target array.

    Returns
    -------
    y : np.ndarray
        1-D array.
    """
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] == 1:
        return y.ravel()
    return y


def check_classification_targets(y) -> np.ndarray:
    """Verify that target values are discrete class labels.

    Parameters
    ----------
    y : array-like
        Target values.

    Returns
    -------
    y : np.ndarray
        Validated target array.

    Raises
    ------
    ValueError
        If *y* contains non-integer float values (suggesting a regression
        problem).
    """
    y = np.asarray(y)
    if y.dtype.kind == "f" and not np.all(y == y.astype(int)):
        raise ValueError(
            "Unknown label type: continuous. "
            "Maybe you are trying to fit a classifier on regression targets."
        )
    return y
