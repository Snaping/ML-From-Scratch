"""Input-validation helpers (additive; mirrors a subset of sklearn.utils).

This module only *adds* utilities; it does not modify the existing
``data_manipulation`` / ``data_operation`` modules. A couple of widely used
splitting helpers are re-exported here so callers have a single import
surface for validation + data preparation.
"""
from __future__ import division

import numpy as np

# Re-exported for a single import surface (defined in data_manipulation).
from mlfromscratch.utils.data_manipulation import train_test_split, shuffle_data
# check_is_fitted is defined in base.estimator; re-exported here for
# discoverability alongside the other validation helpers.
from mlfromscratch.base.estimator import check_is_fitted

__all__ = [
    "check_array",
    "check_X_y",
    "check_consistent_length",
    "check_is_fitted",
    "train_test_split",
    "shuffle_data",
]


def check_array(X, dtype=float, ensure_2d=True):
    """Validate ``X`` and return it as a contiguous numpy array.

    Parameters
    ----------
    X : array-like
        Input data.
    dtype : numpy dtype or None, default=float
        Target dtype. If ``None`` the dtype is left unchanged.
    ensure_2d : bool, default=True
        Whether to require (and coerce 1-D input into) a 2-D array.

    Returns
    -------
    numpy.ndarray
    """
    array = np.asarray(X) if dtype is None else np.asarray(X, dtype=dtype)

    if ensure_2d and array.ndim == 1:
        array = array.reshape(-1, 1)

    if array.size == 0:
        raise ValueError("Found an empty array with shape %r." % (array.shape,))
    if not np.all(np.isfinite(array)):
        raise ValueError("Input contains NaN or infinity.")
    return array


def check_consistent_length(*arrays):
    """Check that all non-None arrays share the same first dimension."""
    lengths = [len(a) for a in arrays if a is not None]
    if len(set(lengths)) > 1:
        raise ValueError(
            "Found input variables with inconsistent numbers of samples: %r"
            % lengths
        )


def check_X_y(X, y, dtype=float, ensure_2d=True):
    """Validate ``X`` and ``y`` jointly and return them as numpy arrays."""
    X = check_array(X, dtype=dtype, ensure_2d=ensure_2d)
    y = np.asarray(y)
    check_consistent_length(X, y)
    return X, y
