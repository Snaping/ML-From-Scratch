"""
mlfromscratch.base
==================

Core abstractions for all estimators in mlfromscratch.

This module provides:

- ``BaseEstimator``: Abstract base class with ``get_params`` / ``set_params``.
- ``RegressorMixin``: Adds ``score()`` returning R-squared.
- ``ClassifierMixin``: Adds ``score()`` returning accuracy.
- ``ClusterMixin``: Adds ``fit_predict()`` and shared cluster helpers.
- ``TransformerMixin``: Adds ``fit_transform()``.
- ``ProfileMixin``: Optional cProfile profiling.
- ``NotFittedError`` / ``ConvergenceWarning``: Standard exceptions.

All concrete models in ``mlfromscratch.supervised``, ``mlfromscratch.unsupervised``
and related sub-packages inherit from one of these classes.
"""

from mlfromscratch.base.estimator import (
    BaseEstimator,
    ClassifierMixin,
    ClusterMixin,
    ProfileMixin,
    RegressorMixin,
    TransformerMixin,
)
from mlfromscratch.base.exceptions import ConvergenceWarning, NotFittedError

__all__ = [
    "BaseEstimator",
    "RegressorMixin",
    "ClassifierMixin",
    "ClusterMixin",
    "TransformerMixin",
    "ProfileMixin",
    "NotFittedError",
    "ConvergenceWarning",
]
