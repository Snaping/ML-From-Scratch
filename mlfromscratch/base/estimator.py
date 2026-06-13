"""
mlfromscratch.base.estimator
=============================

Base classes and mixins for all estimators in mlfromscratch.

Design
------
The hierarchy follows scikit-learn's convention:

``BaseEstimator``
    Abstract base class.  Every model must implement ``fit()``.
    Provides ``get_params()``, ``set_params()`` and ``__repr__()``.

``RegressorMixin(BaseEstimator)``
    For supervised regression.  ``predict()`` is abstract;
    ``score()`` returns R-squared.

``ClassifierMixin(BaseEstimator)``
    For supervised classification.  ``predict()`` is abstract;
    ``score()`` returns accuracy.

``ClusterMixin(BaseEstimator)``
    For unsupervised clustering.  ``predict()`` is abstract;
    provides ``fit_predict()`` and shared cluster helpers
    (``_get_cluster_labels``, ``closest_point``).

``TransformerMixin(BaseEstimator)``
    For dimensionality reduction / feature extraction.
    ``transform()`` is abstract; provides ``fit_transform()``.

``ProfileMixin``
    Opt-in cProfile profiling for any estimator method.
"""

from __future__ import division, print_function

import cProfile
import io
import pstats
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np


# ---------------------------------------------------------------------------
# BaseEstimator
# ---------------------------------------------------------------------------

class BaseEstimator(ABC):
    """Base class for all estimators in mlfromscratch.

    Every concrete estimator must implement :meth:`fit`.  This base class
    provides parameter introspection (``get_params`` / ``set_params``) and
    a readable ``__repr__``, following the scikit-learn API convention.

    Notes
    -----
    - All public constructor parameters must be stored as attributes with
      the **exact same name** for ``get_params()`` to work correctly.
    - Private / derived attributes (weights, fitted flags) should start
      with an underscore so they are excluded from ``get_params()``.

    Examples
    --------
    >>> class MyModel(BaseEstimator):
    ...     def __init__(self, alpha=1.0):
    ...         self.alpha = alpha
    ...     def fit(self, X, y=None):
    ...         self._fitted = True
    ...         return self
    >>> m = MyModel(alpha=0.5)
    >>> m.get_params()
    {'alpha': 0.5}
    """

    @abstractmethod
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "BaseEstimator":
        """Fit the model to training data.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Training input.
        y : np.ndarray of shape (n_samples,), optional
            Target values (required for supervised models).

        Returns
        -------
        self
            The fitted estimator (for method chaining).
        """
        raise NotImplementedError

    # ---- Parameter introspection ------------------------------------------

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        """Get estimator parameters.

        Returns all public, non-callable instance attributes that are
        constructor parameters.  Fitted attributes (names ending with ``_``,
        following the scikit-learn convention) are excluded.

        Parameters
        ----------
        deep : bool, default=True
            Ignored. Present for API compatibility with scikit-learn.

        Returns
        -------
        params : dict
            Parameter names mapped to their values.
        """
        return {
            k: v
            for k, v in self.__dict__.items()
            if not k.startswith("_")
            and not k.endswith("_")
            and not callable(v)
        }

    def set_params(self, **params: Any) -> "BaseEstimator":
        """Set estimator parameters.

        Parameters
        ----------
        **params
            Keyword arguments corresponding to parameter names.

        Returns
        -------
        self

        Raises
        ------
        ValueError
            If an unknown parameter name is provided.
        """
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(
                    f"Invalid parameter {key!r} for {self.__class__.__name__}. "
                    f"Valid parameters are: {list(self.get_params().keys())}."
                )
            setattr(self, key, value)
        return self

    # ---- Display ----------------------------------------------------------

    def __repr__(self) -> str:
        params = self.get_params()
        if not params:
            return f"{self.__class__.__name__}()"
        param_str = ", ".join(f"{k}={v!r}" for k, v in sorted(params.items()))
        return f"{self.__class__.__name__}({param_str})"


# ---------------------------------------------------------------------------
# Mixins
# ---------------------------------------------------------------------------

class RegressorMixin(BaseEstimator):
    """Mixin for supervised regression estimators.

    Subclasses must implement :meth:`predict`.
    :meth:`score` returns the coefficient of determination (R-squared).
    """

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict continuous target values.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Input samples.

        Returns
        -------
        y_pred : np.ndarray of shape (n_samples,)
            Predicted target values.
        """
        raise NotImplementedError

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return the coefficient of determination (R-squared).

        R-squared = 1 - SS_res / SS_tot.  Best possible score is 1.0;
        a model that predicts the mean scores 0.0.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Test samples.
        y : np.ndarray of shape (n_samples,)
            True target values.

        Returns
        -------
        score : float
            R-squared score.
        """
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return float(1.0 - ss_res / ss_tot) if ss_tot != 0 else 0.0


class ClassifierMixin(BaseEstimator):
    """Mixin for supervised classification estimators.

    Subclasses must implement :meth:`predict`.
    :meth:`score` returns the fraction of correctly classified samples (accuracy).
    """

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Input samples.

        Returns
        -------
        y_pred : np.ndarray of shape (n_samples,)
            Predicted class labels.
        """
        raise NotImplementedError

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return the mean accuracy on the given test data and labels.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Test samples.
        y : np.ndarray of shape (n_samples,)
            True class labels.

        Returns
        -------
        score : float
            Fraction of correctly classified samples (0.0 to 1.0).
        """
        from mlfromscratch.utils.metrics import accuracy_score
        return float(accuracy_score(y, self.predict(X)))


class ClusterMixin(BaseEstimator):
    """Mixin for unsupervised clustering estimators.

    Subclasses must implement :meth:`predict` (which returns cluster labels).
    Provides ``fit_predict()`` and shared helper methods for cluster
    label assignment and nearest-point lookup that were previously
    duplicated across KMeans, PAM and DBSCAN.
    """

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return cluster labels for each sample.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Input samples.

        Returns
        -------
        labels : np.ndarray of shape (n_samples,)
            Cluster label for each sample.
        """
        raise NotImplementedError

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit the clustering model and return cluster labels.

        Equivalent to calling ``fit(X)`` followed by ``predict(X)``.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Input samples.

        Returns
        -------
        labels : np.ndarray of shape (n_samples,)
            Cluster label for each sample.
        """
        self.fit(X)
        return self.predict(X)

    # ---- Shared cluster helpers -------------------------------------------

    @staticmethod
    def _get_cluster_labels(clusters: list, n_samples: int) -> np.ndarray:
        """Convert a list of index-lists to a flat label array.

        This replaces the nearly identical implementations in:

        - ``KMeans.predict()`` (lines 62-69)
        - ``PAM.predict()`` (lines 69-77)
        - ``DBSCAN.predict()`` (lines 57-66)

        Parameters
        ----------
        clusters : list of list of int
            ``clusters[i]`` contains the sample indices belonging to cluster *i*.
        n_samples : int
            Total number of samples.

        Returns
        -------
        labels : np.ndarray of shape (n_samples,)
            Cluster label for each sample.
        """
        labels = np.zeros(n_samples, dtype=np.int64)
        for cluster_idx, member_indices in enumerate(clusters):
            for sample_idx in member_indices:
                labels[sample_idx] = cluster_idx
        return labels

    @staticmethod
    def closest_point(sample: np.ndarray, points: np.ndarray) -> int:
        """Return the index of the point in *points* closest to *sample*.

        Uses Euclidean distance.  Replaces the nearly identical
        ``_closest_centroid`` in KMeans and ``_closest_medoid`` in PAM.

        Parameters
        ----------
        sample : np.ndarray of shape (n_features,)
            Query point.
        points : np.ndarray of shape (n_points, n_features)
            Candidate points.

        Returns
        -------
        closest_idx : int
            Index of the closest point.
        """
        # Vectorised distance — faster than the original Python loop.
        diffs = points - sample
        dists = np.sqrt(np.sum(diffs ** 2, axis=1))
        return int(np.argmin(dists))


class TransformerMixin(BaseEstimator):
    """Mixin for dimensionality-reduction and feature-extraction estimators.

    Subclasses must implement :meth:`transform`.
    :meth:`fit_transform` fits then transforms in one step.
    """

    @abstractmethod
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply the transformation to *X*.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Input samples.

        Returns
        -------
        X_transformed : np.ndarray
            Transformed samples.
        """
        raise NotImplementedError

    def fit_transform(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        """Fit and transform in one step.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Input samples.
        y : ignored

        Returns
        -------
        X_transformed : np.ndarray
            Transformed samples.
        """
        self.fit(X, y)
        return self.transform(X)


class ProfileMixin:
    """Opt-in cProfile profiling for any estimator method.

    When ``_profile`` is set to ``True`` on an estimator instance,
    calling :meth:`_maybe_profile` wraps any method invocation with
    cProfile and prints the top-30 cumulative-time entries.

    Usage
    -----
    >>> model = LinearRegression(_profile=True)
    >>> model.fit(X, y)          # prints cProfile report
    >>> print(model._profile_report_)
    """

    def _maybe_profile(self, fn, *args, **kwargs):
        """Run *fn* under cProfile if ``self._profile`` is True.

        Parameters
        ----------
        fn : callable
            The method to profile.
        *args, **kwargs
            Arguments forwarded to *fn*.

        Returns
        -------
        result
            Return value of *fn*.
        """
        if not getattr(self, "_profile", False):
            return fn(*args, **kwargs)

        profiler = cProfile.Profile()
        profiler.enable()
        result = fn(*args, **kwargs)
        profiler.disable()

        stream = io.StringIO()
        ps = pstats.Stats(profiler, stream=stream)
        ps.sort_stats("cumulative")
        ps.print_stats(30)
        self._profile_report_ = stream.getvalue()
        print(self._profile_report_)
        return result
