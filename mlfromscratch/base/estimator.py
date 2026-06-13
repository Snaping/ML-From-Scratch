"""Base estimator and mixin classes providing a scikit-learn-style API.

This module is deliberately free of any top-level imports from
``mlfromscratch.utils`` so that ``mlfromscratch.base`` and
``mlfromscratch.utils`` can import each other without creating a circular
import. The mixin ``score`` methods import their metric functions lazily.
"""
from __future__ import division
import inspect

import numpy as np

from mlfromscratch.base.exceptions import NotFittedError


def check_is_fitted(estimator, attributes=None):
    """Verify that ``estimator`` has been fitted, raising otherwise.

    Parameters
    ----------
    estimator : object
        Estimator instance to check.
    attributes : str or list of str, optional
        Name(s) of the fitted attribute(s) to look for. If ``None`` the
        estimator is considered fitted when it has at least one attribute
        whose name ends with a trailing underscore (the scikit-learn
        convention for learned attributes).

    Raises
    ------
    NotFittedError
        If the estimator is not fitted yet.
    """
    if attributes is not None:
        if isinstance(attributes, (list, tuple)):
            attrs = list(attributes)
        else:
            attrs = [attributes]
        fitted = all(hasattr(estimator, attr) for attr in attrs)
    else:
        fitted = any(
            v.endswith("_") and not v.startswith("__")
            for v in vars(estimator)
        )

    if not fitted:
        raise NotFittedError(
            "This %s instance is not fitted yet. Call 'fit' with "
            "appropriate arguments before using this estimator."
            % type(estimator).__name__
        )


class BaseEstimator(object):
    """Base class for all estimators in mlfromscratch.

    Provides ``get_params`` / ``set_params`` (by introspecting the subclass
    ``__init__`` signature, following the scikit-learn convention that every
    constructor stores its arguments verbatim on ``self``) and a readable
    ``__repr__``.
    """

    @classmethod
    def _get_param_names(cls):
        """Return the sorted list of constructor parameter names."""
        init = cls.__init__
        if init is object.__init__:
            return []
        signature = inspect.signature(init)
        params = [
            p
            for p in signature.parameters.values()
            if p.name != "self"
            and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)
        ]
        return sorted(p.name for p in params)

    def get_params(self, deep=True):
        """Get parameters for this estimator.

        Parameters
        ----------
        deep : bool, default=True
            If True, also return the parameters of nested estimators
            (objects that themselves expose ``get_params``), prefixed with
            ``<name>__``.
        """
        out = {}
        for key in self._get_param_names():
            value = getattr(self, key, None)
            if deep and hasattr(value, "get_params") and not isinstance(value, type):
                for sub_key, sub_val in value.get_params().items():
                    out[key + "__" + sub_key] = sub_val
            out[key] = value
        return out

    def set_params(self, **params):
        """Set the parameters of this estimator and return ``self``."""
        if not params:
            return self
        valid = self.get_params(deep=True)
        for key, value in params.items():
            if key not in valid:
                raise ValueError(
                    "Invalid parameter %r for estimator %s. Valid parameters "
                    "are: %s." % (key, type(self).__name__, sorted(valid))
                )
            setattr(self, key, value)
        return self

    def __repr__(self):
        params = self.get_params(deep=False)
        items = ", ".join(
            "%s=%r" % (k, v) for k, v in sorted(params.items())
        )
        return "%s(%s)" % (type(self).__name__, items)


class RegressorMixin(object):
    """Mixin adding a default R^2 ``score`` for regressors."""

    _estimator_type = "regressor"

    def score(self, X, y):
        """Return the coefficient of determination R^2 of the prediction."""
        from mlfromscratch.utils.metrics import r2_score

        return r2_score(np.asarray(y, dtype=float),
                        np.asarray(self.predict(X), dtype=float))


class ClassifierMixin(object):
    """Mixin adding a default accuracy ``score`` for classifiers."""

    _estimator_type = "classifier"

    def score(self, X, y):
        """Return the mean accuracy on the given test data and labels."""
        from mlfromscratch.utils.metrics import accuracy_score

        return accuracy_score(np.asarray(y), np.asarray(self.predict(X)))


class ClusterMixin(object):
    """Mixin adding ``fit_predict`` for clustering estimators."""

    _estimator_type = "clusterer"

    def fit_predict(self, X, y=None):
        """Fit the clusterer on ``X`` and return the cluster labels."""
        self.fit(X)
        return self.labels_


class TransformerMixin(object):
    """Mixin adding ``fit_transform`` for transformers."""

    def fit_transform(self, X, y=None, **fit_params):
        """Fit to data, then transform it."""
        if y is None:
            return self.fit(X, **fit_params).transform(X)
        return self.fit(X, y, **fit_params).transform(X)
