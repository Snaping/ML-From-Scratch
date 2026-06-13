"""Gaussian Naive Bayes classifier."""
from __future__ import division

import math

import numpy as np

from mlfromscratch.base import BaseEstimator, ClassifierMixin, check_is_fitted


class GaussianNB(BaseEstimator, ClassifierMixin):
    """Gaussian Naive Bayes classifier.

    Assumes feature values are conditionally independent given the class and
    that each feature follows a Gaussian distribution within each class.
    Ports the original mlfromscratch implementation behind a ``BaseEstimator``
    API (``fit`` returns ``self``; ``predict`` returns a numpy array).

    Attributes
    ----------
    classes_ : ndarray
        Sorted unique class labels seen during fit.
    parameters_ : list
        Per-class list of ``{"mean", "var"}`` dicts, one per feature.
    """

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=float)
        self.y_ = np.asarray(y)
        self.classes_ = np.unique(self.y_)
        self.parameters_ = []
        for i, c in enumerate(self.classes_):
            X_where_c = self.X_[np.where(self.y_ == c)]
            self.parameters_.append([])
            for col in X_where_c.T:
                self.parameters_[i].append({"mean": col.mean(), "var": col.var()})
        return self

    def _calculate_likelihood(self, mean, var, x):
        """Gaussian likelihood of ``x`` given ``mean`` and ``var``."""
        eps = 1e-4  # avoid division by zero
        coeff = 1.0 / math.sqrt(2.0 * math.pi * var + eps)
        exponent = math.exp(-(math.pow(x - mean, 2) / (2 * var + eps)))
        return coeff * exponent

    def _calculate_prior(self, c):
        """Prior probability of class ``c`` (its frequency in the data)."""
        return np.mean(self.y_ == c)

    def _classify(self, sample):
        posteriors = []
        for i, c in enumerate(self.classes_):
            posterior = self._calculate_prior(c)
            for feature_value, params in zip(sample, self.parameters_[i]):
                posterior *= self._calculate_likelihood(
                    params["mean"], params["var"], feature_value
                )
            posteriors.append(posterior)
        return self.classes_[np.argmax(posteriors)]

    def predict(self, X):
        check_is_fitted(self, "parameters_")
        X = np.asarray(X, dtype=float)
        return np.array([self._classify(sample) for sample in X])
