"""
mlfromscratch.supervised.classification.naive_bayes
======================================================

Gaussian Naive Bayes classifier.
"""

from __future__ import division, print_function

import math

import numpy as np

from mlfromscratch.base.estimator import ClassifierMixin
from mlfromscratch.utils.validation import check_is_fitted


class NaiveBayes(ClassifierMixin):
    """Gaussian Naive Bayes classifier.

    Uses Bayes' rule with the naive assumption that features are
    conditionally independent given the class label.

    Parameters
    ----------
    (none — hyperparameter-free)

    Attributes
    ----------
    classes_ : np.ndarray
        Unique class labels seen during fitting.

    See Also
    --------
    sklearn.naive_bayes.GaussianNB : Scikit-learn equivalent.
    """

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self._parameters = []
        for c in self.classes_:
            X_c = X[y == c]
            params = [{"mean": col.mean(), "var": col.var()} for col in X_c.T]
            self._parameters.append(params)
        self._fitted = True
        return self

    def _calculate_likelihood(self, mean, var, x):
        eps = 1e-4
        coeff = 1.0 / math.sqrt(2.0 * math.pi * var + eps)
        exponent = math.exp(-(math.pow(x - mean, 2) / (2 * var + eps)))
        return coeff * exponent

    def _calculate_prior(self, c):
        return float(np.mean(self._y_train == c))

    def _classify(self, sample):
        posteriors = []
        for i, c in enumerate(self.classes_):
            posterior = self._calculate_prior(c)
            for feature_value, params in zip(sample, self._parameters[i]):
                posterior *= self._calculate_likelihood(
                    params["mean"], params["var"], feature_value
                )
            posteriors.append(posterior)
        return self.classes_[np.argmax(posteriors)]

    def predict(self, X):
        check_is_fitted(self)
        return np.array([self._classify(sample) for sample in X])

    def fit(self, X, y):
        self._y_train = y
        self.classes_ = np.unique(y)
        self._parameters = []
        for c in self.classes_:
            X_c = X[y == c]
            params = [{"mean": col.mean(), "var": col.var()} for col in X_c.T]
            self._parameters.append(params)
        self._fitted = True
        return self
