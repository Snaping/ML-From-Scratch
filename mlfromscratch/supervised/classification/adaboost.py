"""
mlfromscratch.supervised.classification.adaboost
====================================================

AdaBoost classifier using decision stumps as weak learners.
"""

from __future__ import division, print_function

import math

import numpy as np

from mlfromscratch.base.estimator import ClassifierMixin
from mlfromscratch.utils.validation import check_is_fitted


class DecisionStump:
    """One-level decision tree (stump) used as weak learner."""

    def __init__(self):
        self.polarity = 1
        self.feature_index = None
        self.threshold = None
        self.alpha = None


class Adaboost(ClassifierMixin):
    """AdaBoost classifier with decision stump weak learners.

    Parameters
    ----------
    n_estimators : int, default=5
        Number of weak classifiers.  Alias: ``n_clf``.

    See Also
    --------
    sklearn.ensemble.AdaBoostClassifier : Scikit-learn equivalent.
    """

    def __init__(self, n_estimators=None, n_clf=None):
        if n_estimators is not None:
            self.n_estimators = n_estimators
        elif n_clf is not None:
            self.n_estimators = n_clf  # backward compat
        else:
            self.n_estimators = 5
        # Keep n_clf as alias
        self.n_clf = self.n_estimators

    def fit(self, X, y):
        n_samples, n_features = X.shape
        w = np.full(n_samples, 1.0 / n_samples)

        self.clfs_ = []
        for _ in range(self.n_estimators):
            clf = DecisionStump()
            min_error = float("inf")

            for feature_i in range(n_features):
                feature_values = np.expand_dims(X[:, feature_i], axis=1)
                for threshold in np.unique(feature_values):
                    p = 1
                    prediction = np.ones(np.shape(y))
                    prediction[X[:, feature_i] < threshold] = -1
                    error = sum(w[y != prediction])
                    if error > 0.5:
                        error = 1 - error
                        p = -1
                    if error < min_error:
                        clf.polarity = p
                        clf.threshold = threshold
                        clf.feature_index = feature_i
                        min_error = error

            clf.alpha = 0.5 * math.log((1.0 - min_error) / (min_error + 1e-10))
            predictions = np.ones(np.shape(y))
            negative_idx = (
                clf.polarity * X[:, clf.feature_index]
                < clf.polarity * clf.threshold
            )
            predictions[negative_idx] = -1
            w *= np.exp(-clf.alpha * y * predictions)
            w /= np.sum(w)
            self.clfs_.append(clf)

        self._fitted = True
        return self

    def predict(self, X):
        check_is_fitted(self)
        n_samples = X.shape[0]
        y_pred = np.zeros((n_samples, 1))
        for clf in self.clfs_:
            predictions = np.ones((n_samples, 1))
            negative_idx = (
                clf.polarity * X[:, clf.feature_index]
                < clf.polarity * clf.threshold
            )
            predictions[negative_idx] = -1
            y_pred += clf.alpha * predictions
        return np.sign(y_pred).flatten()
