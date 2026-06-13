"""
mlfromscratch.supervised.classification.xgboost
===================================================

XGBoost classifier using gradient-boosted decision trees with
second-order Taylor expansion.
"""

from __future__ import division, print_function

import numpy as np

from mlfromscratch.base.estimator import ClassifierMixin
from mlfromscratch.deep_learning.activation_functions import Sigmoid, Softmax
from mlfromscratch.supervised.classification.decision_tree import XGBoostRegressionTree
from mlfromscratch.utils import to_categorical
from mlfromscratch.utils.validation import check_is_fitted


class LogisticLoss:
    """Logistic loss for XGBoost binary/multi-class classification."""

    def __init__(self):
        self._sigmoid = Sigmoid()
        self.log_func = self._sigmoid
        self.log_grad = self._sigmoid.gradient

    def loss(self, y, y_pred):
        y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
        p = self.log_func(y_pred)
        return y * np.log(p) + (1 - y) * np.log(1 - p)

    def gradient(self, y, y_pred):
        p = self.log_func(y_pred)
        return -(y - p)

    def hess(self, y, y_pred):
        p = self.log_func(y_pred)
        return p * (1 - p)


class XGBoost(ClassifierMixin):
    """XGBoost classifier.

    Parameters
    ----------
    n_estimators : int, default=200
    learning_rate : float, default=0.001
    min_samples_split : int, default=2
    min_impurity : float, default=1e-7
    max_depth : int, default=2

    See Also
    --------
    sklearn.ensemble.GradientBoostingClassifier : Scikit-learn equivalent.
    """

    def __init__(self, n_estimators=200, learning_rate=0.001,
                 min_samples_split=2, min_impurity=1e-7, max_depth=2):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.min_samples_split = min_samples_split
        self.min_impurity = min_impurity
        self.max_depth = max_depth

        self.loss = LogisticLoss()
        self.trees = [
            XGBoostRegressionTree(
                min_samples_split=min_samples_split,
                min_impurity=min_impurity,
                max_depth=max_depth,
                loss=self.loss,
            )
            for _ in range(n_estimators)
        ]

    def fit(self, X, y):
        y = to_categorical(y)
        y_pred = np.zeros(np.shape(y))
        for i in range(self.n_estimators):
            y_and_pred = np.concatenate((y, y_pred), axis=1)
            self.trees[i].fit(X, y_and_pred)
            update_pred = self.trees[i].predict(X)
            y_pred -= np.multiply(self.learning_rate, update_pred)
        self._fitted = True
        return self

    def predict(self, X):
        check_is_fitted(self)
        y_pred = None
        for tree in self.trees:
            update_pred = tree.predict(X)
            y_pred = np.zeros_like(update_pred) if y_pred is None else y_pred
            y_pred -= np.multiply(self.learning_rate, update_pred)

        # Use canonical Softmax instead of inline softmax
        softmax = Softmax()
        y_pred = np.argmax(softmax(y_pred), axis=1)
        return y_pred
