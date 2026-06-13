"""Random forest classifier built on the new DecisionTreeClassifier.

This intentionally imports the new tree wrapper directly (rather than the
original ``random_forest`` module) to avoid the original module's coupling to
``unsupervised_learning`` / ``PCA`` and to ``progressbar``. The bagging and
majority-vote logic mirrors the original implementation.
"""
from __future__ import division

import math

import numpy as np

from mlfromscratch.base import BaseEstimator, ClassifierMixin, check_is_fitted
from mlfromscratch.utils import get_random_subsets
from .decision_tree import DecisionTreeClassifier


class RandomForestClassifier(BaseEstimator, ClassifierMixin):
    """A random forest classifier.

    A collection of decision trees, each trained on a bootstrap subset of the
    samples and a random subset of the features; predictions are made by
    majority vote.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees in the forest.
    max_features : int or None, default=None
        Number of features to consider per tree. ``None`` uses
        ``sqrt(n_features)``.
    min_samples_split : int, default=2
        Minimum number of samples required to split a node.
    max_depth : int or None, default=None
        Maximum depth of each tree. ``None`` means unlimited.
    min_impurity : float, default=1e-7
        Minimum impurity decrease required to perform a split.
    """

    def __init__(self, n_estimators=100, max_features=None, min_samples_split=2,
                 max_depth=None, min_impurity=1e-7):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.min_impurity = min_impurity

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        n_features = X.shape[1]
        max_features = self.max_features or int(math.sqrt(n_features))

        subsets = get_random_subsets(X, y, self.n_estimators)
        self.trees_ = []
        self.feature_indices_ = []
        for i in range(self.n_estimators):
            X_subset, y_subset = subsets[i]
            idx = np.random.choice(range(n_features), size=max_features, replace=True)
            tree = DecisionTreeClassifier(
                min_samples_split=self.min_samples_split,
                max_depth=self.max_depth,
                min_impurity=self.min_impurity,
            )
            tree.fit(X_subset[:, idx], y_subset)
            self.trees_.append(tree)
            self.feature_indices_.append(idx)
        return self

    def predict(self, X):
        check_is_fitted(self, "trees_")
        X = np.asarray(X)
        y_preds = np.empty((X.shape[0], len(self.trees_)))
        for i, tree in enumerate(self.trees_):
            y_preds[:, i] = tree.predict(X[:, self.feature_indices_[i]])
        return np.array(
            [np.bincount(row.astype("int")).argmax() for row in y_preds]
        )
