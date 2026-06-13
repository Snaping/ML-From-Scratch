"""
mlfromscratch.supervised.classification.random_forest
========================================================

Random Forest classifier built on an ensemble of ClassificationTrees.
"""

from __future__ import division, print_function

import math

import numpy as np
import progressbar

from mlfromscratch.base.estimator import ClassifierMixin
from mlfromscratch.supervised.classification.decision_tree import ClassificationTree
from mlfromscratch.utils import get_random_subsets
from mlfromscratch.utils.misc import bar_widgets
from mlfromscratch.utils.validation import check_is_fitted


class RandomForest(ClassifierMixin):
    """Random Forest classifier.

    Parameters
    ----------
    n_estimators : int, default=100
    max_features : int, optional
        Max features per tree. Defaults to ``sqrt(n_features)``.
    min_samples_split : int, default=2
    min_gain : float, default=0
    max_depth : int, default=inf

    See Also
    --------
    sklearn.ensemble.RandomForestClassifier : Scikit-learn equivalent.
    """

    def __init__(self, n_estimators=100, max_features=None,
                 min_samples_split=2, min_gain=0, max_depth=float("inf")):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.min_samples_split = min_samples_split
        self.min_gain = min_gain
        self.max_depth = max_depth

        self.trees = [
            ClassificationTree(
                min_samples_split=min_samples_split,
                min_impurity=min_gain,
                max_depth=max_depth,
            )
            for _ in range(n_estimators)
        ]

    def fit(self, X, y):
        n_features = X.shape[1]
        if not self.max_features:
            self.max_features = int(math.sqrt(n_features))

        subsets = get_random_subsets(X, y, self.n_estimators)

        for i in range(self.n_estimators):
            X_sub, y_sub = subsets[i]
            idx = np.random.choice(range(n_features), size=self.max_features, replace=True)
            self.trees[i].feature_indices = idx
            self.trees[i].fit(X_sub[:, idx], y_sub)

        self._fitted = True
        return self

    def predict(self, X):
        check_is_fitted(self)
        y_preds = np.empty((X.shape[0], len(self.trees)))
        for i, tree in enumerate(self.trees):
            idx = tree.feature_indices
            y_preds[:, i] = tree.predict(X[:, idx])

        return np.array([
            np.bincount(row.astype("int")).argmax()
            for row in y_preds
        ])
