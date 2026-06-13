"""Decision tree classifier and regressor (self-contained).

The tree-building algorithm is ported verbatim from the original
``mlfromscratch.supervised_learning.decision_tree`` (information-gain splits
for classification, variance-reduction splits for regression). It is kept
self-contained here so the new ``supervised`` package depends only on ``base``
+ ``utils``. The only behavioural change versus the original is a
numpy-2.x-safe feature split: the original ``divide_on_feature`` returned
``np.array([X_1, X_2])``, which raises on modern numpy when the two halves
have different lengths (a ragged array); here the split simply returns the two
sub-arrays directly.
"""
from __future__ import division

import numpy as np

from mlfromscratch.base import (
    BaseEstimator,
    ClassifierMixin,
    RegressorMixin,
    check_is_fitted,
)
from mlfromscratch.utils import calculate_entropy, calculate_variance

_INF = float("inf")


def _divide_on_feature(X, feature_i, threshold):
    """Split rows of ``X`` on ``feature_i`` against ``threshold``.

    Numeric thresholds use ``>=``; non-numeric thresholds use ``==``. Returns
    the two sub-arrays as a tuple (numpy-2.x-safe; no ragged array).
    """
    if isinstance(threshold, (int, float, np.integer, np.floating)):
        mask = X[:, feature_i] >= threshold
    else:
        mask = X[:, feature_i] == threshold
    return X[mask], X[~mask]


class _DecisionNode(object):
    """A node (decision or leaf) in the tree."""

    def __init__(self, feature_i=None, threshold=None, value=None,
                 true_branch=None, false_branch=None):
        self.feature_i = feature_i
        self.threshold = threshold
        self.value = value
        self.true_branch = true_branch
        self.false_branch = false_branch


class _DecisionTree(object):
    """Base tree builder shared by classification and regression trees."""

    def __init__(self, min_samples_split=2, min_impurity=1e-7, max_depth=_INF):
        self.root = None
        self.min_samples_split = min_samples_split
        self.min_impurity = min_impurity
        self.max_depth = max_depth
        self._impurity_calculation = None
        self._leaf_value_calculation = None

    def fit(self, X, y):
        self.root = self._build_tree(X, y)
        return self

    def _build_tree(self, X, y, current_depth=0):
        largest_impurity = 0
        best_criteria = None
        best_sets = None

        if len(np.shape(y)) == 1:
            y = np.expand_dims(y, axis=1)

        Xy = np.concatenate((X, y), axis=1)
        n_samples, n_features = np.shape(X)

        if n_samples >= self.min_samples_split and current_depth <= self.max_depth:
            for feature_i in range(n_features):
                feature_values = np.expand_dims(X[:, feature_i], axis=1)
                unique_values = np.unique(feature_values)

                for threshold in unique_values:
                    Xy1, Xy2 = _divide_on_feature(Xy, feature_i, threshold)

                    if len(Xy1) > 0 and len(Xy2) > 0:
                        y1 = Xy1[:, n_features:]
                        y2 = Xy2[:, n_features:]

                        impurity = self._impurity_calculation(y, y1, y2)

                        if impurity > largest_impurity:
                            largest_impurity = impurity
                            best_criteria = {
                                "feature_i": feature_i,
                                "threshold": threshold,
                            }
                            best_sets = {
                                "leftX": Xy1[:, :n_features],
                                "lefty": Xy1[:, n_features:],
                                "rightX": Xy2[:, :n_features],
                                "righty": Xy2[:, n_features:],
                            }

        if largest_impurity > self.min_impurity:
            true_branch = self._build_tree(
                best_sets["leftX"], best_sets["lefty"], current_depth + 1
            )
            false_branch = self._build_tree(
                best_sets["rightX"], best_sets["righty"], current_depth + 1
            )
            return _DecisionNode(
                feature_i=best_criteria["feature_i"],
                threshold=best_criteria["threshold"],
                true_branch=true_branch,
                false_branch=false_branch,
            )

        leaf_value = self._leaf_value_calculation(y)
        return _DecisionNode(value=leaf_value)

    def predict_value(self, x, tree=None):
        if tree is None:
            tree = self.root

        if tree.value is not None:
            return tree.value

        feature_value = x[tree.feature_i]
        branch = tree.false_branch
        if isinstance(feature_value, (int, float, np.integer, np.floating)):
            if feature_value >= tree.threshold:
                branch = tree.true_branch
        elif feature_value == tree.threshold:
            branch = tree.true_branch
        return self.predict_value(x, branch)

    def predict(self, X):
        return [self.predict_value(sample) for sample in X]


class _ClassificationTree(_DecisionTree):
    """Tree using information gain and majority-vote leaves."""

    def _calculate_information_gain(self, y, y1, y2):
        p = len(y1) / len(y)
        entropy = calculate_entropy(y)
        return entropy - p * calculate_entropy(y1) - (1 - p) * calculate_entropy(y2)

    def _majority_vote(self, y):
        most_common = None
        max_count = 0
        for label in np.unique(y):
            count = len(y[y == label])
            if count > max_count:
                most_common = label
                max_count = count
        return most_common

    def fit(self, X, y):
        self._impurity_calculation = self._calculate_information_gain
        self._leaf_value_calculation = self._majority_vote
        return super(_ClassificationTree, self).fit(X, y)


class _RegressionTree(_DecisionTree):
    """Tree using variance reduction and mean-value leaves."""

    def _calculate_variance_reduction(self, y, y1, y2):
        var_tot = calculate_variance(y)
        var_1 = calculate_variance(y1)
        var_2 = calculate_variance(y2)
        frac_1 = len(y1) / len(y)
        frac_2 = len(y2) / len(y)
        variance_reduction = var_tot - (frac_1 * var_1 + frac_2 * var_2)
        return sum(variance_reduction)

    def _mean_of_y(self, y):
        value = np.mean(y, axis=0)
        return value if len(value) > 1 else value[0]

    def fit(self, X, y):
        self._impurity_calculation = self._calculate_variance_reduction
        self._leaf_value_calculation = self._mean_of_y
        return super(_RegressionTree, self).fit(X, y)


class DecisionTreeClassifier(BaseEstimator, ClassifierMixin):
    """A decision tree classifier (CART-style, information-gain splits).

    Parameters
    ----------
    min_samples_split : int, default=2
        Minimum number of samples required to split an internal node.
    max_depth : int or None, default=None
        Maximum depth of the tree. ``None`` means unlimited.
    min_impurity : float, default=1e-7
        Minimum impurity decrease required to perform a split.
    """

    def __init__(self, min_samples_split=2, max_depth=None, min_impurity=1e-7):
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.min_impurity = min_impurity

    def fit(self, X, y):
        max_depth = _INF if self.max_depth is None else self.max_depth
        self._tree = _ClassificationTree(
            min_samples_split=self.min_samples_split,
            min_impurity=self.min_impurity,
            max_depth=max_depth,
        )
        self._tree.fit(np.asarray(X), np.asarray(y))
        self.fitted_ = True
        return self

    def predict(self, X):
        check_is_fitted(self, "fitted_")
        return np.array(self._tree.predict(np.asarray(X)))


class DecisionTreeRegressor(BaseEstimator, RegressorMixin):
    """A decision tree regressor (CART-style, variance-reduction splits).

    Parameters
    ----------
    min_samples_split : int, default=2
        Minimum number of samples required to split an internal node.
    max_depth : int or None, default=None
        Maximum depth of the tree. ``None`` means unlimited.
    min_impurity : float, default=1e-7
        Minimum variance reduction required to perform a split.
    """

    def __init__(self, min_samples_split=2, max_depth=None, min_impurity=1e-7):
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.min_impurity = min_impurity

    def fit(self, X, y):
        max_depth = _INF if self.max_depth is None else self.max_depth
        self._tree = _RegressionTree(
            min_samples_split=self.min_samples_split,
            min_impurity=self.min_impurity,
            max_depth=max_depth,
        )
        self._tree.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float))
        self.fitted_ = True
        return self

    def predict(self, X):
        check_is_fitted(self, "fitted_")
        return np.array(self._tree.predict(np.asarray(X, dtype=float)))
