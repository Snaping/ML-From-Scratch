"""
mlfromscratch.supervised.classification.decision_tree
========================================================

Decision tree hierarchy: ``DecisionTree`` (base), ``ClassificationTree``,
``RegressionTree``, and ``XGBoostRegressionTree``.
"""

from __future__ import division, print_function

import numpy as np

from mlfromscratch.base.estimator import ClassifierMixin, RegressorMixin
from mlfromscratch.utils import (
    calculate_entropy,
    calculate_variance,
    divide_on_feature,
)
from mlfromscratch.utils.validation import check_is_fitted


# ---------------------------------------------------------------------------
# Tree node
# ---------------------------------------------------------------------------

class DecisionNode:
    """Represents a decision node or leaf in a decision tree."""

    def __init__(self, feature_i=None, threshold=None, value=None,
                 true_branch=None, false_branch=None):
        self.feature_i = feature_i
        self.threshold = threshold
        self.value = value
        self.true_branch = true_branch
        self.false_branch = false_branch


# ---------------------------------------------------------------------------
# Base DecisionTree
# ---------------------------------------------------------------------------

class DecisionTree:
    """Base decision tree (not used directly).

    Parameters
    ----------
    min_samples_split : int, default=2
    min_impurity : float, default=1e-7
    max_depth : int, default=inf
    loss : callable, optional
    """

    def __init__(self, min_samples_split=2, min_impurity=1e-7,
                 max_depth=float("inf"), loss=None):
        self.min_samples_split = min_samples_split
        self.min_impurity = min_impurity
        self.max_depth = max_depth
        self.loss = loss
        self.root = None
        self._impurity_calculation = None
        self._leaf_value_calculation = None
        self.one_dim = None

    def fit(self, X, y, loss=None):
        self.one_dim = len(np.shape(y)) == 1
        self.root = self._build_tree(X, y)
        self.loss = None
        self._fitted = True
        return self

    def _build_tree(self, X, y, current_depth=0):
        largest_impurity = 0
        best_criteria = None
        best_sets = None

        if len(np.shape(y)) == 1:
            y = np.expand_dims(y, axis=1)

        Xy = np.concatenate((X, y), axis=1)
        n_samples, n_features = X.shape

        if n_samples >= self.min_samples_split and current_depth <= self.max_depth:
            for feature_i in range(n_features):
                feature_values = np.expand_dims(X[:, feature_i], axis=1)
                unique_values = np.unique(feature_values)
                for threshold in unique_values:
                    Xy1, Xy2 = divide_on_feature(Xy, feature_i, threshold)
                    if len(Xy1) > 0 and len(Xy2) > 0:
                        y1 = Xy1[:, n_features:]
                        y2 = Xy2[:, n_features:]
                        impurity = self._impurity_calculation(y, y1, y2)
                        if impurity > largest_impurity:
                            largest_impurity = impurity
                            best_criteria = {"feature_i": feature_i, "threshold": threshold}
                            best_sets = {
                                "leftX": Xy1[:, :n_features],
                                "lefty": Xy1[:, n_features:],
                                "rightX": Xy2[:, :n_features],
                                "righty": Xy2[:, n_features:],
                            }

        if largest_impurity > self.min_impurity:
            true_branch = self._build_tree(best_sets["leftX"], best_sets["lefty"], current_depth + 1)
            false_branch = self._build_tree(best_sets["rightX"], best_sets["righty"], current_depth + 1)
            return DecisionNode(
                feature_i=best_criteria["feature_i"],
                threshold=best_criteria["threshold"],
                true_branch=true_branch,
                false_branch=false_branch,
            )

        leaf_value = self._leaf_value_calculation(y)
        return DecisionNode(value=leaf_value)

    def predict_value(self, x, tree=None):
        if tree is None:
            tree = self.root
        if tree.value is not None:
            return tree.value
        feature_value = x[tree.feature_i]
        branch = tree.false_branch
        if isinstance(feature_value, (int, float)):
            if feature_value >= tree.threshold:
                branch = tree.true_branch
        elif feature_value == tree.threshold:
            branch = tree.true_branch
        return self.predict_value(x, branch)

    def predict(self, X):
        check_is_fitted(self)
        return [self.predict_value(sample) for sample in X]

    def print_tree(self, tree=None, indent=" "):
        if not tree:
            tree = self.root
        if tree.value is not None:
            print(tree.value)
        else:
            print(f"{tree.feature_i}:{tree.threshold}? ")
            print(f"{indent}T->", end="")
            self.print_tree(tree.true_branch, indent + indent)
            print(f"{indent}F->", end="")
            self.print_tree(tree.false_branch, indent + indent)


# ---------------------------------------------------------------------------
# ClassificationTree
# ---------------------------------------------------------------------------

class ClassificationTree(DecisionTree, ClassifierMixin):
    """Decision tree classifier using information gain.

    Parameters
    ----------
    min_samples_split : int, default=2
    min_impurity : float, default=1e-7
    max_depth : int, default=inf

    See Also
    --------
    sklearn.tree.DecisionTreeClassifier : Scikit-learn equivalent.
    """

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
        DecisionTree.fit(self, X, y)
        return self


# ---------------------------------------------------------------------------
# RegressionTree
# ---------------------------------------------------------------------------

class RegressionTree(DecisionTree, RegressorMixin):
    """Decision tree regressor using variance reduction."""

    def _calculate_variance_reduction(self, y, y1, y2):
        var_tot = calculate_variance(y)
        var_1 = calculate_variance(y1)
        var_2 = calculate_variance(y2)
        frac_1 = len(y1) / len(y)
        frac_2 = len(y2) / len(y)
        return sum(var_tot - (frac_1 * var_1 + frac_2 * var_2))

    def _mean_of_y(self, y):
        value = np.mean(y, axis=0)
        return value if len(value) > 1 else value[0]

    def fit(self, X, y):
        self._impurity_calculation = self._calculate_variance_reduction
        self._leaf_value_calculation = self._mean_of_y
        DecisionTree.fit(self, X, y)
        return self


# ---------------------------------------------------------------------------
# XGBoostRegressionTree
# ---------------------------------------------------------------------------

class XGBoostRegressionTree(DecisionTree):
    """Regression tree for XGBoost (Taylor-expansion gain)."""

    def _split(self, y):
        col = int(np.shape(y)[1] / 2)
        return y[:, :col], y[:, col:]

    def _gain(self, y, y_pred):
        nominator = np.power((y * self.loss.gradient(y, y_pred)).sum(), 2)
        denominator = self.loss.hess(y, y_pred).sum()
        return 0.5 * (nominator / denominator)

    def _gain_by_taylor(self, y, y1, y2):
        y, y_pred = self._split(y)
        y1, y1_pred = self._split(y1)
        y2, y2_pred = self._split(y2)
        return self._gain(y1, y1_pred) + self._gain(y2, y2_pred) - self._gain(y, y_pred)

    def _approximate_update(self, y):
        y, y_pred = self._split(y)
        gradient = np.sum(y * self.loss.gradient(y, y_pred), axis=0)
        hessian = np.sum(self.loss.hess(y, y_pred), axis=0)
        return gradient / hessian

    def fit(self, X, y):
        self._impurity_calculation = self._gain_by_taylor
        self._leaf_value_calculation = self._approximate_update
        DecisionTree.fit(self, X, y)
        return self
