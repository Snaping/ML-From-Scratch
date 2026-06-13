"""
mlfromscratch.supervised.classification.gradient_boosting
============================================================

Gradient Boosting classifier and regressor using regression trees.
"""

from __future__ import division, print_function

import numpy as np

from mlfromscratch.base.estimator import ClassifierMixin, RegressorMixin
from mlfromscratch.deep_learning.activation_functions import Softmax
from mlfromscratch.deep_learning.loss_functions import CrossEntropy, SquareLoss
from mlfromscratch.supervised.classification.decision_tree import RegressionTree
from mlfromscratch.utils import to_categorical
from mlfromscratch.utils.validation import check_is_fitted


class GradientBoosting:
    """Base gradient boosting using regression trees.

    Parameters
    ----------
    n_estimators : int
    learning_rate : float
    min_samples_split : int
    min_impurity : float
    max_depth : int
    regression : bool
    """

    def __init__(self, n_estimators=200, learning_rate=0.5,
                 min_samples_split=2, min_impurity=1e-7,
                 max_depth=4, regression=False):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.min_samples_split = min_samples_split
        self.min_impurity = min_impurity
        self.max_depth = max_depth
        self.regression = regression

        self.loss = SquareLoss() if regression else CrossEntropy()
        self.trees = [
            RegressionTree(
                min_samples_split=min_samples_split,
                min_impurity=min_impurity,
                max_depth=max_depth,
            )
            for _ in range(n_estimators)
        ]

    def fit(self, X, y):
        y_pred = np.full(np.shape(y), np.mean(y, axis=0))
        for i in range(self.n_estimators):
            gradient = self.loss.gradient(y, y_pred)
            self.trees[i].fit(X, gradient)
            update = self.trees[i].predict(X)
            y_pred -= np.multiply(self.learning_rate, update)
        self._fitted = True
        return self

    def predict(self, X):
        check_is_fitted(self)
        y_pred = None
        for tree in self.trees:
            update = np.multiply(self.learning_rate, tree.predict(X))
            y_pred = -update if y_pred is None else y_pred - update

        if not self.regression:
            # Use canonical Softmax instead of inline softmax
            softmax = Softmax()
            y_pred = np.argmax(softmax(y_pred), axis=1)
        return y_pred


class GradientBoostingClassifier(GradientBoosting, ClassifierMixin):
    """Gradient Boosting classifier.

    Parameters
    ----------
    n_estimators : int, default=200
    learning_rate : float, default=0.5
    min_samples_split : int, default=2
    min_info_gain : float, default=1e-7
    max_depth : int, default=2

    See Also
    --------
    sklearn.ensemble.GradientBoostingClassifier : Scikit-learn equivalent.
    """

    def __init__(self, n_estimators=200, learning_rate=0.5,
                 min_samples_split=2, min_info_gain=1e-7, max_depth=2):
        super().__init__(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            min_samples_split=min_samples_split,
            min_impurity=min_info_gain,
            max_depth=max_depth,
            regression=False,
        )

    def fit(self, X, y):
        y = to_categorical(y)
        GradientBoosting.fit(self, X, y)
        return self


class GradientBoostingRegressor(GradientBoosting, RegressorMixin):
    """Gradient Boosting regressor.

    Parameters
    ----------
    n_estimators : int, default=200
    learning_rate : float, default=0.5
    min_samples_split : int, default=2
    min_var_red : float, default=1e-7
    max_depth : int, default=4
    """

    def __init__(self, n_estimators=200, learning_rate=0.5,
                 min_samples_split=2, min_var_red=1e-7, max_depth=4):
        super().__init__(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            min_samples_split=min_samples_split,
            min_impurity=min_var_red,
            max_depth=max_depth,
            regression=True,
        )
