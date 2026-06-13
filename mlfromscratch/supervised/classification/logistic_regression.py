"""
mlfromscratch.supervised.classification.logistic_regression
==============================================================

Logistic Regression classifier using sigmoid activation and gradient descent.
"""

from __future__ import division, print_function

import math

import numpy as np

from mlfromscratch.base.estimator import ClassifierMixin
from mlfromscratch.deep_learning.activation_functions import Sigmoid
from mlfromscratch.utils.validation import check_array, check_X_y, check_is_fitted
from mlfromscratch.utils.weights import uniform_init
from mlfromscratch.utils.data_manipulation import make_diagonal


class LogisticRegression(ClassifierMixin):
    """Logistic Regression classifier.

    A linear model for classification using the sigmoid function.

    Parameters
    ----------
    learning_rate : float, default=0.1
        Step size for gradient descent weight updates.
    n_iterations : int, default=4000
        Maximum number of training iterations.
    gradient_descent : bool, default=True
        If ``False``, use Newton's method for optimisation.

    Attributes
    ----------
    w_ : np.ndarray of shape (n_features,)
        Fitted weight vector.

    Examples
    --------
    >>> clf = LogisticRegression(n_iterations=1000)
    >>> clf.fit(X_train, y_train)
    >>> clf.predict(X_test)

    See Also
    --------
    sklearn.linear_model.LogisticRegression : Scikit-learn equivalent.
    """

    def __init__(self, learning_rate: float = 0.1, n_iterations: int = 4000,
                 gradient_descent: bool = True):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.gradient_descent = gradient_descent
        self._sigmoid = Sigmoid()

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        """Fit the logistic regression model.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        y : np.ndarray of shape (n_samples,)

        Returns
        -------
        self
        """
        X, y = check_X_y(X, y)
        n_features = X.shape[1]
        self.w_ = uniform_init(n_features)

        for _ in range(self.n_iterations):
            y_pred = self._sigmoid(X.dot(self.w_))
            if self.gradient_descent:
                self.w_ -= self.learning_rate * -(y - y_pred).dot(X)
            else:
                diag_gradient = make_diagonal(
                    self._sigmoid.gradient(X.dot(self.w_))
                )
                self.w_ = np.linalg.pinv(
                    X.T.dot(diag_gradient).dot(X)
                ).dot(X.T).dot(
                    diag_gradient.dot(X).dot(self.w_) + y - y_pred
                )

        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        y_pred : np.ndarray of shape (n_samples,)
        """
        check_is_fitted(self)
        X = check_array(X)
        return np.round(self._sigmoid(X.dot(self.w_))).astype(int)
