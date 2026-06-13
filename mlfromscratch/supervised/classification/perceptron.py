"""
mlfromscratch.supervised.classification.perceptron
=====================================================

Single-layer Perceptron classifier.
"""

from __future__ import division, print_function

import math

import numpy as np

from mlfromscratch.base.estimator import ClassifierMixin
from mlfromscratch.deep_learning.activation_functions import Sigmoid
from mlfromscratch.deep_learning.loss_functions import SquareLoss
from mlfromscratch.utils.validation import check_array, check_X_y, check_is_fitted
from mlfromscratch.utils.weights import uniform_init


class Perceptron(ClassifierMixin):
    """The Perceptron — single-layer neural network classifier.

    Parameters
    ----------
    n_iterations : int, default=20000
        Number of training iterations.
    activation_function : class, default=Sigmoid
        Activation function class (from ``deep_learning.activation_functions``).
    loss : class, default=SquareLoss
        Loss function class (from ``deep_learning.loss_functions``).
    learning_rate : float, default=0.01
        Step size for weight updates.

    Attributes
    ----------
    W_ : np.ndarray of shape (n_features, n_outputs)
    w0_ : np.ndarray of shape (1, n_outputs)
    """

    def __init__(self, n_iterations=20000, activation_function=Sigmoid,
                 loss=SquareLoss, learning_rate=0.01):
        self.n_iterations = n_iterations
        self.learning_rate = learning_rate
        self._loss = loss()
        self._activation_func = activation_function()

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Perceptron":
        """Fit the perceptron.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        y : np.ndarray of shape (n_samples, n_outputs)

        Returns
        -------
        self
        """
        X, y = check_X_y(X, y, y_2d=True)
        n_samples, n_features = X.shape
        _, n_outputs = y.shape

        self.W_ = uniform_init(n_features, n_outputs)
        self.w0_ = np.zeros((1, n_outputs))

        for _ in range(self.n_iterations):
            linear_output = X.dot(self.W_) + self.w0_
            y_pred = self._activation_func(linear_output)
            error_gradient = (
                self._loss.gradient(y, y_pred)
                * self._activation_func.gradient(linear_output)
            )
            grad_wrt_w = X.T.dot(error_gradient)
            grad_wrt_w0 = np.sum(error_gradient, axis=0, keepdims=True)
            self.W_ -= self.learning_rate * grad_wrt_w
            self.w0_ -= self.learning_rate * grad_wrt_w0

        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self)
        X = check_array(X)
        return self._activation_func(X.dot(self.W_) + self.w0_)
