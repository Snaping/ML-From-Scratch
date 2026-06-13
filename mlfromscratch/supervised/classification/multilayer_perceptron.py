"""
mlfromscratch.supervised.classification.multilayer_perceptron
================================================================

Multilayer Perceptron (one hidden layer) classifier with manual
forward/backward pass.
"""

from __future__ import division, print_function

import math

import numpy as np

from mlfromscratch.base.estimator import ClassifierMixin
from mlfromscratch.deep_learning.activation_functions import Sigmoid, Softmax
from mlfromscratch.deep_learning.loss_functions import CrossEntropy
from mlfromscratch.utils.validation import check_array, check_X_y, check_is_fitted
from mlfromscratch.utils.weights import uniform_init


class MultilayerPerceptron(ClassifierMixin):
    """Multilayer Perceptron classifier with one hidden layer.

    Parameters
    ----------
    n_hidden : int
        Number of neurons in the hidden layer.
    n_iterations : int, default=3000
    learning_rate : float, default=0.01

    Attributes
    ----------
    W_ : np.ndarray  (input → hidden weights)
    w0_ : np.ndarray (hidden bias)
    V_ : np.ndarray  (hidden → output weights)
    v0_ : np.ndarray (output bias)
    """

    def __init__(self, n_hidden: int, n_iterations: int = 3000,
                 learning_rate: float = 0.01):
        self.n_hidden = n_hidden
        self.n_iterations = n_iterations
        self.learning_rate = learning_rate
        self._hidden_activation = Sigmoid()
        self._output_activation = Softmax()
        self._loss = CrossEntropy()

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MultilayerPerceptron":
        """Fit the MLP.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        y : np.ndarray of shape (n_samples, n_outputs), one-hot encoded

        Returns
        -------
        self
        """
        X, y = check_X_y(X, y, y_2d=True)
        n_samples, n_features = X.shape
        _, n_outputs = y.shape

        # Hidden layer weights
        self.W_ = uniform_init(n_features, self.n_hidden)
        self.w0_ = np.zeros((1, self.n_hidden))
        # Output layer weights
        self.V_ = uniform_init(self.n_hidden, n_outputs)
        self.v0_ = np.zeros((1, n_outputs))

        for _ in range(self.n_iterations):
            # Forward pass
            hidden_input = X.dot(self.W_) + self.w0_
            hidden_output = self._hidden_activation(hidden_input)
            output_input = hidden_output.dot(self.V_) + self.v0_
            y_pred = self._output_activation(output_input)

            # Backward pass
            grad_out = (
                self._loss.gradient(y, y_pred)
                * self._output_activation.gradient(output_input)
            )
            grad_V = hidden_output.T.dot(grad_out)
            grad_v0 = np.sum(grad_out, axis=0, keepdims=True)

            grad_hidden = (
                grad_out.dot(self.V_.T)
                * self._hidden_activation.gradient(hidden_input)
            )
            grad_W = X.T.dot(grad_hidden)
            grad_w0 = np.sum(grad_hidden, axis=0, keepdims=True)

            self.V_ -= self.learning_rate * grad_V
            self.v0_ -= self.learning_rate * grad_v0
            self.W_ -= self.learning_rate * grad_W
            self.w0_ -= self.learning_rate * grad_w0

        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self)
        X = check_array(X)
        hidden_output = self._hidden_activation(X.dot(self.W_) + self.w0_)
        output_input = hidden_output.dot(self.V_) + self.v0_
        return self._output_activation(output_input)
