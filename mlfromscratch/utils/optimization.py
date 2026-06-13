"""Loop-level first-order optimizers (additive).

These drive the gradient-descent fit of the new ``supervised.regression``
models. They operate on a flat parameter vector and a caller-supplied
gradient function, which keeps them independent of any specific model.

Note: this is distinct from ``mlfromscratch.deep_learning.optimizers``, which
updates neural-network layer weight matrices. That module is left untouched.
"""
from __future__ import division

import numpy as np

from mlfromscratch.utils.data_manipulation import batch_iterator

__all__ = ["GradientDescentOptimizer", "SGDOptimizer"]


class GradientDescentOptimizer(object):
    """Full-batch gradient descent.

    Parameters
    ----------
    learning_rate : float, default=1e-3
        Step size applied to the gradient at each iteration.
    max_iter : int, default=100
        Number of gradient-descent iterations.
    """

    def __init__(self, learning_rate=1e-3, max_iter=100):
        self.learning_rate = learning_rate
        self.max_iter = max_iter

    def optimize(self, w, grad_func, loss_func=None):
        """Minimise by repeatedly stepping against ``grad_func(w)``.

        Parameters
        ----------
        w : numpy.ndarray
            Initial parameter vector.
        grad_func : callable
            ``grad_func(w) -> ndarray`` returning the gradient at ``w``.
        loss_func : callable, optional
            ``loss_func(w) -> float``. If provided, the loss at the start of
            each iteration is recorded on ``self.loss_history_``.

        Returns
        -------
        numpy.ndarray
            The optimised parameter vector.
        """
        w = np.array(w, dtype=float)
        self.loss_history_ = []
        for _ in range(self.max_iter):
            if loss_func is not None:
                self.loss_history_.append(loss_func(w))
            w = w - self.learning_rate * grad_func(w)
        return w


class SGDOptimizer(object):
    """Mini-batch stochastic gradient descent.

    Parameters
    ----------
    learning_rate : float, default=1e-3
        Step size applied to each mini-batch gradient.
    max_iter : int, default=100
        Number of passes (epochs) over the data.
    batch_size : int, default=64
        Number of samples per mini-batch.
    """

    def __init__(self, learning_rate=1e-3, max_iter=100, batch_size=64):
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.batch_size = batch_size

    def optimize(self, w, X, y, grad_func):
        """Minimise by stepping against per-batch gradients.

        Parameters
        ----------
        w : numpy.ndarray
            Initial parameter vector.
        X, y : numpy.ndarray
            Training data iterated in mini-batches via ``batch_iterator``.
        grad_func : callable
            ``grad_func(w, X_batch, y_batch) -> ndarray`` returning the
            gradient on a mini-batch.

        Returns
        -------
        numpy.ndarray
            The optimised parameter vector.
        """
        w = np.array(w, dtype=float)
        for _ in range(self.max_iter):
            for X_batch, y_batch in batch_iterator(X, y, batch_size=self.batch_size):
                w = w - self.learning_rate * grad_func(w, X_batch, y_batch)
        return w
