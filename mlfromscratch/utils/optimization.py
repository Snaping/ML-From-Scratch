"""
mlfromscratch.utils.optimization
==================================

Gradient-based optimisers for classical (flat-vector) machine-learning models.

These optimisers operate on a single flat weight vector ``w`` and a
``grad_fn(w) -> gradient`` callable.  They complement the layer-based
optimisers in ``mlfromscratch.deep_learning.optimizers`` which are
designed for the neural-network framework.

Classes
-------
``GradientDescent``
    Batch gradient descent with optional momentum.
``SGD``
    Mini-batch stochastic gradient descent.
``AdamGD``
    Adam optimiser (Kingma & Ba, 2015).
"""

from __future__ import division

from typing import Callable, Optional

import numpy as np

from mlfromscratch.utils.data_manipulation import batch_iterator


class GradientDescent:
    """Batch gradient descent with optional momentum.

    Parameters
    ----------
    learning_rate : float, default=0.01
        Step size for weight updates.
    momentum : float, default=0.0
        Momentum factor (0 = no momentum, 1 = full momentum).
    n_iterations : int, default=1000
        Number of optimisation steps.

    Attributes
    ----------
    training_errors_ : list of float
        Loss value at each iteration (populated when ``tracking=True``).

    Examples
    --------
    >>> opt = GradientDescent(learning_rate=0.01, n_iterations=500)
    >>> w = opt.optimize(w_init, grad_fn, X, y)
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        momentum: float = 0.0,
        n_iterations: int = 1000,
    ):
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.n_iterations = n_iterations

    def optimize(
        self,
        w: np.ndarray,
        grad_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
        X: np.ndarray,
        y: np.ndarray,
        tracking: bool = False,
    ) -> np.ndarray:
        """Run gradient descent.

        Parameters
        ----------
        w : np.ndarray
            Initial weight vector.
        grad_fn : callable
            ``grad_fn(w, X, y) -> gradient`` (same shape as *w*).
        X : np.ndarray
            Training features.
        y : np.ndarray
            Training targets.
        tracking : bool, default=False
            If ``True``, store loss at each iteration in
            ``self.training_errors_``.

        Returns
        -------
        w : np.ndarray
            Optimised weight vector.
        """
        v = np.zeros_like(w)
        if tracking:
            self.training_errors_ = []

        for _ in range(self.n_iterations):
            grad = grad_fn(w, X, y)
            v = self.momentum * v + self.learning_rate * grad
            w = w - v
            if tracking:
                # Store the loss approximation (half MSE)
                y_pred = X.dot(w)
                self.training_errors_.append(
                    float(np.mean(0.5 * (y - y_pred) ** 2))
                )

        return w


class SGD(GradientDescent):
    """Mini-batch stochastic gradient descent.

    Parameters
    ----------
    learning_rate : float, default=0.01
    momentum : float, default=0.0
    batch_size : int, default=32
    n_iterations : int, default=1000
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        momentum: float = 0.0,
        batch_size: int = 32,
        n_iterations: int = 1000,
    ):
        super().__init__(learning_rate, momentum, n_iterations)
        self.batch_size = batch_size

    def optimize(
        self,
        w: np.ndarray,
        grad_fn: Callable,
        X: np.ndarray,
        y: np.ndarray,
        tracking: bool = False,
    ) -> np.ndarray:
        """Run mini-batch SGD.

        Parameters
        ----------
        w : np.ndarray
            Initial weight vector.
        grad_fn : callable
            ``grad_fn(w, X_batch, y_batch) -> gradient``.
        X : np.ndarray
        y : np.ndarray
        tracking : bool, default=False

        Returns
        -------
        w : np.ndarray
        """
        v = np.zeros_like(w)
        if tracking:
            self.training_errors_ = []

        for _ in range(self.n_iterations):
            for X_batch, y_batch in batch_iterator(X, y, batch_size=self.batch_size):
                grad = grad_fn(w, X_batch, y_batch)
                v = self.momentum * v + self.learning_rate * grad
                w = w - v
            if tracking:
                y_pred = X.dot(w)
                self.training_errors_.append(
                    float(np.mean(0.5 * (y - y_pred) ** 2))
                )

        return w


class AdamGD(GradientDescent):
    """Adam optimiser (Kingma & Ba, 2015).

    Parameters
    ----------
    learning_rate : float, default=0.001
    beta1 : float, default=0.9
        Exponential decay rate for the first moment estimate.
    beta2 : float, default=0.999
        Exponential decay rate for the second moment estimate.
    eps : float, default=1e-8
        Small constant for numerical stability.
    n_iterations : int, default=1000
    """

    def __init__(
        self,
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        n_iterations: int = 1000,
    ):
        super().__init__(learning_rate=learning_rate, n_iterations=n_iterations)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

    def optimize(
        self,
        w: np.ndarray,
        grad_fn: Callable,
        X: np.ndarray,
        y: np.ndarray,
        tracking: bool = False,
    ) -> np.ndarray:
        """Run Adam optimisation.

        Parameters
        ----------
        w : np.ndarray
            Initial weight vector.
        grad_fn : callable
            ``grad_fn(w, X, y) -> gradient``.
        X : np.ndarray
        y : np.ndarray
        tracking : bool, default=False

        Returns
        -------
        w : np.ndarray
        """
        m = np.zeros_like(w)  # First moment
        v = np.zeros_like(w)  # Second moment

        if tracking:
            self.training_errors_ = []

        for t in range(1, self.n_iterations + 1):
            grad = grad_fn(w, X, y)
            m = self.beta1 * m + (1 - self.beta1) * grad
            v = self.beta2 * v + (1 - self.beta2) * (grad ** 2)

            # Bias correction
            m_hat = m / (1 - self.beta1 ** t)
            v_hat = v / (1 - self.beta2 ** t)

            w = w - self.learning_rate * m_hat / (np.sqrt(v_hat) + self.eps)

            if tracking:
                y_pred = X.dot(w)
                self.training_errors_.append(
                    float(np.mean(0.5 * (y - y_pred) ** 2))
                )

        return w
