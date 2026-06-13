"""
mlfromscratch.supervised.regression._base
===========================================

Base regression model with a shared gradient-descent loop and
regularisation helpers (L1, L2, Elastic-Net).

The GD loop here replaces the near-identical implementations that
previously lived in:

- ``supervised_learning/regression.py`` (lines 63-78)
- ``supervised_learning/logistic_regression.py`` (lines 34-40) – different arch, uses tools only
- ``supervised_learning/perceptron.py`` (lines 45-56) – different arch
- ``supervised_learning/multilayer_perceptron.py`` (lines 47-80) – different arch

Only linear-style regressions (``LinearRegression``, ``Ridge``, ``Lasso``,
``ElasticNet``) fully inherit ``RegressionModel``.  Polynomial variants
override ``fit`` / ``predict`` to apply the feature transformation first.
"""

from __future__ import division, print_function

import math

import numpy as np

from mlfromscratch.base.estimator import RegressorMixin
from mlfromscratch.utils.validation import check_array, check_X_y, check_is_fitted
from mlfromscratch.utils.weights import uniform_init


# ---------------------------------------------------------------------------
# Regularisation helpers
# ---------------------------------------------------------------------------

class L1Regularization:
    """L1 (Lasso) regularisation.

    Parameters
    ----------
    alpha : float
        Regularisation strength.
    """

    def __init__(self, alpha: float):
        self.alpha = alpha

    def __call__(self, w: np.ndarray) -> float:
        return self.alpha * float(np.linalg.norm(w))

    def grad(self, w: np.ndarray) -> np.ndarray:
        return self.alpha * np.sign(w)


class L2Regularization:
    """L2 (Ridge / Tikhonov) regularisation.

    Parameters
    ----------
    alpha : float
        Regularisation strength.
    """

    def __init__(self, alpha: float):
        self.alpha = alpha

    def __call__(self, w: np.ndarray) -> float:
        return float(self.alpha * 0.5 * w.T.dot(w))

    def grad(self, w: np.ndarray) -> np.ndarray:
        return self.alpha * w


class L1L2Regularization:
    """Combined L1 + L2 (Elastic Net) regularisation.

    Parameters
    ----------
    alpha : float
        Overall regularisation strength.
    l1_ratio : float
        Mixing parameter.  ``l1_ratio=1`` → pure L1, ``l1_ratio=0`` → pure L2.
    """

    def __init__(self, alpha: float, l1_ratio: float = 0.5):
        self.alpha = alpha
        self.l1_ratio = l1_ratio

    def __call__(self, w: np.ndarray) -> float:
        l1 = self.l1_ratio * float(np.linalg.norm(w))
        l2 = (1 - self.l1_ratio) * 0.5 * float(w.T.dot(w))
        return self.alpha * (l1 + l2)

    def grad(self, w: np.ndarray) -> np.ndarray:
        l1 = self.l1_ratio * np.sign(w)
        l2 = (1 - self.l1_ratio) * w
        return self.alpha * (l1 + l2)


# ---------------------------------------------------------------------------
# No-op regularisation (for unregularised models)
# ---------------------------------------------------------------------------

class _NoRegularization:
    """Identity regularisation (zero penalty)."""

    def __call__(self, w: np.ndarray) -> float:
        return 0.0

    def grad(self, w: np.ndarray) -> np.ndarray:
        return np.zeros_like(w)


_NO_REG = _NoRegularization()


# ---------------------------------------------------------------------------
# RegressionModel – shared GD base
# ---------------------------------------------------------------------------

class RegressionModel(RegressorMixin):
    """Base class for linear regression via gradient descent.

    Subclasses override :meth:`_transform_X` to apply feature
    transformations (e.g. polynomial features) and set ``self.regularization``
    in ``__init__``.

    Parameters
    ----------
    n_iterations : int, default=1000
        Number of gradient-descent steps.
    learning_rate : float, default=0.001
        Step size.

    Attributes
    ----------
    w_ : np.ndarray
        Fitted weight vector (including bias at index 0).
    training_errors_ : list of float
        MSE + regularisation at each iteration.
    """

    def __init__(self, n_iterations: int = 1000, learning_rate: float = 0.001):
        self.n_iterations = n_iterations
        self.learning_rate = learning_rate
        self.regularization = _NO_REG

    # -- Feature transformation hook ----------------------------------------

    def _transform_X(self, X: np.ndarray) -> np.ndarray:
        """Override to apply feature transformations (e.g. polynomial).

        The default is no transformation.
        """
        return X

    # -- Weight initialisation ----------------------------------------------

    def _initialize_weights(self, n_features: int) -> None:
        """Initialise weights uniformly in ``[-1/sqrt(n), 1/sqrt(n)]``.

        Replaces the copy-pasted ``initialize_weights`` method that was
        duplicated across eight files in the old codebase.
        """
        self.w_ = uniform_init(n_features)

    # -- fit / predict ------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RegressionModel":
        """Fit the linear model using gradient descent.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        y : np.ndarray of shape (n_samples,)

        Returns
        -------
        self
        """
        X = self._transform_X(X)
        X, y = check_X_y(X, y, add_bias=True)
        self._initialize_weights(X.shape[1])
        self.training_errors_ = []

        for _ in range(self.n_iterations):
            y_pred = X.dot(self.w_)
            mse = np.mean(0.5 * (y - y_pred) ** 2 + self.regularization(self.w_))
            self.training_errors_.append(float(mse))
            grad_w = -(y - y_pred).dot(X) + self.regularization.grad(self.w_)
            self.w_ -= self.learning_rate * grad_w

        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict target values.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        y_pred : np.ndarray of shape (n_samples,)
        """
        check_is_fitted(self)
        X = self._transform_X(X)
        X = check_array(X, add_bias=True)
        return X.dot(self.w_)
