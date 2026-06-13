"""
mlfromscratch.supervised.regression.ridge
===========================================

Ridge (L2-regularised) linear regression.
"""

from __future__ import division, print_function

import numpy as np

from mlfromscratch.supervised.regression._base import (
    RegressionModel,
    L2Regularization,
)


class RidgeRegression(RegressionModel):
    """Ridge regression (L2-regularised linear regression).

    Also known as Tikhonov regularisation.  Shrinks coefficients towards
    zero without setting them exactly to zero.

    Parameters
    ----------
    alpha : float, default=1.0
        Regularisation strength.  Alias: ``reg_factor``.
    n_iterations : int, default=1000
    learning_rate : float, default=0.001

    See Also
    --------
    sklearn.linear_model.Ridge : Scikit-learn equivalent.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        n_iterations: int = 1000,
        learning_rate: float = 0.001,
        reg_factor: float = None,  # backward-compat alias
    ):
        if reg_factor is not None:
            alpha = reg_factor
        self.alpha = alpha
        super().__init__(n_iterations=n_iterations, learning_rate=learning_rate)
        self.regularization = L2Regularization(alpha=alpha)
