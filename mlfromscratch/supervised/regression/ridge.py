"""Ridge regression (L2-regularised linear regression)."""
from __future__ import division

from ._regularization import l2_regularization
from ._base import LinearModelGD


class Ridge(LinearModelGD):
    """Linear least squares with L2 regularization (Tikhonov regularization).

    Parameters
    ----------
    alpha : float, default=1.0
        Regularization strength; larger values shrink the coefficients more.
    max_iter : int, default=1000
        Number of gradient-descent iterations.
    learning_rate : float, default=1e-3
        Gradient-descent step size.
    """

    def __init__(self, alpha=1.0, max_iter=1000, learning_rate=1e-3):
        self.alpha = alpha
        super(Ridge, self).__init__(max_iter=max_iter, learning_rate=learning_rate)
        self.regularization = l2_regularization(alpha=alpha)
