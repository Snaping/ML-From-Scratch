"""
mlfromscratch.base.exceptions
==============================

Custom exceptions and warnings used across all estimators.
"""


class NotFittedError(ValueError, AttributeError):
    """Exception raised when ``predict`` or ``transform`` is called before ``fit``.

    This error inherits from both ``ValueError`` and ``AttributeError`` for
    compatibility with scikit-learn's convention.

    Examples
    --------
    >>> from mlfromscratch.base.exceptions import NotFittedError
    >>> raise NotFittedError("This LinearRegression is not fitted yet.")
    """


class ConvergenceWarning(UserWarning):
    """Warning raised when an algorithm does not converge within the allowed
    number of iterations.

    Examples
    --------
    >>> import warnings
    >>> from mlfromscratch.base.exceptions import ConvergenceWarning
    >>> warnings.warn("Algorithm did not converge.", ConvergenceWarning)
    """
