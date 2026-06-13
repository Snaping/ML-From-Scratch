"""Custom exceptions and warnings used across mlfromscratch estimators."""


class NotFittedError(ValueError, AttributeError):
    """Exception raised when an estimator is used before being fitted.

    Inherits from both ``ValueError`` and ``AttributeError`` to mirror the
    behaviour of scikit-learn's ``NotFittedError``, so that ``except
    ValueError`` / ``except AttributeError`` blocks both catch it.
    """


class ConvergenceWarning(UserWarning):
    """Warning raised when an iterative algorithm fails to converge."""
