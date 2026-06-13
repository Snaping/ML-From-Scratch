"""DEPRECATED: Use mlfromscratch.unsupervised instead."""
import warnings as _warnings

_warnings.warn(
    "mlfromscratch.unsupervised_learning is deprecated. "
    "Use mlfromscratch.unsupervised instead.",
    DeprecationWarning,
    stacklevel=2,
)

from mlfromscratch.unsupervised import *  # noqa: F401,F403
from mlfromscratch.unsupervised import __all__ as _unsupervised_all  # noqa: F401
from mlfromscratch.metaheuristic import *  # noqa: F401,F403
from mlfromscratch.metaheuristic import __all__ as _meta_all  # noqa: F401

__all__ = list(_unsupervised_all) + list(_meta_all)
