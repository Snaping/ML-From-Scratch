"""DEPRECATED: Use mlfromscratch.supervised instead."""
import warnings as _warnings

_warnings.warn(
    "mlfromscratch.supervised_learning is deprecated. "
    "Use mlfromscratch.supervised instead.",
    DeprecationWarning,
    stacklevel=2,
)

from mlfromscratch.supervised import *  # noqa: F401,F403
from mlfromscratch.supervised import __all__ as _supervised_all  # noqa: F401
from mlfromscratch.metaheuristic import *  # noqa: F401,F403
from mlfromscratch.metaheuristic import __all__ as _meta_all  # noqa: F401

__all__ = list(_supervised_all) + list(_meta_all)
