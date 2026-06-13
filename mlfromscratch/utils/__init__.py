# Backward-compatible re-exports.
# Old: from mlfromscratch.utils import accuracy_score, mean_squared_error, normalize, Plot, ...
# New: also re-exports from validation, metrics, weights, optimization.

from .misc import Plot
from .data_manipulation import *
from .data_operation import *
from .metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from .validation import (
    check_array,
    check_classification_targets,
    check_is_fitted,
    check_X_y,
    column_or_1d,
)
from .weights import he_init, uniform_init, xavier_init
from .optimization import AdamGD, GradientDescent, SGD
