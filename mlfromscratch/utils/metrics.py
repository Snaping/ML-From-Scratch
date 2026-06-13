"""
mlfromscratch.utils.metrics
=============================

Evaluation metrics for classification, regression and clustering.

All functions are implemented in pure NumPy (no scikit-learn dependency).
``accuracy_score`` and ``mean_squared_error`` were previously defined in
``data_operation.py``; they are re-exported here and the originals
continue to work for backward compatibility.

Classification metrics
----------------------
``accuracy_score``, ``precision_score``, ``recall_score``, ``f1_score``,
``confusion_matrix``

Regression metrics
------------------
``mean_squared_error``, ``mean_absolute_error``, ``r2_score``
"""

from __future__ import division

from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Classification metrics
# ---------------------------------------------------------------------------

def accuracy_score(y_true, y_pred) -> float:
    """Fraction of correct predictions.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground-truth labels.
    y_pred : array-like of shape (n_samples,)
        Predicted labels.

    Returns
    -------
    accuracy : float
        Value in ``[0, 1]``.

    Examples
    --------
    >>> accuracy_score([0, 1, 1, 0], [0, 1, 0, 0])
    0.75
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.sum(y_true == y_pred) / len(y_true))


def confusion_matrix(y_true, y_pred, labels: Optional[np.ndarray] = None) -> np.ndarray:
    """Compute a confusion matrix.

    ``cm[i, j]`` equals the number of samples with true label *i*
    predicted as label *j*.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
    y_pred : array-like of shape (n_samples,)
    labels : array-like, optional
        List of label indices to include.  Defaults to all unique labels
        in both arrays.

    Returns
    -------
    cm : np.ndarray of shape (n_classes, n_classes), dtype=int
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    n = len(labels)
    label_to_idx = {label: i for i, label in enumerate(labels)}
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t in label_to_idx and p in label_to_idx:
            cm[label_to_idx[t], label_to_idx[p]] += 1
    return cm


def precision_score(y_true, y_pred, average: str = "binary") -> float:
    """Precision = TP / (TP + FP).

    Parameters
    ----------
    y_true : array-like
    y_pred : array-like
    average : {'binary', 'macro'}, default='binary'
        ``'binary'``: compute for the positive class (label 1).
        ``'macro'``: unweighted mean across all classes.

    Returns
    -------
    precision : float
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if average == "binary":
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true != 1))
        return float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    elif average == "macro":
        classes = np.unique(y_true)
        scores = []
        for c in classes:
            tp = np.sum((y_pred == c) & (y_true == c))
            fp = np.sum((y_pred == c) & (y_true != c))
            scores.append(tp / (tp + fp) if (tp + fp) > 0 else 0.0)
        return float(np.mean(scores))
    raise ValueError(f"Unsupported average={average!r}")


def recall_score(y_true, y_pred, average: str = "binary") -> float:
    """Recall = TP / (TP + FN).

    Parameters
    ----------
    y_true : array-like
    y_pred : array-like
    average : {'binary', 'macro'}, default='binary'

    Returns
    -------
    recall : float
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if average == "binary":
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fn = np.sum((y_pred != 1) & (y_true == 1))
        return float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    elif average == "macro":
        classes = np.unique(y_true)
        scores = []
        for c in classes:
            tp = np.sum((y_pred == c) & (y_true == c))
            fn = np.sum((y_pred != c) & (y_true == c))
            scores.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
        return float(np.mean(scores))
    raise ValueError(f"Unsupported average={average!r}")


def f1_score(y_true, y_pred, average: str = "binary") -> float:
    """Harmonic mean of precision and recall.

    Parameters
    ----------
    y_true : array-like
    y_pred : array-like
    average : {'binary', 'macro'}, default='binary'

    Returns
    -------
    f1 : float
    """
    p = precision_score(y_true, y_pred, average=average)
    r = recall_score(y_true, y_pred, average=average)
    return float(2 * p * r / (p + r)) if (p + r) > 0 else 0.0


# ---------------------------------------------------------------------------
# Regression metrics
# ---------------------------------------------------------------------------

def mean_squared_error(y_true, y_pred) -> float:
    """Mean Squared Error.

    Parameters
    ----------
    y_true : array-like
    y_pred : array-like

    Returns
    -------
    mse : float
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean((y_true - y_pred) ** 2))


def mean_absolute_error(y_true, y_pred) -> float:
    """Mean Absolute Error.

    Parameters
    ----------
    y_true : array-like
    y_pred : array-like

    Returns
    -------
    mae : float
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def r2_score(y_true, y_pred) -> float:
    """Coefficient of determination (R-squared).

    ``R² = 1 - SS_res / SS_tot``.  Best possible score is 1.0; a model
    that always predicts the mean of *y_true* scores 0.0.

    Parameters
    ----------
    y_true : array-like
    y_pred : array-like

    Returns
    -------
    r2 : float
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot != 0 else 0.0
