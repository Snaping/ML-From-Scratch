"""Evaluation metrics (additive).

Re-exports the metrics already implemented in ``data_operation`` and adds the
ones the new estimators need (R^2, MAE, confusion matrix, precision / recall /
F1). Nothing in the existing util modules is modified.
"""
from __future__ import division

import numpy as np

# Re-export existing implementations (do not duplicate).
from mlfromscratch.utils.data_operation import accuracy_score, mean_squared_error

__all__ = [
    "accuracy_score",
    "mean_squared_error",
    "mean_absolute_error",
    "r2_score",
    "confusion_matrix",
    "precision_score",
    "recall_score",
    "f1_score",
]


def mean_absolute_error(y_true, y_pred):
    """Mean absolute error regression loss."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return np.mean(np.abs(y_true - y_pred))


def r2_score(y_true, y_pred):
    """R^2 (coefficient of determination) regression score.

    Returns 0.0 for a constant target (where R^2 is undefined), matching the
    convention used here for ``RegressorMixin.score`` on degenerate targets.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return 0.0
    return 1 - ss_res / ss_tot


def confusion_matrix(y_true, y_pred, labels=None):
    """Confusion matrix; rows are true classes, columns predicted classes."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if labels is None:
        labels = np.unique(np.concatenate((y_true, y_pred)))
    label_to_idx = {label: i for i, label in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for true_val, pred_val in zip(y_true, y_pred):
        cm[label_to_idx[true_val], label_to_idx[pred_val]] += 1
    return cm


def _precision_recall_per_class(y_true, y_pred, labels):
    """Return per-class (precision, recall) arrays aligned with ``labels``."""
    cm = confusion_matrix(y_true, y_pred, labels).astype(float)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where((tp + fp) > 0, tp / (tp + fp), 0.0)
        recall = np.where((tp + fn) > 0, tp / (tp + fn), 0.0)
    return precision, recall


def _aggregate(values, labels, average, pos_label):
    if average == "binary":
        if pos_label not in labels:
            return 0.0
        return float(values[list(labels).index(pos_label)])
    if average == "macro":
        return float(np.mean(values))
    raise ValueError("Unsupported average %r (use 'binary' or 'macro')." % average)


def precision_score(y_true, y_pred, average="binary", pos_label=1):
    """Precision = TP / (TP + FP)."""
    labels = np.unique(np.concatenate((np.asarray(y_true), np.asarray(y_pred))))
    precision, _ = _precision_recall_per_class(y_true, y_pred, labels)
    return _aggregate(precision, labels, average, pos_label)


def recall_score(y_true, y_pred, average="binary", pos_label=1):
    """Recall = TP / (TP + FN)."""
    labels = np.unique(np.concatenate((np.asarray(y_true), np.asarray(y_pred))))
    _, recall = _precision_recall_per_class(y_true, y_pred, labels)
    return _aggregate(recall, labels, average, pos_label)


def f1_score(y_true, y_pred, average="binary", pos_label=1):
    """F1 = harmonic mean of precision and recall."""
    labels = np.unique(np.concatenate((np.asarray(y_true), np.asarray(y_pred))))
    precision, recall = _precision_recall_per_class(y_true, y_pred, labels)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(
            (precision + recall) > 0,
            2 * precision * recall / (precision + recall),
            0.0,
        )
    return _aggregate(f1, labels, average, pos_label)
