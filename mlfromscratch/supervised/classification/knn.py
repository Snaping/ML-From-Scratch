"""K-nearest-neighbours classifier."""
from __future__ import division

import numpy as np

from mlfromscratch.base import BaseEstimator, ClassifierMixin, check_is_fitted
from mlfromscratch.utils import euclidean_distance


class KNeighborsClassifier(BaseEstimator, ClassifierMixin):
    """Classifier implementing the k-nearest-neighbours vote.

    Unlike the original ``KNN`` (whose ``predict`` took the training set as
    arguments), this exposes a standard ``fit(X, y)`` that memorises the
    training data and a ``predict(X)`` that votes over the stored neighbours.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of nearest neighbours used for the majority vote.

    Attributes
    ----------
    X_, y_ : ndarray
        The stored training data and labels.
    """

    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors

    def _vote(self, neighbor_labels):
        counts = np.bincount(neighbor_labels.astype("int"))
        return counts.argmax()

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=float)
        self.y_ = np.asarray(y)
        return self

    def predict(self, X):
        check_is_fitted(self, "X_")
        X = np.asarray(X, dtype=float)
        y_pred = np.empty(X.shape[0])
        for i, test_sample in enumerate(X):
            idx = np.argsort(
                [euclidean_distance(test_sample, x) for x in self.X_]
            )[: self.n_neighbors]
            k_nearest = np.array([self.y_[j] for j in idx])
            y_pred[i] = self._vote(k_nearest)
        return y_pred
