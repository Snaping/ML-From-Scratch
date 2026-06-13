"""
mlfromscratch.supervised.classification.knn
===============================================

K-Nearest Neighbors classifier.

The original ``predict(X_test, X_train, y_train)`` API has been
replaced with the standard ``fit(X, y)`` + ``predict(X)`` interface.
"""

from __future__ import division, print_function

import numpy as np

from mlfromscratch.base.estimator import ClassifierMixin
from mlfromscratch.utils import euclidean_distance
from mlfromscratch.utils.validation import check_array, check_is_fitted


class KNN(ClassifierMixin):
    """K-Nearest Neighbors classifier.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of nearest neighbours to consider.
        Alias: ``k`` (backward-compatible).

    See Also
    --------
    sklearn.neighbors.KNeighborsClassifier : Scikit-learn equivalent.
    """

    def __init__(self, n_neighbors=None, k=None):
        if n_neighbors is not None:
            self.n_neighbors = n_neighbors
        elif k is not None:
            self.n_neighbors = k
        else:
            self.n_neighbors = 5
        # backward compat alias
        self.k = self.n_neighbors

    def fit(self, X, y):
        """Store training data for lazy prediction.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        y : np.ndarray of shape (n_samples,)

        Returns
        -------
        self
        """
        self._X_train = np.array(X)
        self._y_train = np.array(y)
        self._fitted = True
        return self

    def _vote(self, neighbor_labels):
        counts = np.bincount(neighbor_labels.astype("int"))
        return counts.argmax()

    def predict(self, X):
        """Predict class labels.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        y_pred : np.ndarray of shape (n_samples,)
        """
        check_is_fitted(self)
        X = check_array(X)
        y_pred = np.empty(X.shape[0])
        for i, test_sample in enumerate(X):
            idx = np.argsort(
                [euclidean_distance(test_sample, x) for x in self._X_train]
            )[: self.n_neighbors]
            k_nearest = np.array([self._y_train[j] for j in idx])
            y_pred[i] = self._vote(k_nearest)
        return y_pred
