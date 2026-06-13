"""
mlfromscratch.supervised.classification.svm
===============================================

Support Vector Machine classifier using cvxopt for quadratic programming.
"""

from __future__ import division, print_function

import numpy as np

from mlfromscratch.base.estimator import ClassifierMixin
from mlfromscratch.utils.kernels import rbf_kernel
from mlfromscratch.utils.validation import check_array, check_is_fitted


class SupportVectorMachine(ClassifierMixin):
    """Support Vector Machine classifier.

    Uses ``cvxopt`` to solve the dual quadratic optimisation problem.

    Parameters
    ----------
    C : float, default=1
        Regularisation (penalty) parameter.
    kernel : callable, default=rbf_kernel
        Kernel factory (from ``utils.kernels``).
    power : int, default=4
        Polynomial kernel degree.
    gamma : float, optional
        RBF kernel width. Defaults to ``1/n_features``.
    coef : float, default=4
        Polynomial kernel bias coefficient.

    See Also
    --------
    sklearn.svm.SVC : Scikit-learn equivalent.
    """

    def __init__(self, C=1, kernel=rbf_kernel, power=4, gamma=None, coef=4):
        self.C = C
        self.kernel = kernel
        self.power = power
        self.gamma = gamma
        self.coef = coef

    def fit(self, X, y):
        import cvxopt

        cvxopt.solvers.options["show_progress"] = False

        n_samples, n_features = X.shape
        if not self.gamma:
            self.gamma = 1.0 / n_features

        self._kernel = self.kernel(
            power=self.power, gamma=self.gamma, coef=self.coef
        )

        # Kernel matrix
        K = np.zeros((n_samples, n_samples))
        for i in range(n_samples):
            for j in range(n_samples):
                K[i, j] = self._kernel(X[i], X[j])

        # QP:  min  0.5 a^T P a + q^T a  s.t. G a <= h, A a = b
        P = cvxopt.matrix(np.outer(y, y) * K, tc="d")
        q = cvxopt.matrix(np.ones(n_samples) * -1)
        A = cvxopt.matrix(y, (1, n_samples), tc="d")
        b = cvxopt.matrix(0, tc="d")

        if not self.C:
            G = cvxopt.matrix(np.identity(n_samples) * -1)
            h = cvxopt.matrix(np.zeros(n_samples))
        else:
            G = cvxopt.matrix(np.vstack((-np.eye(n_samples), np.eye(n_samples))))
            h = cvxopt.matrix(np.hstack((np.zeros(n_samples), np.ones(n_samples) * self.C)))

        sol = cvxopt.solvers.qp(P, q, G, h, A, b)
        lagr_mult = np.ravel(sol["x"])

        idx = lagr_mult > 1e-7
        self.lagr_multipliers_ = lagr_mult[idx]
        self.support_vectors_ = X[idx]
        self.support_vector_labels_ = y[idx]

        # Intercept
        self.intercept_ = self.support_vector_labels_[0]
        for i in range(len(self.lagr_multipliers_)):
            self.intercept_ -= (
                self.lagr_multipliers_[i]
                * self.support_vector_labels_[i]
                * self._kernel(self.support_vectors_[i], self.support_vectors_[0])
            )

        self._fitted = True
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = check_array(X)
        y_pred = []
        for sample in X:
            pred = sum(
                a * l * self._kernel(sv, sample)
                for a, l, sv in zip(
                    self.lagr_multipliers_,
                    self.support_vector_labels_,
                    self.support_vectors_,
                )
            )
            pred += self.intercept_
            y_pred.append(np.sign(pred))
        return np.array(y_pred)
