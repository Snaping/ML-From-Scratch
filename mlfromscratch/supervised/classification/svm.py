"""Support vector machine classifier (cvxopt QP solver).

Wraps the original mlfromscratch SVM dual-QP formulation behind a
scikit-learn-style ``SVC`` API, mapping a string ``kernel`` name to the kernel
factories in ``mlfromscratch.utils.kernels``. Binary labels are expected in
``{-1, +1}``. ``cvxopt`` is imported lazily so this module can be imported even
where cvxopt is unavailable (the dependency is only needed to ``fit``).
"""
from __future__ import division

import numpy as np

from mlfromscratch.base import BaseEstimator, ClassifierMixin, check_is_fitted
from mlfromscratch.utils.kernels import linear_kernel, polynomial_kernel, rbf_kernel

_KERNELS = {
    "linear": linear_kernel,
    "poly": polynomial_kernel,
    "polynomial": polynomial_kernel,
    "rbf": rbf_kernel,
}


class SVC(BaseEstimator, ClassifierMixin):
    """C-Support Vector Classification.

    Parameters
    ----------
    C : float, default=1.0
        Regularization / penalty parameter. ``None`` gives the hard-margin
        formulation.
    kernel : {'linear', 'poly', 'rbf'}, default='rbf'
        Kernel type.
    degree : int, default=4
        Degree of the polynomial kernel (ignored by other kernels).
    gamma : float or None, default=None
        Kernel coefficient for 'rbf'/'poly'. ``None`` uses ``1 / n_features``.
    coef0 : float, default=4
        Independent term in the polynomial kernel.

    Attributes
    ----------
    lagr_multipliers_, support_vectors_, support_vector_labels_, intercept_
        The fitted dual solution.
    """

    def __init__(self, C=1.0, kernel="rbf", degree=4, gamma=None, coef0=4):
        self.C = C
        self.kernel = kernel
        self.degree = degree
        self.gamma = gamma
        self.coef0 = coef0

    def _kernel_function(self, n_features):
        if self.kernel not in _KERNELS:
            raise ValueError(
                "Unknown kernel %r. Choose from %s."
                % (self.kernel, sorted(_KERNELS))
            )
        gamma = self.gamma if self.gamma else 1 / n_features
        return _KERNELS[self.kernel](
            power=self.degree, gamma=gamma, coef=self.coef0
        )

    def fit(self, X, y):
        import cvxopt

        cvxopt.solvers.options["show_progress"] = False

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n_samples, n_features = X.shape

        kernel = self._kernel_function(n_features)
        self._kernel = kernel

        # Kernel (Gram) matrix.
        kernel_matrix = np.zeros((n_samples, n_samples))
        for i in range(n_samples):
            for j in range(n_samples):
                kernel_matrix[i, j] = kernel(X[i], X[j])

        # Dual quadratic program.
        P = cvxopt.matrix(np.outer(y, y) * kernel_matrix, tc="d")
        q = cvxopt.matrix(np.ones(n_samples) * -1)
        A = cvxopt.matrix(y, (1, n_samples), tc="d")
        b = cvxopt.matrix(0, tc="d")

        if not self.C:
            G = cvxopt.matrix(np.identity(n_samples) * -1)
            h = cvxopt.matrix(np.zeros(n_samples))
        else:
            G_max = np.identity(n_samples) * -1
            G_min = np.identity(n_samples)
            G = cvxopt.matrix(np.vstack((G_max, G_min)))
            h_max = cvxopt.matrix(np.zeros(n_samples))
            h_min = cvxopt.matrix(np.ones(n_samples) * self.C)
            h = cvxopt.matrix(np.vstack((h_max, h_min)))

        minimization = cvxopt.solvers.qp(P, q, G, h, A, b)
        lagr_mult = np.ravel(minimization["x"])

        # Support vectors have non-zero Lagrange multipliers.
        idx = lagr_mult > 1e-7
        self.lagr_multipliers_ = lagr_mult[idx]
        self.support_vectors_ = X[idx]
        self.support_vector_labels_ = y[idx]

        # Intercept from the first support vector.
        self.intercept_ = self.support_vector_labels_[0]
        for i in range(len(self.lagr_multipliers_)):
            self.intercept_ -= self.lagr_multipliers_[i] * \
                self.support_vector_labels_[i] * kernel(
                    self.support_vectors_[i], self.support_vectors_[0]
                )
        return self

    def predict(self, X):
        check_is_fitted(self, "lagr_multipliers_")
        X = np.asarray(X, dtype=float)
        y_pred = []
        for sample in X:
            prediction = 0
            for i in range(len(self.lagr_multipliers_)):
                prediction += self.lagr_multipliers_[i] * \
                    self.support_vector_labels_[i] * self._kernel(
                        self.support_vectors_[i], sample
                    )
            prediction += self.intercept_
            y_pred.append(np.sign(prediction))
        return np.array(y_pred)
