"""
mlfromscratch.supervised.regression.bayesian
===============================================

Bayesian linear regression with Normal-Inverse-Chi-Squared conjugate priors.
"""

from __future__ import division, print_function

import numpy as np
from scipy.stats import chi2, multivariate_normal

from mlfromscratch.base.estimator import RegressorMixin
from mlfromscratch.utils.data_manipulation import polynomial_features
from mlfromscratch.utils.validation import check_array, check_X_y, check_is_fitted


class BayesianRegression(RegressorMixin):
    """Bayesian linear regression.

    Assumes a Normal prior on the weights and a scaled inverse chi-squared
    prior on the noise variance.  The posterior is sampled via
    ``n_draws`` draws and the mean is used for prediction.

    Parameters
    ----------
    n_draws : int
        Number of posterior draws.
    mu0 : np.ndarray
        Prior mean of the weight vector.
    omega0 : np.ndarray
        Prior precision matrix of the weight vector.
    nu0 : float
        Prior degrees of freedom for the variance.
    sigma_sq0 : float
        Prior scale parameter for the variance.
    poly_degree : int, default=0
        If > 0, features are expanded to polynomial basis of this degree.
    cred_int : float, default=95
        Credible interval width (percent).

    Attributes
    ----------
    w_ : np.ndarray
        Posterior mean weight vector.
    eti_ : np.ndarray of shape (n_features, 2)
        Lower and upper bounds of the credible interval for each weight.

    References
    ----------
    https://github.com/mattiasvillani/BayesLearnCourse/raw/master/Slides/BayesLearnL5.pdf
    """

    def __init__(
        self,
        n_draws: int,
        mu0: np.ndarray,
        omega0: np.ndarray,
        nu0: float,
        sigma_sq0: float,
        poly_degree: int = 0,
        cred_int: float = 95,
    ):
        self.n_draws = n_draws
        self.mu0 = mu0
        self.omega0 = omega0
        self.nu0 = nu0
        self.sigma_sq0 = sigma_sq0
        self.poly_degree = poly_degree
        self.cred_int = cred_int

    def _draw_scaled_inv_chi_sq(self, n, df, scale):
        """Draw from a scaled inverse chi-squared distribution."""
        X = chi2.rvs(size=n, df=df)
        return df * scale / X

    def _expand(self, X):
        if self.poly_degree:
            return polynomial_features(X, degree=self.poly_degree)
        return X

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BayesianRegression":
        """Fit the Bayesian regression model.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        y : np.ndarray of shape (n_samples,)

        Returns
        -------
        self
        """
        X = self._expand(X)
        X, y = check_X_y(X, y, y_2d=True)
        n_samples, n_features = X.shape

        XtX = X.T.dot(X)
        beta_hat = np.linalg.pinv(XtX).dot(X.T).dot(y)

        # Posterior parameters (conjugate priors → analytical update)
        mu_n = np.linalg.pinv(XtX + self.omega0).dot(
            XtX.dot(beta_hat) + self.omega0.dot(self.mu0)
        )
        omega_n = XtX + self.omega0
        nu_n = self.nu0 + n_samples
        sigma_sq_n = (1.0 / nu_n) * (
            self.nu0 * self.sigma_sq0
            + (
                y.T.dot(y)
                + self.mu0.T.dot(self.omega0).dot(self.mu0)
                - mu_n.T.dot(omega_n.dot(mu_n))
            )
        )

        # Draw from posterior
        beta_draws = np.empty((self.n_draws, n_features))
        for i in range(self.n_draws):
            sigma_sq = self._draw_scaled_inv_chi_sq(n=1, df=nu_n, scale=sigma_sq_n)
            beta = multivariate_normal.rvs(
                size=1,
                mean=mu_n[:, 0],
                cov=sigma_sq * np.linalg.pinv(omega_n),
            )
            beta_draws[i, :] = beta

        self.w_ = np.mean(beta_draws, axis=0)
        self.eti_ = np.array(
            [
                [
                    np.percentile(beta_draws[:, i], q=50 - self.cred_int / 2),
                    np.percentile(beta_draws[:, i], q=50 + self.cred_int / 2),
                ]
                for i in range(n_features)
            ]
        )
        self._fitted = True
        return self

    def predict(self, X: np.ndarray, eti: bool = False):
        """Predict target values.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        eti : bool, default=False
            If ``True``, also return lower and upper credible-interval bounds.

        Returns
        -------
        y_pred : np.ndarray of shape (n_samples,)
            Point predictions.
        y_lower, y_upper : np.ndarray (only when ``eti=True``)
        """
        check_is_fitted(self)
        X = self._expand(X)
        X = check_array(X)
        y_pred = X.dot(self.w_)
        if eti:
            y_lower = X.dot(self.eti_[:, 0])
            y_upper = X.dot(self.eti_[:, 1])
            return y_pred, y_lower, y_upper
        return y_pred
