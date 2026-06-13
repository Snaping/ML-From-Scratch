"""
mlfromscratch.unsupervised.generative.restricted_boltzmann_machine
==================================================================

Bernoulli Restricted Boltzmann Machine (RBM).
"""

from __future__ import division, print_function

import numpy as np

from mlfromscratch.base.estimator import BaseEstimator
from mlfromscratch.utils.validation import check_is_fitted


class RBM(BaseEstimator):
    """Bernoulli Restricted Boltzmann Machine.

    A two-layer undirected graphical model that learns a probability
    distribution over its inputs.  Training is done via Contrastive
    Divergence (CD-k).

    Parameters
    ----------
    n_hidden : int, default=128
        Number of hidden units.
    learning_rate : float, default=0.1
        Learning rate for weight updates.
    batch_size : int, default=10
        Mini-batch size.
    n_iterations : int, default=100
        Number of training epochs.

    Attributes
    ----------
    W : np.ndarray of shape (n_visible, n_hidden)
        Weight matrix between visible and hidden layers.
    visible_bias_ : np.ndarray of shape (n_visible,)
        Bias vector for visible units.
    hidden_bias_ : np.ndarray of shape (n_hidden,)
        Bias vector for hidden units.
    training_errors_ : list of float
        Mean reconstruction error per epoch.

    Examples
    --------
    >>> import numpy as np
    >>> from mlfromscratch.unsupervised.generative import RBM
    >>> np.random.seed(42)
    >>> X = np.random.randint(0, 2, size=(100, 20)).astype(float)
    >>> rbm = RBM(n_hidden=10, n_iterations=5, batch_size=10)
    >>> rbm.fit(X)
    RBM(batch_size=10, learning_rate=0.1, n_hidden=10, n_iterations=5)
    """

    def __init__(self, n_hidden=128, learning_rate=0.1, batch_size=10, n_iterations=100):
        self.n_hidden = n_hidden
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.n_iterations = n_iterations

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _sigmoid(X):
        """Numerically stable sigmoid.

        Parameters
        ----------
        X : np.ndarray

        Returns
        -------
        np.ndarray
        """
        return np.where(
            X >= 0,
            1.0 / (1.0 + np.exp(-X)),
            np.exp(X) / (1.0 + np.exp(X)),
        )

    def _sample(self, probs):
        """Bernoulli sampling.

        Parameters
        ----------
        probs : np.ndarray

        Returns
        -------
        samples : np.ndarray of bool
        """
        return probs > np.random.random_sample(size=probs.shape)

    def _initialize_weights(self, X):
        """Initialise weights and biases.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_visible)
        """
        n_visible = X.shape[1]
        self.W = np.random.normal(scale=0.1, size=(n_visible, self.n_hidden))
        self.visible_bias_ = np.zeros(n_visible)
        self.hidden_bias_ = np.zeros(self.n_hidden)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, X, y=None):
        """Train the RBM using Contrastive Divergence.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_visible)
            Binary or real-valued training data.
        y : ignored

        Returns
        -------
        self
        """
        from mlfromscratch.utils.data_manipulation import batch_iterator

        X = np.asarray(X, dtype=np.float64)
        self._initialize_weights(X)
        self.training_errors_ = []

        for _ in range(self.n_iterations):
            batch_errors = []
            for batch in batch_iterator(X, batch_size=self.batch_size):
                # Positive phase
                pos_hidden_probs = self._sigmoid(
                    batch.dot(self.W) + self.hidden_bias_
                )
                pos_hidden_states = self._sample(pos_hidden_probs)
                pos_associations = batch.T.dot(pos_hidden_probs)

                # Negative phase
                neg_visible_probs = self._sigmoid(
                    pos_hidden_states.dot(self.W.T) + self.visible_bias_
                )
                neg_visible = self._sample(neg_visible_probs)
                neg_hidden_probs = self._sigmoid(
                    neg_visible.dot(self.W) + self.hidden_bias_
                )
                neg_associations = neg_visible.T.dot(neg_hidden_probs)

                # Update weights and biases
                self.W += self.learning_rate * (pos_associations - neg_associations)
                self.hidden_bias_ += self.learning_rate * (
                    pos_hidden_probs.sum(axis=0) - neg_hidden_probs.sum(axis=0)
                )
                self.visible_bias_ += self.learning_rate * (
                    batch.sum(axis=0) - neg_visible.sum(axis=0)
                )

                batch_errors.append(np.mean((batch - neg_visible) ** 2))

            self.training_errors_.append(np.mean(batch_errors))

        self._fitted = True
        return self

    def transform(self, X):
        """Compute hidden-unit activations for visible data *X*.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_visible)

        Returns
        -------
        hidden_probs : np.ndarray of shape (n_samples, n_hidden)
        """
        check_is_fitted(self)
        X = np.asarray(X, dtype=np.float64)
        return self._sigmoid(X.dot(self.W) + self.hidden_bias_)

    def reconstruct(self, X):
        """Reconstruct visible data from the hidden representation.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_visible)

        Returns
        -------
        reconstruction : np.ndarray of shape (n_samples, n_visible)
        """
        check_is_fitted(self)
        X = np.asarray(X, dtype=np.float64)
        pos_hidden_probs = self._sigmoid(X.dot(self.W) + self.hidden_bias_)
        pos_hidden_states = self._sample(pos_hidden_probs)
        neg_visible_probs = self._sigmoid(
            pos_hidden_states.dot(self.W.T) + self.visible_bias_
        )
        return neg_visible_probs
