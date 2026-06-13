"""
mlfromscratch.unsupervised.generative.autoencoder
=================================================

Deep autoencoder for unsupervised representation learning.
"""

from __future__ import division, print_function

import numpy as np

from mlfromscratch.base.estimator import BaseEstimator


class Autoencoder(BaseEstimator):
    """Deep fully-connected Autoencoder.

    Learns a compressed representation of the input data through an
    encoder-decoder architecture trained with reconstruction loss.

    Parameters
    ----------
    input_dim : int, default=784
        Dimensionality of the input data (e.g. 28*28 for MNIST).
    latent_dim : int, default=128
        Dimensionality of the bottleneck (encoding).

    Notes
    -----
    Depends on ``mlfromscratch.deep_learning`` sub-package.  Intended
    as a pedagogical reference.

    Examples
    --------
    >>> # ae = Autoencoder(input_dim=784, latent_dim=128)
    >>> # ae.train(X, n_epochs=50)
    """

    def __init__(self, input_dim=784, latent_dim=128):
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.encoder = None
        self.decoder = None
        self.autoencoder = None

    def _build_networks(self):
        """Lazily build encoder, decoder, and autoencoder.

        Imports are deferred so this module can be imported without
        requiring the deep-learning sub-package.
        """
        from mlfromscratch.deep_learning.optimizers import Adam
        from mlfromscratch.deep_learning.loss_functions import SquareLoss
        from mlfromscratch.deep_learning.layers import (
            Dense, Activation, BatchNormalization,
        )
        from mlfromscratch.deep_learning import NeuralNetwork

        optimizer = Adam(learning_rate=0.0002, b1=0.5)
        loss_fn = SquareLoss

        # Encoder
        enc = NeuralNetwork(optimizer=optimizer, loss=loss_fn)
        enc.add(Dense(512, input_shape=(self.input_dim,)))
        enc.add(Activation("leaky_relu"))
        enc.add(BatchNormalization(momentum=0.8))
        enc.add(Dense(256))
        enc.add(Activation("leaky_relu"))
        enc.add(BatchNormalization(momentum=0.8))
        enc.add(Dense(self.latent_dim))

        # Decoder
        dec = NeuralNetwork(optimizer=optimizer, loss=loss_fn)
        dec.add(Dense(256, input_shape=(self.latent_dim,)))
        dec.add(Activation("leaky_relu"))
        dec.add(BatchNormalization(momentum=0.8))
        dec.add(Dense(512))
        dec.add(Activation("leaky_relu"))
        dec.add(BatchNormalization(momentum=0.8))
        dec.add(Dense(self.input_dim))
        dec.add(Activation("tanh"))

        # Combined autoencoder
        ae = NeuralNetwork(optimizer=optimizer, loss=loss_fn)
        ae.layers.extend(enc.layers)
        ae.layers.extend(dec.layers)

        self.encoder = enc
        self.decoder = dec
        self.autoencoder = ae

    def fit(self, X, y=None):
        """Build networks if not already built.

        Parameters
        ----------
        X : np.ndarray
            Training data.
        y : ignored

        Returns
        -------
        self
        """
        if self.autoencoder is None:
            self._build_networks()
        self._fitted = True
        return self

    def train(self, X, n_epochs=100, batch_size=128):
        """Train the autoencoder on data *X*.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, input_dim)
            Training data.  Values should be in ``[-1, 1]``.
        n_epochs : int, default=100
            Number of training epochs.
        batch_size : int, default=128
            Mini-batch size.

        Returns
        -------
        self
        """
        self.fit(X)

        for _epoch in range(n_epochs):
            idx = np.random.randint(0, X.shape[0], batch_size)
            batch = X[idx]
            self.autoencoder.train_on_batch(batch, batch)

        return self

    def encode(self, X):
        """Encode data through the encoder.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, input_dim)

        Returns
        -------
        encoding : np.ndarray of shape (n_samples, latent_dim)
        """
        if self.encoder is None:
            raise RuntimeError("Autoencoder has not been built. Call train() first.")
        return self.encoder.predict(X)

    def decode(self, Z):
        """Decode latent representations.

        Parameters
        ----------
        Z : np.ndarray of shape (n_samples, latent_dim)

        Returns
        -------
        reconstruction : np.ndarray of shape (n_samples, input_dim)
        """
        if self.decoder is None:
            raise RuntimeError("Autoencoder has not been built. Call train() first.")
        return self.decoder.predict(Z)
