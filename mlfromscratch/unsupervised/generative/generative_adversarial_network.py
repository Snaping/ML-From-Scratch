"""
mlfromscratch.unsupervised.generative.generative_adversarial_network
====================================================================

Vanilla Generative Adversarial Network (GAN).
"""

from __future__ import division, print_function

import numpy as np

from mlfromscratch.base.estimator import BaseEstimator


class GAN(BaseEstimator):
    """Generative Adversarial Network with fully-connected generator and
    discriminator.

    The generator maps a latent vector to the data space while the
    discriminator tries to distinguish real samples from generated ones.
    Both networks are trained alternately using the minimax game
    formulation.

    Parameters
    ----------
    img_shape : tuple of int, default=(1, 28, 28)
        Shape of the input images ``(channels, height, width)``.
    latent_dim : int, default=100
        Dimensionality of the latent noise vector fed to the generator.

    Notes
    -----
    This implementation depends on the ``mlfromscratch.deep_learning``
    sub-package (``NeuralNetwork``, ``Adam``, layer primitives, etc.).
    It is intended as a pedagogical reference and is **not** optimised
    for production training.

    Examples
    --------
    >>> # Requires deep_learning sub-package
    >>> # gan = GAN(img_shape=(1, 28, 28), latent_dim=100)
    >>> # gan.train(n_epochs=100, batch_size=64)
    """

    def __init__(self, img_shape=(1, 28, 28), latent_dim=100):
        self.img_shape = img_shape
        self.latent_dim = latent_dim
        self.img_dim = int(np.prod(img_shape))
        self.discriminator = None
        self.generator = None
        self.combined = None

    def _build_networks(self):
        """Lazily build generator, discriminator, and combined model.

        Imports are deferred so that this module can be imported
        without requiring the deep-learning sub-package at import time.
        """
        from mlfromscratch.deep_learning.optimizers import Adam
        from mlfromscratch.deep_learning.loss_functions import CrossEntropy
        from mlfromscratch.deep_learning.layers import (
            Dense, Dropout, Activation, BatchNormalization,
        )
        from mlfromscratch.deep_learning import NeuralNetwork

        optimizer = Adam(learning_rate=0.0002, b1=0.5)
        loss_fn = CrossEntropy

        # Generator
        gen = NeuralNetwork(optimizer=optimizer, loss=loss_fn)
        gen.add(Dense(256, input_shape=(self.latent_dim,)))
        gen.add(Activation("leaky_relu"))
        gen.add(BatchNormalization(momentum=0.8))
        gen.add(Dense(512))
        gen.add(Activation("leaky_relu"))
        gen.add(BatchNormalization(momentum=0.8))
        gen.add(Dense(1024))
        gen.add(Activation("leaky_relu"))
        gen.add(BatchNormalization(momentum=0.8))
        gen.add(Dense(self.img_dim))
        gen.add(Activation("tanh"))

        # Discriminator
        disc = NeuralNetwork(optimizer=optimizer, loss=loss_fn)
        disc.add(Dense(512, input_shape=(self.img_dim,)))
        disc.add(Activation("leaky_relu"))
        disc.add(Dropout(0.5))
        disc.add(Dense(256))
        disc.add(Activation("leaky_relu"))
        disc.add(Dropout(0.5))
        disc.add(Dense(2))
        disc.add(Activation("softmax"))

        # Combined
        combined = NeuralNetwork(optimizer=optimizer, loss=loss_fn)
        combined.layers.extend(gen.layers)
        combined.layers.extend(disc.layers)

        self.generator = gen
        self.discriminator = disc
        self.combined = combined

    def fit(self, X, y=None):
        """Build the networks (no-op if already built).

        Parameters
        ----------
        X : np.ndarray
            Training images.
        y : ignored

        Returns
        -------
        self
        """
        if self.generator is None:
            self._build_networks()
        self._fitted = True
        return self

    def train(self, X, n_epochs=100, batch_size=128):
        """Train the GAN on data *X*.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, *img_shape)
            Training images.  Pixel values should be in ``[-1, 1]``.
        n_epochs : int, default=100
            Number of training epochs.
        batch_size : int, default=128
            Mini-batch size.

        Returns
        -------
        self
        """
        self.fit(X)
        half_batch = batch_size // 2

        for epoch in range(n_epochs):
            # -- Train discriminator --
            self.discriminator.set_trainable(True)
            idx = np.random.randint(0, X.shape[0], half_batch)
            imgs = X[idx]
            noise = np.random.normal(0, 1, (half_batch, self.latent_dim))
            gen_imgs = self.generator.predict(noise)

            valid = np.concatenate(
                (np.ones((half_batch, 1)), np.zeros((half_batch, 1))), axis=1
            )
            fake = np.concatenate(
                (np.zeros((half_batch, 1)), np.ones((half_batch, 1))), axis=1
            )

            d_loss_real, _ = self.discriminator.train_on_batch(imgs, valid)
            d_loss_fake, _ = self.discriminator.train_on_batch(gen_imgs, fake)

            # -- Train generator --
            self.discriminator.set_trainable(False)
            noise = np.random.normal(0, 1, (batch_size, self.latent_dim))
            valid = np.concatenate(
                (np.ones((batch_size, 1)), np.zeros((batch_size, 1))), axis=1
            )
            self.combined.train_on_batch(noise, valid)

        return self
