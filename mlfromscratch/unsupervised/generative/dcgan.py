"""
mlfromscratch.unsupervised.generative.dcgan
============================================

Deep Convolutional Generative Adversarial Network (DCGAN).
"""

from __future__ import division, print_function

import numpy as np

from mlfromscratch.base.estimator import BaseEstimator


class DCGAN(BaseEstimator):
    """Deep Convolutional Generative Adversarial Network.

    Uses convolutional layers in the discriminator and transposed /
    upsampling convolutional layers in the generator.  Follows the
    guidelines from Radford et al. (2015).

    Parameters
    ----------
    img_shape : tuple of int, default=(1, 28, 28)
        Shape of the input images ``(channels, height, width)``.
    latent_dim : int, default=100
        Dimensionality of the latent noise vector.

    Notes
    -----
    Depends on ``mlfromscratch.deep_learning`` sub-package.  Intended
    as a pedagogical reference.

    Examples
    --------
    >>> # dcgan = DCGAN(img_shape=(1, 28, 28), latent_dim=100)
    >>> # dcgan.train(X, epochs=100)
    """

    def __init__(self, img_shape=(1, 28, 28), latent_dim=100):
        self.img_shape = img_shape
        self.latent_dim = latent_dim
        self.discriminator = None
        self.generator = None
        self.combined = None

    def _build_networks(self):
        """Lazily build generator and discriminator.

        Imports are deferred so this module can be imported without
        requiring the deep-learning sub-package.
        """
        from mlfromscratch.deep_learning.optimizers import Adam
        from mlfromscratch.deep_learning.loss_functions import CrossEntropy
        from mlfromscratch.deep_learning.layers import (
            Dense, Dropout, Flatten, Activation, Reshape,
            BatchNormalization, ZeroPadding2D, Conv2D, UpSampling2D,
        )
        from mlfromscratch.deep_learning import NeuralNetwork

        optimizer = Adam(learning_rate=0.0002, b1=0.5)
        loss_fn = CrossEntropy

        # Generator
        gen = NeuralNetwork(optimizer=optimizer, loss=loss_fn)
        gen.add(Dense(128 * 7 * 7, input_shape=(self.latent_dim,)))
        gen.add(Activation("leaky_relu"))
        gen.add(Reshape((128, 7, 7)))
        gen.add(BatchNormalization(momentum=0.8))
        gen.add(UpSampling2D())
        gen.add(Conv2D(128, filter_shape=(3, 3), padding="same"))
        gen.add(Activation("leaky_relu"))
        gen.add(BatchNormalization(momentum=0.8))
        gen.add(UpSampling2D())
        gen.add(Conv2D(64, filter_shape=(3, 3), padding="same"))
        gen.add(Activation("leaky_relu"))
        gen.add(BatchNormalization(momentum=0.8))
        gen.add(Conv2D(1, filter_shape=(3, 3), padding="same"))
        gen.add(Activation("tanh"))

        # Discriminator
        disc = NeuralNetwork(optimizer=optimizer, loss=loss_fn)
        disc.add(
            Conv2D(
                32,
                filter_shape=(3, 3),
                stride=2,
                input_shape=self.img_shape,
                padding="same",
            )
        )
        disc.add(Activation("leaky_relu"))
        disc.add(Dropout(0.25))
        disc.add(Conv2D(64, filter_shape=(3, 3), stride=2, padding="same"))
        disc.add(ZeroPadding2D(padding=((0, 1), (0, 1))))
        disc.add(Activation("leaky_relu"))
        disc.add(Dropout(0.25))
        disc.add(BatchNormalization(momentum=0.8))
        disc.add(Conv2D(128, filter_shape=(3, 3), stride=2, padding="same"))
        disc.add(Activation("leaky_relu"))
        disc.add(Dropout(0.25))
        disc.add(BatchNormalization(momentum=0.8))
        disc.add(Conv2D(256, filter_shape=(3, 3), stride=1, padding="same"))
        disc.add(Activation("leaky_relu"))
        disc.add(Dropout(0.25))
        disc.add(Flatten())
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
        """Build networks if not already built.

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

    def train(self, X, epochs=100, batch_size=128):
        """Train the DCGAN on data *X*.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, *img_shape)
            Training images.  Pixel values should be in ``[-1, 1]``.
        epochs : int, default=100
            Number of training epochs.
        batch_size : int, default=128
            Mini-batch size.

        Returns
        -------
        self
        """
        self.fit(X)
        half_batch = batch_size // 2

        for epoch in range(epochs):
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

            self.discriminator.train_on_batch(imgs, valid)
            self.discriminator.train_on_batch(gen_imgs, fake)

            self.discriminator.set_trainable(False)
            noise = np.random.normal(0, 1, (batch_size, self.latent_dim))
            valid = np.concatenate(
                (np.ones((batch_size, 1)), np.zeros((batch_size, 1))), axis=1
            )
            self.combined.train_on_batch(noise, valid)

        return self
