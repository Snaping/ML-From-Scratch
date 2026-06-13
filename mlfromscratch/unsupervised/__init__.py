"""
mlfromscratch.unsupervised
==========================

Unsupervised learning algorithms: clustering, dimensionality reduction,
association rule mining, and generative models.
"""

from mlfromscratch.unsupervised.clustering import (
    DBSCAN,
    GaussianMixtureModel,
    KMeans,
    PAM,
)
from mlfromscratch.unsupervised.dimensionality import PCA
from mlfromscratch.unsupervised.association import Apriori, FPGrowth
from mlfromscratch.unsupervised.generative import (
    Autoencoder,
    DCGAN,
    GAN,
    RBM,
)

__all__ = [
    # Clustering
    "DBSCAN",
    "GaussianMixtureModel",
    "KMeans",
    "PAM",
    # Dimensionality reduction
    "PCA",
    # Association
    "Apriori",
    "FPGrowth",
    # Generative
    "Autoencoder",
    "DCGAN",
    "GAN",
    "RBM",
]
