"""
mlfromscratch.utils.weights
============================

Centralised weight-initialisation strategies.

The ``1/sqrt(n)`` uniform initialisation was previously copy-pasted across
**eight** files:

1. ``supervised_learning/regression.py`` (lines 58-61)
2. ``supervised_learning/logistic_regression.py`` (lines 26-29)
3. ``supervised_learning/perceptron.py`` (lines 41-43)
4. ``supervised_learning/multilayer_perceptron.py`` (lines 35-41)
5. ``deep_learning/layers.py`` – Dense (lines 62-64)
6. ``deep_learning/layers.py`` – RNN (lines 131-135)
7. ``deep_learning/layers.py`` – Conv2D (lines 231-233)
8. ``unsupervised_learning/restricted_boltzmann_machine.py`` (lines 37-40)

All new model code should use these helpers instead of inlining the
initialisation logic.
"""

from __future__ import division

import math
from typing import Tuple, Union

import numpy as np


def uniform_init(n_features: int, n_outputs: int = 1) -> np.ndarray:
    """Uniform initialisation in ``[-1/sqrt(n), 1/sqrt(n)]``.

    This is the most common initialisation used throughout the codebase
    for linear models, logistic regression and single-layer perceptrons.

    Parameters
    ----------
    n_features : int
        Number of input features (fan-in).
    n_outputs : int, default=1
        Number of output units (fan-out).  When ``n_outputs == 1`` a
        1-D weight vector of shape ``(n_features,)`` is returned.

    Returns
    -------
    W : np.ndarray
        Weight array of shape ``(n_features,)`` or ``(n_features, n_outputs)``.

    Examples
    --------
    >>> W = uniform_init(10)
    >>> W.shape
    (10,)
    >>> W = uniform_init(10, 5)
    >>> W.shape
    (10, 5)
    """
    limit = 1.0 / math.sqrt(n_features)
    if n_outputs == 1:
        return np.random.uniform(-limit, limit, (n_features,))
    return np.random.uniform(-limit, limit, (n_features, n_outputs))


def xavier_init(n_in: int, n_out: int) -> np.ndarray:
    """Glorot / Xavier uniform initialisation.

    Recommended for layers followed by sigmoid or tanh activations.

    .. math:: W \\sim U\\left(-\\sqrt{\\frac{6}{n_{in}+n_{out}}},\\;
             \\sqrt{\\frac{6}{n_{in}+n_{out}}}\\right)

    Parameters
    ----------
    n_in : int
        Number of input units (fan-in).
    n_out : int
        Number of output units (fan-out).

    Returns
    -------
    W : np.ndarray of shape ``(n_in, n_out)``
    """
    limit = math.sqrt(6.0 / (n_in + n_out))
    return np.random.uniform(-limit, limit, (n_in, n_out))


def he_init(n_in: int, n_out: int) -> np.ndarray:
    """He / Kaiming normal initialisation.

    Recommended for layers followed by ReLU-family activations.

    .. math:: W \\sim \\mathcal{N}\\left(0,\\; \\sqrt{\\frac{2}{n_{in}}}\\right)

    Parameters
    ----------
    n_in : int
        Number of input units (fan-in).
    n_out : int
        Number of output units (fan-out).

    Returns
    -------
    W : np.ndarray of shape ``(n_in, n_out)``
    """
    std = math.sqrt(2.0 / n_in)
    return np.random.normal(0.0, std, (n_in, n_out))
