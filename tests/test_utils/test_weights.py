"""
Tests for weight initialisation utilities.
"""

import math

import numpy as np
import pytest

from mlfromscratch.utils.weights import he_init, uniform_init, xavier_init


class TestUniformInit:
    def test_shape_1d(self):
        np.random.seed(42)
        W = uniform_init(10)
        assert W.shape == (10,)

    def test_shape_2d(self):
        np.random.seed(42)
        W = uniform_init(10, 5)
        assert W.shape == (10, 5)

    def test_range_1d(self):
        np.random.seed(42)
        n = 100
        W = uniform_init(n)
        limit = 1.0 / math.sqrt(n)
        assert W.min() >= -limit
        assert W.max() <= limit

    def test_range_2d(self):
        np.random.seed(42)
        n = 100
        W = uniform_init(n, 3)
        limit = 1.0 / math.sqrt(n)
        assert W.min() >= -limit
        assert W.max() <= limit


class TestXavierInit:
    def test_shape(self):
        np.random.seed(42)
        W = xavier_init(10, 5)
        assert W.shape == (10, 5)

    def test_range(self):
        np.random.seed(42)
        n_in, n_out = 100, 50
        W = xavier_init(n_in, n_out)
        limit = math.sqrt(6.0 / (n_in + n_out))
        assert W.min() >= -limit - 1e-10
        assert W.max() <= limit + 1e-10


class TestHeInit:
    def test_shape(self):
        np.random.seed(42)
        W = he_init(10, 5)
        assert W.shape == (10, 5)

    def test_mean_near_zero(self):
        """He init uses normal(0, std), so mean should be near 0 for large arrays."""
        np.random.seed(42)
        W = he_init(1000, 100)
        assert abs(W.mean()) < 0.05

    def test_std(self):
        """He init std should be close to sqrt(2/n_in)."""
        np.random.seed(42)
        n_in = 1000
        W = he_init(n_in, 100)
        expected_std = math.sqrt(2.0 / n_in)
        assert abs(W.std() - expected_std) < 0.01
