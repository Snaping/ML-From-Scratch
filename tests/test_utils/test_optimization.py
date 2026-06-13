"""Tests for the loop-level first-order optimizers."""
import numpy as np

from mlfromscratch.utils.optimization import (
    GradientDescentOptimizer,
    SGDOptimizer,
)


def test_gradient_descent_minimises_quadratic():
    target = np.array([3.0, -2.0, 5.0])

    def grad(w):
        return 2.0 * (w - target)

    def loss(w):
        return float(np.sum((w - target) ** 2))

    opt = GradientDescentOptimizer(learning_rate=0.1, max_iter=200)
    w = opt.optimize(np.zeros(3), grad, loss)

    assert np.allclose(w, target, atol=1e-3)
    assert len(opt.loss_history_) == 200
    # Loss should be (weakly) decreasing throughout.
    history = np.array(opt.loss_history_)
    assert np.all(np.diff(history) <= 1e-9)


def test_gradient_descent_without_loss_func():
    opt = GradientDescentOptimizer(learning_rate=0.1, max_iter=50)
    w = opt.optimize(np.array([10.0]), lambda w: 2.0 * w)
    assert opt.loss_history_ == []
    assert abs(w[0]) < 1.0


def test_sgd_reduces_linear_regression_loss():
    rng = np.random.RandomState(0)
    X = rng.randn(60, 3)
    true_w = np.array([1.5, -2.0, 0.5])
    y = X.dot(true_w)

    def grad(w, X_batch, y_batch):
        residual = X_batch.dot(w) - y_batch
        return X_batch.T.dot(residual) / len(y_batch)

    def loss(w):
        return float(np.mean((X.dot(w) - y) ** 2))

    w0 = np.zeros(3)
    opt = SGDOptimizer(learning_rate=0.05, max_iter=300, batch_size=8)
    w = opt.optimize(w0, X, y, grad)

    assert loss(w) < loss(w0)
    assert np.allclose(w, true_w, atol=0.1)
