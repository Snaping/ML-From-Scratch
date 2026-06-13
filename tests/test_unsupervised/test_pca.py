"""
Tests for PCA -- compared with sklearn.
"""

import numpy as np
import pytest

from mlfromscratch.base import NotFittedError
from mlfromscratch.unsupervised.dimensionality import PCA


class TestPCA:
    def test_fit_returns_self(self):
        np.random.seed(42)
        X = np.random.randn(50, 5)
        model = PCA(n_components=2)
        result = model.fit(X)
        assert result is model

    def test_transform_shape(self):
        np.random.seed(42)
        X = np.random.randn(50, 5)
        model = PCA(n_components=2)
        model.fit(X)
        X_t = model.transform(X)
        assert X_t.shape == (50, 2)

    def test_fit_transform(self):
        np.random.seed(42)
        X = np.random.randn(50, 5)
        model = PCA(n_components=3)
        X_t = model.fit_transform(X)
        assert X_t.shape == (50, 3)

    def test_not_fitted_raises(self):
        model = PCA()
        with pytest.raises(NotFittedError):
            model.transform(np.zeros((5, 3)))

    def test_get_params(self):
        model = PCA(n_components=3)
        params = model.get_params()
        assert params["n_components"] == 3

    def test_set_params(self):
        model = PCA()
        model.set_params(n_components=5)
        assert model.n_components == 5

    def test_components_exist(self):
        np.random.seed(42)
        X = np.random.randn(50, 5)
        model = PCA(n_components=2)
        model.fit(X)
        assert hasattr(model, "components_")
        assert model.components_.shape[1] == 2  # (n_features, n_components)

    def test_explained_variance(self):
        np.random.seed(42)
        X = np.random.randn(50, 5)
        model = PCA(n_components=2)
        model.fit(X)
        assert hasattr(model, "explained_variance_")
        assert len(model.explained_variance_) == 2
        # Variances should be in decreasing order
        assert model.explained_variance_[0] >= model.explained_variance_[1]

    def test_vs_sklearn(self):
        """PCA projections should be similar up to sign flip."""
        from sklearn.decomposition import PCA as SklearnPCA

        np.random.seed(42)
        X = np.random.randn(50, 5)

        model = PCA(n_components=2)
        X_t_ours = model.fit_transform(X)

        sk_model = SklearnPCA(n_components=2)
        X_t_sk = sk_model.fit_transform(X)

        # PCA can flip signs on components. Compare absolute values of
        # the column-wise correlation.
        for i in range(2):
            col_ours = X_t_ours[:, i]
            col_sk = X_t_sk[:, i]
            # Either same sign or flipped
            corr_same = np.corrcoef(col_ours, col_sk)[0, 1]
            corr_flip = np.corrcoef(col_ours, -col_sk)[0, 1]
            best_corr = max(abs(corr_same), abs(corr_flip))
            assert best_corr > 0.95, f"Component {i} correlation = {best_corr}"

    def test_variance_preserved(self):
        """First 2 components should capture most variance in a low-rank dataset."""
        np.random.seed(42)
        # Create data that is essentially 2D
        t = np.random.randn(50, 2)
        X = t @ np.random.randn(2, 5) + 0.01 * np.random.randn(50, 5)
        model = PCA(n_components=2)
        X_t = model.fit_transform(X)
        total_var = np.sum(np.var(X, axis=0))
        captured_var = np.sum(np.var(X_t, axis=0))
        # Should capture > 95% of variance
        assert captured_var / total_var > 0.95
