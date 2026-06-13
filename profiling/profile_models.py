"""cProfile harness for the in-scope mlfromscratch estimators.

For each model we build a small synthetic dataset, profile a ``fit`` followed by
a ``predict`` (or ``transform`` / ``fit_predict``), and print the top cumulative
hotspots. This is an *analysis* tool only - it does not modify any algorithm.

Run from the repository root::

    python profiling/profile_models.py

Datasets are intentionally small but large enough to expose the quadratic
behaviour of the SVM Gram matrix, the DBSCAN neighbour scan, and the KNN
distance loop. See ``profiling/FINDINGS.md`` for the interpretation.
"""
from __future__ import division

import cProfile
import io
import os
import pstats
import sys
import time

import numpy as np

# Allow running directly (``python profiling/profile_models.py``) without an
# editable install by putting the repository root on the path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.datasets import make_blobs, make_classification, make_regression

from mlfromscratch.supervised.regression import (
    ElasticNet,
    Lasso,
    LinearRegression,
    PolynomialRegression,
    Ridge,
)
from mlfromscratch.supervised.classification import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    GaussianNB,
    KNeighborsClassifier,
    LogisticRegression,
    RandomForestClassifier,
    SVC,
)
from mlfromscratch.unsupervised.clustering import DBSCAN, KMeans
from mlfromscratch.unsupervised.dimensionality import PCA

TOP_N = 8


def _standardize(X):
    X = np.asarray(X, dtype=float)
    std = X.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    return (X - X.mean(axis=0)) / std


def _datasets():
    """Build the seeded datasets shared by the model runners."""
    rng = np.random.RandomState(0)

    X_reg, y_reg = make_regression(n_samples=200, n_features=8, noise=5.0,
                                   random_state=0)
    X_reg, y_reg = _standardize(X_reg), _standardize(y_reg)

    X_clf, y_clf = make_classification(
        n_samples=200, n_features=8, n_informative=5, n_redundant=0,
        n_clusters_per_class=1, class_sep=1.5, random_state=0,
    )
    X_clf = _standardize(X_clf)

    # Smaller binary {-1, +1} set for the (quadratic) SVM.
    X_svm, y_svm = make_classification(
        n_samples=120, n_features=6, n_informative=4, n_redundant=0,
        n_clusters_per_class=1, class_sep=2.0, random_state=1,
    )
    X_svm = _standardize(X_svm)
    y_svm = np.where(y_svm == 0, -1, 1)

    X_blob, _ = make_blobs(n_samples=200, centers=3, cluster_std=0.6,
                           random_state=42)

    x_poly = np.linspace(-1.0, 1.0, 200).reshape(-1, 1)
    y_poly = 1.0 + 2.0 * x_poly.ravel() - 1.5 * x_poly.ravel() ** 2

    return dict(
        reg=(X_reg, y_reg), clf=(X_clf, y_clf), svm=(X_svm, y_svm),
        blob=X_blob, poly=(x_poly, y_poly),
    )


def _runners(data):
    """Return ``[(label, callable)]`` where each callable does fit + predict."""
    X_reg, y_reg = data["reg"]
    X_clf, y_clf = data["clf"]
    X_svm, y_svm = data["svm"]
    X_blob = data["blob"]
    x_poly, y_poly = data["poly"]

    def reg_runner(estimator):
        def run():
            np.random.seed(0)
            estimator.fit(X_reg, y_reg)
            estimator.predict(X_reg)
        return run

    def clf_runner(estimator):
        def run():
            np.random.seed(0)
            estimator.fit(X_clf, y_clf)
            estimator.predict(X_clf)
        return run

    return [
        ("LinearRegression (GD)", reg_runner(LinearRegression(max_iter=500, learning_rate=0.01))),
        ("Ridge", reg_runner(Ridge(alpha=1.0, max_iter=500, learning_rate=0.01))),
        ("Lasso", reg_runner(Lasso(alpha=0.5, max_iter=500, learning_rate=0.01))),
        ("ElasticNet", reg_runner(ElasticNet(alpha=0.5, max_iter=500, learning_rate=0.01))),
        ("PolynomialRegression", lambda: (np.random.seed(0),
                                          PolynomialRegression(degree=3, max_iter=500,
                                                               learning_rate=0.005).fit(x_poly, y_poly).predict(x_poly))),
        ("LogisticRegression", clf_runner(LogisticRegression(learning_rate=0.01, max_iter=500))),
        ("DecisionTreeClassifier", clf_runner(DecisionTreeClassifier(max_depth=8))),
        ("DecisionTreeRegressor", reg_runner(DecisionTreeRegressor(max_depth=8))),
        ("RandomForestClassifier", clf_runner(RandomForestClassifier(n_estimators=10, max_depth=8))),
        ("GaussianNB", clf_runner(GaussianNB())),
        ("KNeighborsClassifier", clf_runner(KNeighborsClassifier(n_neighbors=5))),
        ("SVC (rbf)", lambda: (SVC(kernel="rbf", C=1.0).fit(X_svm, y_svm).predict(X_svm))),
        ("KMeans", lambda: (np.random.seed(0), KMeans(n_clusters=3, max_iter=100).fit(X_blob).predict(X_blob))),
        ("DBSCAN", lambda: DBSCAN(eps=0.6, min_samples=5).fit_predict(X_blob)),
        ("PCA", lambda: PCA(n_components=3).fit_transform(X_reg)),
    ]


def _profile(label, run):
    profiler = cProfile.Profile()
    start = time.perf_counter()
    profiler.enable()
    run()
    profiler.disable()
    elapsed = time.perf_counter() - start

    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream)
    stats.sort_stats(pstats.SortKey.CUMULATIVE)

    print("=" * 78)
    print("%-26s total wall time: %8.2f ms" % (label, elapsed * 1e3))
    print("-" * 78)
    stats.print_stats(TOP_N)
    # Trim pstats' own header noise; keep the per-function table.
    for line in stream.getvalue().splitlines():
        if "ncalls" in line or ("function calls" in line):
            print(line.strip())
        elif line.strip() and not line.startswith("   Ordered")\
                and "Random listing order" not in line:
            print(line)
    print()


def main():
    data = _datasets()
    print("Profiling %d in-scope models (top %d cumulative hotspots each).\n"
          % (len(_runners(data)), TOP_N))
    for label, run in _runners(data):
        try:
            _profile(label, run)
        except Exception as exc:  # pragma: no cover - diagnostic harness
            print("!! %s failed: %s: %s\n" % (label, type(exc).__name__, exc))


if __name__ == "__main__":
    main()
