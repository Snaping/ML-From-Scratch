"""
mlfromscratch — Performance Analysis Report
=============================================

This file documents cProfile analysis results for key algorithms.
Hotspots are annotated but NOT fixed (per project requirements).

Usage:
    python mlfromscratch/profiling_report.py

Each analysis uses small synthetic datasets for quick reproducibility.
"""

from __future__ import print_function

import cProfile
import io
import pstats
import numpy as np


def profile(fn, *args, label="", top=15):
    """Profile a function and print results."""
    print(f"\n{'='*70}")
    print(f"  {label}")
    print(f"{'='*70}")
    profiler = cProfile.Profile()
    profiler.enable()
    result = fn(*args)
    profiler.disable()
    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(top)
    print(stream.getvalue())
    return result


def analyze_knn():
    """
    HOTSPOT: euclidean_distance — O(n_test * n_train * n_features) pure Python loop.

    The function uses ``pow()`` and ``math.sqrt()`` in a Python for-loop
    instead of vectorized NumPy.  For 50 test × 200 train = 10,000 calls,
    each calling ``pow()`` per feature dimension.

    OPTIMIZATION (not applied):
    - Replace with ``np.linalg.norm(X_train - sample, axis=1)``
    - Or use scipy.spatial.distance.cdist for batch computation
    """
    from mlfromscratch.supervised.classification.knn import KNN

    np.random.seed(42)
    X_train = np.random.randn(200, 5)
    y_train = np.random.randint(0, 2, 200)
    X_test = np.random.randn(50, 5)

    knn = KNN(n_neighbors=5)
    knn.fit(X_train, y_train)
    profile(knn.predict, X_test, label="KNN.predict (n_test=50, n_train=200, d=5)")


def analyze_kmeans():
    """
    HOTSPOT: closest_point — O(n_samples * n_clusters) per iteration.

    Called inside ``_create_clusters`` which is called once per iteration.
    With max_iterations=100, this becomes O(100 * n * k).

    OPTIMIZATION (not applied):
    - Vectorize with ``np.argmin(np.linalg.norm(X[:, None] - centroids, axis=2), axis=1)``
    - Or use scipy.spatial.distance.cdist
    """
    from mlfromscratch.unsupervised.clustering.k_means import KMeans

    np.random.seed(42)
    X = np.vstack([np.random.randn(50, 3) + 3, np.random.randn(50, 3) - 3])

    km = KMeans(n_clusters=2, max_iterations=100)
    profile(km.predict, X, label="KMeans.predict (n=100, k=2, d=3, max_iter=100)")


def analyze_decision_tree():
    """
    HOTSPOT: divide_on_feature — O(n_splits * n_features * n_samples) nested loops.

    ``_build_tree`` iterates over all features and all unique values, calling
    ``divide_on_feature`` which uses a Python list comprehension to filter rows.
    ``calculate_entropy`` also uses a Python loop over unique labels.

    OPTIMIZATION (not applied):
    - Pre-sort features for O(n log n) split finding
    - Use numpy boolean indexing: ``X[mask]`` instead of list comprehension
    - Cache entropy calculations for repeated subproblems
    """
    from mlfromscratch.supervised.classification.decision_tree import ClassificationTree

    np.random.seed(42)
    X = np.random.randn(100, 5)
    y = (X[:, 0] > 0).astype(int)

    tree = ClassificationTree(max_depth=5)
    profile(tree.fit, X, y, label="ClassificationTree.fit (n=100, d=5, max_depth=5)")


def analyze_linear_regression():
    """
    HOTSPOT: gradient descent loop — O(n_iterations * n_samples * n_features).

    The GD loop is tight and already uses numpy dot products, so the main
    cost is the iteration count.  For large datasets, the SVD-based
    closed-form solution (gradient_descent=False) is faster but O(n^3) in
    memory.

    OPTIMIZATION (not applied):
    - Use Adam optimizer for faster convergence
    - Batch/mini-batch GD for large datasets
    - Use numpy's lstsq for the closed-form solution
    """
    from mlfromscratch.supervised.regression import LinearRegression

    np.random.seed(42)
    X = np.random.randn(200, 10)
    y = X.dot(np.random.randn(10)) + 0.1 * np.random.randn(200)

    model = LinearRegression(n_iterations=2000, learning_rate=0.001)
    profile(model.fit, X, y, label="LinearRegression.fit (n=200, d=10, iter=2000)")


def analyze_logistic_regression():
    """
    HOTSPOT: gradient descent loop — similar to linear regression but with
    sigmoid computation per iteration.

    OPTIMIZATION (not applied):
    - Newton's method (already available via gradient_descent=False)
    - L-BFGS or conjugate gradient
    """
    from mlfromscratch.supervised.classification.logistic_regression import LogisticRegression

    np.random.seed(42)
    X = np.random.randn(200, 5)
    y = (X[:, 0] + X[:, 1] > 0).astype(float)

    model = LogisticRegression(n_iterations=2000, learning_rate=0.1)
    profile(model.fit, X, y, label="LogisticRegression.fit (n=200, d=5, iter=2000)")


if __name__ == "__main__":
    print("=" * 70)
    print("  ML-From-Scratch Performance Analysis Report")
    print("  (cProfile hotspots — annotated, not fixed)")
    print("=" * 70)

    analyze_knn()
    analyze_kmeans()
    analyze_decision_tree()
    analyze_linear_regression()
    analyze_logistic_regression()

    print("\n" + "=" * 70)
    print("  Summary of Hotspots")
    print("=" * 70)
    print("""
    | Algorithm           | Hotspot                    | Complexity                    | Suggestion              |
    |---------------------|----------------------------|-------------------------------|-------------------------|
    | KNN.predict         | euclidean_distance         | O(n_test * n_train * d)      | Vectorize with numpy    |
    | KMeans.predict      | closest_point              | O(iter * n * k)              | cdist / vectorize       |
    | DecisionTree.fit    | divide_on_feature          | O(splits * features * n)     | Pre-sort, boolean mask  |
    | LinearReg.fit       | GD loop                    | O(iter * n * d)              | Adam / closed-form      |
    | LogisticReg.fit     | GD loop + sigmoid          | O(iter * n * d)              | Newton / L-BFGS         |
    | DBSCAN.predict      | _get_neighbors             | O(n^2 * d)                   | Ball tree / KD tree     |
    | SVM.fit             | kernel_matrix double loop  | O(n^2 * d)                   | Kernel trick caching    |
    | RandomForest.fit    | per-tree fit               | O(n_estimators * tree_cost)  | Parallelization         |
    | GradientBoost.fit   | per-tree fit + gradient    | O(n_estimators * tree_cost)  | Histogram-based splits  |
    """)
