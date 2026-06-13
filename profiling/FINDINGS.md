# Profiling findings

Bottleneck analysis for the in-scope `mlfromscratch` estimators. This is an
**analysis-only** document: no algorithm was modified as part of this pass. The
goal is to record *where* time goes and *why*, so a later optimisation pass has
a map to work from.

## Method

`profiling/profile_models.py` builds a small seeded synthetic dataset per model
and runs `cProfile` over a `fit` followed by a `predict` / `transform` /
`fit_predict`, sorting by cumulative time and printing the top hotspots. Dataset
sizes are deliberately modest but large enough to expose quadratic behaviour:

| Model group              | n_samples | n_features | notes                         |
|--------------------------|-----------|------------|-------------------------------|
| regression (GD + trees)  | 200       | 8          | features standardised for GD  |
| classification (general) | 200       | 8          | standardised, 2 classes       |
| SVM                      | 120       | 6          | labels in `{-1, +1}`          |
| KMeans / DBSCAN          | 200       | 2          | 3 gaussian blobs              |
| PolynomialRegression     | 200       | 1          | cubic target                  |

Absolute timings below are from one Windows / CPython run and are
machine-dependent; the **call counts** and **relative ordering** are the stable,
portable signal. Re-run with `python profiling/profile_models.py`.

## Wall-time ranking (one representative run)

| Model                    | wall time | dominant cost                                   |
|--------------------------|----------:|-------------------------------------------------|
| DecisionTreeRegressor    | ~1900 ms  | recursive split search + variance recompute     |
| RandomForestClassifier   | ~1670 ms  | 10x decision-tree builds                         |
| DecisionTreeClassifier   | ~640 ms   | recursive split search + entropy recompute      |
| KNeighborsClassifier     | ~400 ms   | O(n_test x n_train) Python distance loop         |
| SVC (rbf)                | ~195 ms   | O(n^2) Python Gram-matrix double loop            |
| DBSCAN                   | ~170 ms   | O(n^2) neighbour scan                            |
| GaussianNB               | ~26 ms    | scalar `math.exp` per (sample x class x feature) |
| LinearRegression (GD)    | ~26 ms    | `max_iter` vectorised dot products               |
| Ridge / ElasticNet       | ~24 ms    | as LinearRegression + penalty gradient           |
| Lasso                    | ~19 ms    | as above + per-row normalise in fit/predict      |
| PolynomialRegression     | ~18 ms    | GD on expanded features                          |
| LogisticRegression       | ~15 ms    | `max_iter` vectorised sigmoid + dot              |
| KMeans                   | ~13 ms    | per-sample nearest-centroid Python loop          |
| PCA                      | ~0.5 ms   | single `np.linalg.eigh` (already optimal)        |

## Per-model analysis

### Decision trees (and Random Forest) — the dominant cost

`mlfromscratch/supervised/classification/decision_tree.py:68` (`_build_tree`)
does an exhaustive split search: for every node it loops over each feature and
every **unique value** of that feature as a candidate threshold, and for each
candidate calls the impurity function. The profiler shows the impurity routine
called thousands of times per fit and accounting for the bulk of the runtime:

- Classifier: ~16,600 calls to `calculate_entropy`
  (`mlfromscratch/utils/data_operation.py:7`), ~0.52 s cumulative, via
  `_calculate_information_gain` (`decision_tree.py:146`).
- Regressor: same structure through `_calculate_variance_reduction`
  (`decision_tree.py:170`); slower because a continuous target produces far more
  unique thresholds (hence more candidate splits and deeper recursion).

Complexity is roughly `O(n_features x n_unique_values x n_samples)` **per node**,
and the impurity is recomputed from scratch for every candidate threshold rather
than updated incrementally as the split point moves. `_divide_on_feature`
(`decision_tree.py:28`) also materialises two boolean-masked copies of the data
per candidate. `RandomForestClassifier` simply multiplies this by `n_estimators`
(`mlfromscratch/supervised/classification/random_forest.py:49`).

*Optimisation directions (not applied):* sort each feature once and sweep the
threshold with running class counts / running sum-of-squares (incremental
impurity); presort features; cap candidate thresholds.

### KNeighborsClassifier — O(n_test x n_train) Python loop

`mlfromscratch/supervised/classification/knn.py:40` (`predict`) computes, for
each test sample, a Python list comprehension of `euclidean_distance` over every
stored training row. The profiler shows ~40,000 calls (= 200 x 200) to
`euclidean_distance` (`mlfromscratch/utils/data_operation.py:40`) taking the
majority of the time. Each call pays Python-call + small-array overhead.

*Optimisation direction (not applied):* a single vectorised distance matrix
(`scipy.spatial.distance.cdist` or a broadcasting `((X[:,None]-Xtr)**2).sum(-1)`)
plus `np.argpartition` for the top-k.

### SVC — O(n^2) Python Gram matrix

`mlfromscratch/supervised/classification/svm.py:65` (`fit`) builds the kernel
(Gram) matrix with an explicit Python double loop over all sample pairs
(`svm.py:78-81`). The profiler shows ~18,600 calls to the kernel closure
(`mlfromscratch/utils/kernels.py:17`); for n=120 the Gram matrix alone is
120 x 120 = 14,400 of those. `predict` (`svm.py:118`) adds another Python loop
over support vectors per sample. This is `O(n^2)` in Python before the QP solver
even runs, and will dominate well before the cvxopt solve does on larger n.

*Optimisation direction (not applied):* vectorise the kernel (e.g. RBF via the
squared-distance matrix) to build the Gram matrix in one numpy expression.

### DBSCAN — O(n^2) neighbour scan

`mlfromscratch/unsupervised/clustering/dbscan.py:43` (`_get_neighbors`) scans all
n samples for each query point; `_expand_cluster` (`dbscan.py:53`) calls it again
for every newly visited point. The profiler shows ~39,800 calls (= 200 x 199) to
`euclidean_distance` (`data_operation.py:40`). Overall `O(n^2)` distance
computations, all in Python.

*Optimisation direction (not applied):* a spatial index (KD-tree / ball-tree) or
a single vectorised pairwise-distance matrix to find neighbours in bulk.

### GaussianNB — scalar math in the likelihood

`mlfromscratch/supervised/classification/naive_bayes.py:39`
(`_calculate_likelihood`) uses scalar `math.exp` / `math.sqrt` and is invoked
once per (test sample x class x feature) inside Python loops in `_classify`.
Cheap at this scale, but it is pure-Python scalar work that would vectorise
cleanly over samples and features.

### Gradient-descent linear models — vectorised, `max_iter`-bound

`LinearRegression` / `Ridge` / `Lasso` / `ElasticNet` / `PolynomialRegression`
all run through `LinearModelGD.fit`
(`mlfromscratch/supervised/regression/_base.py:53`) and the loop in
`GradientDescentOptimizer.optimize`
(`mlfromscratch/utils/optimization.py:34`). Each iteration is already a couple of
vectorised `X.dot(w)` products (`O(n x d)`), so total cost is
`O(max_iter x n x d)` with no Python inner loop — no single hotspot, just the
iteration count.

Two minor, accurate notes:

- The bias column is added **once** via `np.insert` before the loop
  (`_base.py:55`), *not* per iteration. (The original planning note about a
  "per-iteration `np.insert`" does not match the actual code path; the profiler
  shows `np.insert` called twice per fit — once in `fit`, once in `predict`.)
- `loss_func` is evaluated every iteration purely to record
  `loss_history_`/`training_errors_` (`optimization.py:55`), doing one extra
  `X.dot(w)` per step. Skipping or thinning this history would shave the loop
  cost with no effect on the fitted weights.

`Lasso`/`ElasticNet` additionally re-run `normalize(polynomial_features(...))` in
both `fit` and `predict` (a preserved quirk of the original implementation).

### KMeans — per-sample Python assignment loop

`_closest_centroid` (`mlfromscratch/unsupervised/clustering/k_means.py:43`) is a
Python loop over centroids called once per sample per iteration. Modest here
(k=3), but it would vectorise to a single distance-matrix + `argmin`.

### PCA — already optimal

`mlfromscratch/unsupervised/dimensionality/pca.py:35` (`fit`) is a single
`np.linalg.eigh` on the covariance matrix (~0.5 ms). No Python hotspot; nothing
to do.

## Summary

The genuine algorithmic bottlenecks, in priority order, are: (1) the decision
tree split search (recompute-from-scratch impurity over every unique threshold),
which also dominates Random Forest; (2) the three `O(n^2)` Python loops in KNN,
SVC, and DBSCAN. The gradient-descent models, GaussianNB, KMeans, and PCA are
not bottlenecks at these sizes. No code was changed in this pass.
