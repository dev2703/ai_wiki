# Clustering and Mixtures
> Scope: k-means, Gaussian mixtures and EM, hierarchical, density-based and spectral clustering, plus internal and external evaluation with scikit-learn defaults · **Related:** [README.md](README.md) · [dim_reduction.md](dim_reduction.md) · [instance_bayes.md](instance_bayes.md) · [metrics.md](metrics.md) · **Source:** Classic ML foundations

### k-Means and Initialization

**What:** Lloyd's algorithm alternates assigning each point to its nearest centroid and recomputing each centroid as the cluster mean, monotonically decreasing the within-cluster sum of squares (inertia). The objective is non-convex, so the result depends on initialisation; k-means++ seeds centres proportionally to squared distance from those already chosen.

**Why/When:** Fast default for vector quantisation, customer segmentation and codebook learning (including product quantisation) on roughly spherical, similar-size clusters.

**Key eq:**

$$J=\sum_{i=1}^{n}\Vert x_i-\mu_{c_i}\Vert_2^2,\qquad \mu_j=\frac{1}{\lvert C_j\rvert}\sum_{x_i\in C_j}x_i,\qquad P(\text{seed}=x)\propto D(x)^2$$

**Example:**

```python
import numpy as np
x = np.array([0., 1, 10, 11, 20, 21])
def lloyd(c):
    for _ in range(20):
        a = np.abs(x[:, None] - c[None]).argmin(1)           # assign
        c = np.array([x[a == j].mean() if (a == j).any() else c[j] for j in range(3)])  # update
    return c.tolist(), float(((x - c[a]) ** 2).sum())
print(lloyd(np.array([0., 1, 10])))                          # ([0.0, 1.0, 15.5], 101.0)  bad init: two centres share one cluster
print(lloyd(np.array([0., 10, 20])))                         # ([0.5, 10.5, 20.5], 1.5)  good init: global optimum
```

**Gotchas & Edge Cases:**

- **Local optima are the norm:** the same data reaches inertia 101.0 or 1.5 depending on the start. `n_init` controls restarts: `KMeans(n_init='auto')` (default since scikit-learn 1.4) runs 1 start with `init='k-means++'` and 10 with `init='random'`; older versions defaulted to 10 and warned on the change. Raise `n_init` for small data.
- **k-means++ guarantee:** expected inertia is within $O(\log k)$ of optimal, but a single seeding can still be unlucky; the greedy variant in scikit-learn samples several candidates per step.
- **Implicit model:** hard assignment, isotropic equal-variance spherical clusters, Voronoi (linear) boundaries and sensitivity to scale. Elongated, unequal-size or nested clusters are split incorrectly; use a GMM with `covariance_type='full'` or a density method.
- **Inertia is not comparable:** it decreases monotonically with $k$ and with feature scaling, so the elbow is ambiguous; compare silhouette, gap statistics or stability instead, and standardise features first.
- **Outliers pull centroids:** a mean is not robust; use k-medoids or trim outliers. Centroids need not be data points and are meaningless for categorical data (use k-modes).
- **Empty clusters:** scikit-learn relocates an empty cluster's centre to the point farthest from its centre; naive code leaves a stale centroid, as the `else c[j]` branch above does.
- **Convergence:** `tol=1e-4` is relative to the Frobenius norm of centre movement and `max_iter=300`; `algorithm='elkan'` uses the triangle inequality for speed at higher memory. `MiniBatchKMeans` (`batch_size=1024`) is faster but gives higher inertia and noisier centres.
- **High dimensions:** Euclidean distances concentrate; running PCA first can help but check that it does not remove the cluster signal. For cosine similarity, L2-normalise rows (spherical k-means) and re-normalise centroids.
- **Labels are arbitrary:** cluster ids permute across runs, so compare with ARI, never with label equality.

**See:** [Distance Metrics](instance_bayes.md#distance-metrics) · [Curse of Dimensionality](instance_bayes.md#curse-of-dimensionality) · [Feature Scaling and Encoding](ml_fundamentals.md#feature-scaling-and-encoding) · [Gaussian Mixture Models and EM](#gaussian-mixture-models-and-em) · [Clustering Evaluation Metrics](#clustering-evaluation-metrics) · [Monte Carlo and Importance Sampling](../00_math/probability_stats.md#monte-carlo-and-importance-sampling) · **Learn more:** [Wikipedia: k-means](https://en.wikipedia.org/wiki/K-means_clustering) · [Wikipedia: k-means++](https://en.wikipedia.org/wiki/K-means%2B%2B) · [scikit-learn clustering](https://scikit-learn.org/stable/modules/clustering.html)

---

### Gaussian Mixture Models and EM

**What:** A GMM models the density as $\sum_k\pi_k\mathcal N(x\mid\mu_k,\Sigma_k)$. Expectation-maximisation alternates computing responsibilities (soft assignments) and re-estimating weights, means and covariances; each iteration cannot decrease the likelihood, but only a local maximum is guaranteed.

**Why/When:** Soft clustering, density estimation, anomaly scoring and initialising other probabilistic models; k-means is its hard-assignment, equal-spherical-covariance limit.

**Key eq:**

$$r_{ik}=\frac{\pi_k \mathcal N(x_i\mid\mu_k,\Sigma_k)}{\sum_j\pi_j \mathcal N(x_i\mid\mu_j,\Sigma_j)},\qquad \mu_k=\frac{\sum_ir_{ik}x_i}{\sum_ir_{ik}},\qquad \pi_k=\frac{1}{n}\sum_ir_{ik}$$

**Example:**

```python
import numpy as np
x = np.array([-2.1, -1.9, -2.0, -1.6, 1.8, 2.2, 2.0, 2.4]); mu = np.array([-1., 1.]); var = np.ones(2); pi = np.ones(2) / 2
N = lambda x, m, v: np.exp(-(x[:, None] - m) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v)
for it in range(4):
    p = pi * N(x, mu, var); ll = np.log(p.sum(1)).sum(); r = p / p.sum(1, keepdims=True)   # E-step
    nk = r.sum(0); mu = (r * x[:, None]).sum(0) / nk                                      # M-step
    var = (r * (x[:, None] - mu) ** 2).sum(0) / nk; pi = nk / len(x)
    print(it, round(ll, 4), mu.round(3).tolist(), var.round(3).tolist())
# 0 -16.9461 [-1.838, 2.01] [0.28, 0.4] | 1 -9.0896 [-1.9, 2.1] [0.035, 0.05] | 2 -4.2004 [-1.9, 2.1] [0.035, 0.05] | 3 -4.2004 [-1.9, 2.1] [0.035, 0.05]
```

**Gotchas & Edge Cases:**

- **Likelihood singularities:** a component centred on one point can shrink its variance to 0 and send the likelihood to $+\infty$, so the MLE does not exist. `GaussianMixture(reg_covar=1e-6)` adds that value to every covariance diagonal; it fails with an ill-defined covariance error when a component has fewer effective points than dimensions.
- **`covariance_type` trades flexibility for parameters:** `'full'` (default) has $d(d+1)/2$ per component, `'tied'` one shared matrix, `'diag'` $d$ per component and `'spherical'` one scalar. With $k$ components the full model has $kd+kd(d+1)/2+k-1$ parameters, which is why `'full'` needs $n\gg d^2$.
- **Local optima and defaults:** `n_init=1`, `init_params='kmeans'`, `max_iter=100` and `tol=1e-3` (on the per-sample lower bound) are the defaults, so `ConvergenceWarning` is common (always check `converged_`). Increase `n_init` and `max_iter`.
- **Label switching:** the likelihood is symmetric under component permutations ($k!$ equivalent solutions), so component indices are arbitrary across fits.
- **Model selection:** call `.bic(X)` and `.aic(X)` (lower is better) over $k$ and `covariance_type`. BIC penalises more heavily and is usually preferred. `BayesianGaussianMixture` with a Dirichlet-process prior shrinks unused weights to near 0 instead of selecting $k$.
- **`score` is a mean:** `score(X)` returns the **average** log-likelihood per sample, `score_samples` the per-sample log density (not a probability, and can be positive), and `predict_proba` the responsibilities.
- **Compute in log space:** responsibilities use log-sum-exp; in high dimension $\mathcal N(\cdot)$ underflows to 0 and the naive ratio becomes $0/0$ (see [Log-Space Arithmetic and Log-Sum-Exp](../00_math/calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp)).
- **Monotone but not global:** EM increases the likelihood each step (Jensen, via the evidence lower bound), yet it can stall on a saddle or a plateau. The log-likelihood printed above is evaluated before each M-step.
- **Gaussian assumptions:** heavy tails and outliers inflate covariances; use Student-t mixtures or a background component. Not suitable for categorical features without a different emission model.

**See:** [MLE and MAP](../00_math/probability_stats.md#mle-and-map) · [Jensens Inequality and Concentration Bounds](../00_math/probability_stats.md#jensens-inequality-and-concentration-bounds) · [KL Divergence](../00_math/information_theory.md#kl-divergence) · [k-Means and Initialization](#k-means-and-initialization) · [Generative vs Discriminative Classifiers](instance_bayes.md#generative-vs-discriminative-classifiers) · [Sparse Mixture of Experts](../03_transformers/moe.md#sparse-mixture-of-experts) · **Learn more:** [scikit-learn mixture models](https://scikit-learn.org/stable/modules/mixture.html) · [Wikipedia: EM algorithm](https://en.wikipedia.org/wiki/Expectation%E2%80%93maximization_algorithm)

---

### Hierarchical Clustering

**What:** Agglomerative clustering starts with every point alone and repeatedly merges the closest pair of clusters, producing a dendrogram. The linkage defines cluster distance: single (min) chains, complete (max) forms compact groups, average is a compromise, and Ward merges the pair that least increases within-cluster variance.

**Why/When:** Exploratory structure at many scales, taxonomies, and cases where $k$ is unknown or a dendrogram is wanted.

**Key eq:**

$$d_{\mathrm{single}}=\min_{a\in A,b\in B}d(a,b),\quad d_{\mathrm{complete}}=\max_{a\in A,b\in B}d(a,b),\quad \Delta_{\mathrm{Ward}}=\frac{n_An_B}{n_A+n_B}\Vert\mu_A-\mu_B\Vert_2^2$$

**Example:**

```python
import numpy as np
x = np.array([0., 1, 2, 3, 4, 7.5])
def agglo(link):
    cl, hs = [[i] for i in range(6)], []
    d = lambda a, b: link([abs(x[i] - x[j]) for i in a for j in b])
    while len(cl) > 1:
        i, j = min(((i, j) for i in range(len(cl)) for j in range(i)), key=lambda p: d(cl[p[0]], cl[p[1]]))
        hs.append(float(d(cl[i], cl[j]))); cl[j] += cl.pop(i)
    return hs
print(agglo(min), agglo(max))                                # [1.0, 1.0, 1.0, 1.0, 3.5] [1.0, 1.0, 2.0, 4.0, 7.5]  single chains
print(agglo(lambda v: sum(v) / len(v)))                      # [1.0, 1.0, 1.5, 2.5, 5.5]  average
```

**Gotchas & Edge Cases:**

- **Chaining:** single linkage joins a chain of points one by one (merge heights stay 1.0) and attaches the distant point at 3.5, whereas complete linkage inflates heights to 4.0 and 7.5. Merge heights are on different scales per linkage, so a cut threshold is not transferable.
- **Ward needs Euclidean data:** `AgglomerativeClustering(linkage='ward')` (the default) only supports `metric='euclidean'`. SciPy's `ward` reports height $\sqrt{2\Delta_{\mathrm{Ward}}}$ rather than the variance increase.
- **Centroid and median linkage can invert:** SciPy's `centroid`/`median` can produce a later merge at a smaller height (non-monotone dendrogram), which makes cuts ambiguous; scikit-learn does not offer them.
- **SciPy distance input trap:** `scipy.cluster.hierarchy.linkage` given a square distance matrix treats its rows as feature vectors (emitting a `ClusterWarning` rather than raising); pass the condensed form from `squareform` or `pdist`. The `affinity` argument of scikit-learn's estimator was renamed `metric` and removed in 1.4.
- **Cost:** naive agglomeration is $O(n^3)$ time, optimised $O(n^2\log n)$, and $O(n^2)$ memory for the distance matrix, so it is practical up to about $10^4$ points. Sparse `connectivity` graphs speed up scikit-learn.
- **Cutting the tree:** scikit-learn needs exactly one of `n_clusters` or `distance_threshold` (set `n_clusters=None` for the latter); pass `compute_distances=True` to access `distances_`. SciPy's `fcluster` offers `maxclust`, `distance` and `inconsistent` criteria.
- **Greedy and irreversible:** a bad early merge is never revisited; there is no objective being optimised (except implicitly for Ward). Ties in distances break by input order, so permuting rows can change the tree.
- **Quality check:** the cophenetic correlation between dendrogram distances and original distances measures how faithfully the tree represents the data.

**See:** [Distance Metrics](instance_bayes.md#distance-metrics) · [Vectors and Norms](../00_math/linear_algebra.md#vectors-and-norms) · [k-Means and Initialization](#k-means-and-initialization) · [DBSCAN and HDBSCAN](#dbscan-and-hdbscan) · [Clustering Evaluation Metrics](#clustering-evaluation-metrics) · **Learn more:** [scikit-learn clustering](https://scikit-learn.org/stable/modules/clustering.html)

---

### DBSCAN and HDBSCAN

**What:** DBSCAN labels a point **core** if at least `min_samples` points (itself included) lie within radius $\varepsilon_{\mathrm{db}}$, grows clusters by chaining core neighbourhoods, attaches reachable non-core points as borders and leaves the rest as noise ($-1$). HDBSCAN builds a hierarchy over mutual-reachability distance and selects stable clusters, removing the $\text{single-}\varepsilon_{\mathrm{db}}$ limitation.

**Why/When:** Arbitrary-shape clusters, automatic noise detection, and spatial or embedding data without a known number of clusters.

**Key eq:**

$$\text{core}(x)\iff\big\lvert\lbrace z:\Vert x-z\Vert\le\varepsilon_{\mathrm{db}}\rbrace\big\rvert\ge m,\qquad d_{\mathrm{mreach}}(a,b)=\max\big\lbrace c_m(a), c_m(b), d(a,b)\big\rbrace$$

**Example:**

```python
import numpy as np
X = np.array([[0., 0], [0.5, 0], [1, 0], [1.5, 0], [5, 5], [5.4, 5], [5.8, 5], [9, 0]])
D = np.linalg.norm(X[:, None] - X[None], axis=-1); eps, m = 0.6, 3
core = (D <= eps).sum(1) >= m; lab = -np.ones(len(X), int); c = 0   # count includes the point itself
for i in np.where(core)[0]:
    if lab[i] >= 0: continue
    lab[i] = c; q = [i]
    while q:
        for j in np.where(D[q.pop()] <= eps)[0]:
            if lab[j] < 0: lab[j] = c; q += [j] if core[j] else []
    c += 1
print(core.astype(int).tolist(), lab.tolist())        # [0, 1, 1, 0, 0, 1, 0, 0] [0, 0, 0, 0, 1, 1, 1, -1]  rows 0, 3, 4, 6 are borders; 7 is noise
```

**Gotchas & Edge Cases:**

- **`min_samples` includes the point itself:** scikit-learn defaults are `eps=0.5`, `min_samples=5`. Rules of thumb are `min_samples` $\ge p+1$ (often $2p$); a larger value yields fewer, smoother clusters and more noise.
- **$\varepsilon_{\mathrm{db}}$ is in raw feature units:** without scaling it is meaningless. Choose it at the knee of the sorted $k$-distance plot (distance to the `min_samples`-th neighbour). Use `metric='cosine'` for embeddings, with `algorithm='brute'` if no tree supports it.
- **One density only:** a single $\varepsilon_{\mathrm{db}}$ merges dense clusters or marks sparse ones as noise when densities differ. scikit-learn's `HDBSCAN` (since 1.3; `min_cluster_size=5`, `min_samples=None` meaning `min_cluster_size`, `cluster_selection_method='eom'`) handles variable density and exposes `probabilities_`.
- **Border points are order-dependent:** a border reachable from two clusters goes to whichever expands first, so labels of borders can change under row permutation; core assignment is deterministic.
- **No `predict`:** `DBSCAN` has only `fit_predict` and `labels_`; there is no out-of-sample assignment (train a classifier on the labels, or use the `hdbscan` package's `approximate_predict`). `core_sample_indices_` lists the cores.
- **Noise handling in evaluation:** label $-1$ is not a cluster; exclude it (or report its fraction) before computing silhouette, otherwise noise is scored as one huge cluster.
- **Memory on large `eps`:** neighbourhood lists can reach $O(n^2)$ entries; cap `eps` or use a spatial index. `sample_weight` lets weighted points count more toward the core test.
- **`allow_single_cluster=False`:** HDBSCAN refuses to return a single cluster by default, labelling a genuinely unimodal dataset as noise or splitting it; set it to `True` to permit one cluster.
- **High dimensions:** distances concentrate, so neighbourhood counts become uniform and everything is core or everything is noise; reduce dimension first.

**See:** [Distance Metrics](instance_bayes.md#distance-metrics) · [Curse of Dimensionality](instance_bayes.md#curse-of-dimensionality) · [Kernel Density Estimation](instance_bayes.md#kernel-density-estimation) · [k-Nearest Neighbors](instance_bayes.md#k-nearest-neighbors) · [Clustering Evaluation Metrics](#clustering-evaluation-metrics) · **Learn more:** [scikit-learn clustering](https://scikit-learn.org/stable/modules/clustering.html)

---

### Spectral Clustering

**What:** Build a similarity graph, form its Laplacian and embed each point with the eigenvectors of the $k$ smallest eigenvalues; then run k-means on the embedding. The number of zero eigenvalues equals the number of connected components, and the second eigenvector (Fiedler vector) approximates the best balanced graph cut.

**Why/When:** Non-convex clusters (rings, moons, manifolds), image segmentation and community detection where k-means in input space fails.

**Key eq:**

$$L=D-W,\qquad L_{\mathrm{sym}}=I-D^{-1/2}WD^{-1/2},\qquad \mathrm{Ncut}(A,B)=\mathrm{cut}(A,B)\Big(\frac{1}{\mathrm{vol}(A)}+\frac{1}{\mathrm{vol}(B)}\Big)$$

**Example:**

```python
import numpy as np
W = np.zeros((6, 6))
for a, b in [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]: W[a, b] = W[b, a] = 1.0
W[2, 3] = W[3, 2] = 0.1                               # weak bridge between two triangles
d = W.sum(1); L = np.diag(d) - W
Ls = np.eye(6) - W / np.sqrt(np.outer(d, d))          # symmetric normalised Laplacian
for M in (L, Ls):
    ev, V = np.linalg.eigh(M); f = V[:, 1] * np.sign(V[0, 1])   # fix the sign ambiguity
    print((ev[:3].round(4) + 0.0).tolist(), (f > 0).astype(int).tolist())   # [0.0, 0.0638, 3.0] [1, 1, 1, 0, 0, 0] | [0.0, 0.0314, 1.4524] [1, 1, 1, 0, 0, 0]
```

**Gotchas & Edge Cases:**

- **Affinity defines everything:** `SpectralClustering(affinity='rbf', gamma=1.0)` is scale dependent, so standardise or tune `gamma`; `affinity='nearest_neighbors'` (`n_neighbors=10`) gives a sparse graph. A kNN graph can be disconnected, which yields extra zero eigenvalues and a warning.
- **Cost:** dense eigendecomposition is $O(n^3)$ with $O(n^2)$ memory. Set `eigen_solver='arpack'`, `'lobpcg'` or `'amg'` with sparse affinities for larger $n$; there is no out-of-sample extension (Nystroem approximations exist).
- **Normalisation matters:** the unnormalised $L$ relates to RatioCut, $L_{\mathrm{sym}}$ and $L_{\mathrm{rw}}$ to Ncut, which favours balanced volumes. scikit-learn uses the normalised embedding; the Ng-Jordan-Weiss variant row-normalises the eigenvector matrix before k-means.
- **Eigenvector sign and rotation ambiguity:** eigenvectors are defined up to sign (and arbitrary rotation inside repeated eigenvalues), so cluster the **rows** of the embedding rather than reading signs. The example fixes the sign by $V_{0,1}$ before thresholding; without it the 0/1 labels could be swapped.
- **Eigengap picks $k$:** choose $k$ at the largest gap in the smallest eigenvalues of $L_{\mathrm{sym}}$ (here a tiny 0.0314 followed by 1.4524).
- **Label assignment:** `assign_labels='kmeans'` (default, `n_init=10`) depends on a random seed; `'discretize'` and `'cluster_qr'` are more deterministic.
- **Outliers bridge clusters:** a few noise points with moderate affinity to both groups can merge them; thresholding the affinity or running DBSCAN first helps. Isolated nodes (degree 0) make $D^{-1/2}$ infinite; add a small self-affinity.
- **Fiedler value is an algebraic connectivity measure:** 0.0638 is small because the bridge weight is 0.1 against internal weights 1.0; it is the quantity graph-cut bounds (Cheeger) are built on.

**See:** [Eigenvalues and Eigendecomposition](../00_math/linear_algebra.md#eigenvalues-and-eigendecomposition) · [Special Matrices](../00_math/linear_algebra.md#special-matrices) · [SVD and Low-Rank Approximation](../00_math/linear_algebra.md#svd-and-low-rank-approximation) · [k-Means and Initialization](#k-means-and-initialization) · [Kernel PCA and Incremental SVD](dim_reduction.md#kernel-pca-and-incremental-svd) · **Learn more:** [scikit-learn clustering](https://scikit-learn.org/stable/modules/clustering.html)

---

### Clustering Evaluation Metrics

**What:** Internal metrics score a partition from the data alone (silhouette: cohesion vs separation per point). External metrics compare against known labels, with the Adjusted Rand Index (pair-counting, corrected for chance) and Adjusted Mutual Information invariant to label permutation.

**Why/When:** Choosing $k$, comparing algorithms and checking stability; external scores need ground truth or a reference partition.

**Key eq:**

$$s(i)=\frac{b_i-a_i}{\max(a_i,b_i)}\in[-1,1],\qquad \mathrm{ARI}=\frac{\mathrm{RI}-\mathbb{E}[\mathrm{RI}]}{\max(\mathrm{RI})-\mathbb{E}[\mathrm{RI}]}$$

**Example:**

```python
import numpy as np
from math import comb
a = np.array([0, 0, 0, 1, 1, 1]); b = np.array([1, 1, 0, 0, 0, 0])   # truth vs prediction
M = np.array([[((a == i) & (b == j)).sum() for j in (0, 1)] for i in (0, 1)])
c2 = lambda z: sum(comb(int(v), 2) for v in z)        # number of pairs inside groups
s, r, c = c2(M.ravel()), c2(M.sum(1)), c2(M.sum(0)); e = r * c / comb(6, 2)
print(round((s - e) / ((r + c) / 2 - e), 4))          # 0.3243  ARI
x = np.array([0., 1, 2, 10, 11, 12]); D = abs(x[:, None] - x[None]); l = np.array([0, 0, 0, 1, 1, 1])
A = np.array([D[i, (l == l[i]) & (np.arange(6) != i)].mean() for i in range(6)])
B = np.array([D[i, l != l[i]].mean() for i in range(6)])
sil = (B - A) / np.maximum(A, B); print(sil.round(4).tolist(), sil.mean().round(4))   # [0.8636, 0.9, 0.8333, 0.8333, 0.9, 0.8636] 0.8657
```

**Gotchas & Edge Cases:**

- **Internal metrics prefer convex blobs:** silhouette, Calinski-Harabasz (higher is better) and Davies-Bouldin (lower is better) reward compact spherical clusters, so correct DBSCAN or spectral solutions on rings and moons score poorly. Density-based validity (DBCV) suits arbitrary shapes.
- **Silhouette details:** `silhouette_score` needs $2\le k\le n-1$ labels, defines a singleton cluster's score as 0, is $O(n^2)$ (use `sample_size`) and depends on feature scaling and metric. Exclude DBSCAN noise ($-1$) before scoring.
- **Maximising silhouette over $k$ is biased toward small $k$:** $k=2$ often wins on elongated data; inspect per-sample silhouettes and cluster sizes rather than the mean alone.
- **ARI semantics:** it is label-permutation invariant, equals 1 only for identical partitions, is near 0 for random labelings, **can be negative**, and unlike plain Rand index it chance-corrects for the large count of agreeing negative pairs that inflate raw RI. The 0.3243 above reflects only 4 of the 15 point pairs sitting together in both partitions.
- **NMI is not chance-adjusted:** it rises with the number of clusters even for random labelings; prefer `adjusted_mutual_info_score`. Its default normalisation is `average_method='arithmetic'`, and V-measure equals NMI with that mean.
- **Purity and inertia are monotone in $k$:** purity reaches 1 at $k=n$; neither is a model-selection criterion alone.
- **Homogeneity and completeness:** `homogeneity_score` penalises clusters mixing classes, `completeness_score` penalises classes split across clusters; both can be gamed trivially by singleton or one-cluster partitions.
- **Stability is a label-free check:** cluster bootstrap resamples and compare with ARI; low agreement signals unstable structure regardless of silhouette.
- **Evaluate in the right space:** scores computed in a UMAP or t-SNE embedding reflect the embedding's distortion, not the original geometry.

**See:** [Confusion Matrix and Accuracy](metrics.md#confusion-matrix-and-accuracy) · [Mutual Information and PMI](../00_math/information_theory.md#mutual-information-and-pmi) · [Shannon Entropy](../00_math/information_theory.md#shannon-entropy) · [k-Means and Initialization](#k-means-and-initialization) · [DBSCAN and HDBSCAN](#dbscan-and-hdbscan) · **Learn more:** [Wikipedia: Silhouette](https://en.wikipedia.org/wiki/Silhouette_(clustering)) · [scikit-learn clustering](https://scikit-learn.org/stable/modules/clustering.html)
