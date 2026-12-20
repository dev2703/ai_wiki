# Dimensionality Reduction
> Scope: PCA and its kernel/incremental variants, supervised LDA, t-SNE and UMAP embeddings, and Johnson-Lindenstrauss random projections with scikit-learn defaults · **Related:** [README.md](README.md) · [clustering_mixtures.md](clustering_mixtures.md) · [instance_bayes.md](instance_bayes.md) · [svm_kernels.md](svm_kernels.md) · **Source:** Classic ML foundations

### PCA

**What:** PCA finds orthogonal directions of maximum variance of centred data: the eigenvectors of the covariance matrix, or equivalently the right singular vectors of $X_c$. Projecting on the top $k$ gives the best rank-$k$ reconstruction in squared error, and the discarded variance equals the sum of dropped eigenvalues.

**Why/When:** Decorrelating and compressing features, denoising, visualising, and speeding up downstream models; the linear-algebra proof lives in the SVD card.

**Key eq:**

$$X_c=USV^\top,\qquad \lambda_i=\frac{s_i^2}{n-1},\qquad Z=X_cV_k=U_kS_k,\qquad \hat X_c=ZV_k^\top$$

**Example:**

```python
import numpy as np
X = np.array([[2., 1], [4, 3], [6, 5], [8, 8], [10, 9]])
Xc = X - X.mean(0)                                    # centre first (PCA does NOT scale)
U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
ev = s ** 2 / (len(X) - 1)                            # explained variance (ddof=1, as sklearn)
print(ev.round(4).tolist(), (ev / ev.sum()).round(4).tolist())   # [21.1171, 0.0829] [0.9961, 0.0039]
print(np.allclose(np.linalg.eigvalsh(np.cov(Xc.T))[::-1], ev))   # True  == covariance eigenvalues
print(np.abs(Vt[0]).round(4).tolist(), np.allclose(Xc @ Vt.T, U * s))  # [0.6866, 0.727] True  scores = U S
Xs = Xc / X.std(0, ddof=1)                            # standardise => correlation-matrix PCA
print((np.linalg.svd(Xs, compute_uv=False) ** 2 / 4).round(4).tolist())  # [1.9922, 0.0078]  sums to p = 2
```

**Gotchas & Edge Cases:**

- **Centring is mandatory, scaling is a choice:** `PCA` subtracts the column mean but does **not** scale, so a feature in large units dominates the first component. Standardise (correlation PCA, last line above) unless units are meaningful. `TruncatedSVD` does not centre at all, which is what lets it handle sparse matrices (LSA), but its first component then mostly tracks the mean.
- **Sign ambiguity:** each component is defined only up to $\pm1$ (and rotation inside repeated eigenvalues). scikit-learn applies `svd_flip` for a deterministic convention, but signs can still differ across versions, solvers and libraries; compare $\lvert V\rvert$ or principal angles, never raw signs.
- **Variance uses $n-1$:** `explained_variance_` is $s_i^2/(n-1)$ and `explained_variance_ratio_` normalises by the total variance; `np.var` defaults to $n$ and `np.cov` to $n-1$.
- **`n_components` options:** an int; a float in $(0,1)$ selects the smallest $k$ reaching that variance fraction (requires `svd_solver='full'`); `'mle'` uses Minka's estimate. `svd_solver='auto'` picks `'randomized'` for large inputs, which is approximate; `'arpack'` is exact for small $k$.
- **Rank limit:** at most $\min(n-1,p)$ nonzero components after centring, so the last component of an $n\le p$ problem is exactly zero.
- **Leakage:** fit PCA on the training fold only (inside a `Pipeline`); fitting on all data transfers test covariance into training.
- **Whitening amplifies noise:** `whiten=True` divides each score by $s_i$, inflating directions with tiny variance; it can hurt downstream models more than help. Reconstruct with `inverse_transform` and note that error equals the sum of dropped eigenvalues.
- **Variance is not relevance:** top components may encode nuisance variation (batch effects, lighting) while the label lives in a low-variance direction; PCA is unsupervised. Outliers can dominate a component; consider robust PCA.
- **Linear only:** curved manifolds (swiss roll) need kernels or neighbour-based methods.

**See:** [SVD and Low-Rank Approximation](../00_math/linear_algebra.md#svd-and-low-rank-approximation) · [Eigenvalues and Eigendecomposition](../00_math/linear_algebra.md#eigenvalues-and-eigendecomposition) · [Expectation, Variance, and Covariance](../00_math/probability_stats.md#expectation-variance-and-covariance) · [Feature Scaling and Encoding](ml_fundamentals.md#feature-scaling-and-encoding) · [Data Leakage](ml_fundamentals.md#data-leakage) · [Curse of Dimensionality](instance_bayes.md#curse-of-dimensionality) · **Learn more:** [scikit-learn decomposition](https://scikit-learn.org/stable/modules/decomposition.html)

---

### Kernel PCA and Incremental SVD

**What:** Kernel PCA runs PCA in an implicit feature space by eigendecomposing the centred Gram matrix $\tilde K=HKH$; scores are $\sqrt{\lambda_j}\,v_j$. Incremental SVD processes data in batches by stacking the running summary $S V^\top$ with the next batch and re-factorising, so memory depends on $k$ and the batch size rather than $n$.

**Why/When:** Nonlinear structure (rings, curves) for moderate $n$; out-of-core or streaming PCA when data does not fit in memory.

**Key eq:**

$$\tilde K=HKH,\ \ H=I-\tfrac1n\mathbf 1\mathbf 1^\top,\qquad z_j(x)=\frac{1}{\sqrt{\lambda_j}}\sum_i v_{ji}\,\tilde k(x_i,x),\qquad \mathrm{svd}\big([S_1V_1^\top;\,X_2]\big)\approx\mathrm{svd}\big([X_1;\,X_2]\big)$$

**Example:**

```python
import numpy as np
X = np.array([[0., 0], [1, 0], [2, 1], [3, 3], [0, 2]]); n = 5; H = np.eye(n) - 1 / n
Xc = X - X.mean(0); s = np.linalg.svd(Xc, compute_uv=False)
ev = np.linalg.eigvalsh(H @ (X @ X.T) @ H)[::-1][:2]      # linear-kernel KPCA eigenvalues
print(ev.round(4).tolist(), (s ** 2).round(4).tolist())   # [10.6, 3.0] [10.6, 3.0]  equal s^2 = (n-1) * covariance eigenvalues
K = np.exp(-0.5 * ((X[:, None] - X[None]) ** 2).sum(-1))
print(np.linalg.matrix_rank(H @ K @ H))                   # 4  RBF: up to n-1 components, not just d=2
_, s1, V1 = np.linalg.svd(Xc[:3], full_matrices=False)    # incremental: summarise batch 1 as S1 V1^T
M = np.vstack([s1[:, None] * V1, Xc[3:]])                 # stack with batch 2 (globally centred here)
print(np.allclose(np.linalg.svd(M, compute_uv=False), s)) # True
```

**Gotchas & Edge Cases:**

- **Centre in feature space:** the Gram matrix must be double-centred ($HKH$), and test-time kernels must be centred with training statistics; scikit-learn's `KernelPCA` does this via `KernelCenterer`. Forgetting it makes the first component track the mean.
- **Eigenvalue scale:** Gram eigenvalues equal $s_i^2$, i.e. $(n-1)$ times covariance eigenvalues (10.6 above), so they are not directly comparable to `PCA.explained_variance_`.
- **Cost:** $O(n^2)$ memory and $O(n^3)$ time; `eigen_solver='auto'` switches to `'randomized'` or `'arpack'` for few components. For large $n$ use `Nystroem` plus linear PCA.
- **Pre-image problem:** there is no exact map back to input space. `fit_inverse_transform=True` learns an approximate ridge-regression inverse (`alpha=1.0`), and reconstructions are blurred.
- **Kernel hyperparameters:** `gamma=None` means $1/p$, which may be wrong for standardised or high-dimensional data; too large a $\gamma_{\mathrm{rbf}}$ gives near-identity $K$ and uninformative scores, too small gives a near-linear embedding. Tune on a downstream task.
- **Rank:** a linear kernel recovers PCA exactly up to sign, but RBF yields up to $n-1$ non-zero components; tiny negative eigenvalues from floating point need clipping (`remove_zero_eig`).
- **`IncrementalPCA` constraints:** each `partial_fit` batch needs at least `n_components` rows, `batch_size` defaults to $5p$, and it updates the mean with an extra correction row. Truncating at every batch accumulates error, so results match full PCA only approximately when the spectrum decays slowly.
- **Randomised SVD:** `svd_solver='randomized'` uses oversampling and power iterations (`iterated_power='auto'`); slowly decaying spectra need more power iterations or exact solvers.
- **Sparse inputs:** use `TruncatedSVD` (no centring), since centring a sparse matrix makes it dense.

**See:** [The Kernel Trick and Mercer Condition](svm_kernels.md#the-kernel-trick-and-mercer-condition) · [Common Kernels and RBF](svm_kernels.md#common-kernels-and-rbf) · [SVD and Low-Rank Approximation](../00_math/linear_algebra.md#svd-and-low-rank-approximation) · [PCA](#pca) · [Spectral Clustering](clustering_mixtures.md#spectral-clustering) · **Learn more:** [scikit-learn decomposition](https://scikit-learn.org/stable/modules/decomposition.html)

---

### Linear Discriminant Analysis

**What:** LDA finds the projection that maximises between-class scatter relative to within-class scatter (Fisher's criterion). It yields at most $C-1$ discriminant axes for $C$ classes and, as a classifier, equals a Gaussian generative model with a shared covariance and a linear boundary.

**Why/When:** Supervised dimensionality reduction before a simple classifier, and a strong small-sample linear classifier when classes are roughly Gaussian with equal covariance.

**Key eq:**

$$J(w)=\frac{w^\top S_Bw}{w^\top S_Ww},\qquad w_{\mathrm{two\,class}}\propto S_W^{-1}(\mu_1-\mu_0),\qquad S_W^{-1}S_B\,w=\lambda_{\mathrm{eig}}\,w$$

**Example:**

```python
import numpy as np
A = np.array([[1., 2], [2, 3], [3, 3], [2, 1.5]]); B = np.array([[6., 5], [7, 8], [8, 6], [7, 6.5]])
m0, m1 = A.mean(0), B.mean(0)
Sw = (A - m0).T @ (A - m0) + (B - m1).T @ (B - m1)        # within-class scatter
w = np.linalg.solve(Sw, m1 - m0); w /= np.linalg.norm(w)  # Fisher direction S_w^-1 (m1 - m0)
J = lambda u: (u @ (m1 - m0)) ** 2 / (u @ Sw @ u)         # Fisher criterion
d = (m1 - m0) / np.linalg.norm(m1 - m0)
print(w.round(4).tolist(), round(J(w), 3), round(J(d), 3))  # [0.9698, 0.2437] 6.669 5.961  Fisher beats the mean-difference axis
print(round(abs(w @ d), 4))                                 # 0.9096  cosine between the two directions
```

**Gotchas & Edge Cases:**

- **At most $\min(p,C-1)$ components:** `LinearDiscriminantAnalysis(n_components=...)` errors above this; a 2-class problem always collapses to one dimension, so LDA is no tool for 2-D visualisation of binary data.
- **Singular $S_W$ when $p\ge n$:** `solver='svd'` (default) handles it without forming covariance but cannot shrink; `solver='lsqr'` or `'eigen'` accept `shrinkage='auto'` (Ledoit-Wolf) or a float in $[0,1]$. Shrinkage is not available with `'svd'`.
- **Assumptions:** shared covariance and roughly Gaussian classes. When class covariances differ, `QuadraticDiscriminantAnalysis` allows a quadratic boundary but needs many more parameters per class; `reg_param` regularises it.
- **Supervised means leakage-prone:** fit LDA inside cross-validation folds; using labels to build features on all data inflates validation scores, especially when $p\gg n$ (LDA can perfectly separate random labels).
- **Class imbalance:** priors default to training class proportions (`priors=None`), shifting the intercept of `predict`; $S_B$ weights classes by size, so rare classes get a weak axis. Set `priors` explicitly.
- **Affine invariance:** unlike PCA, the discriminant directions are unchanged by an invertible rescaling of the features (the example would yield the same projection after standardising), though shrinkage breaks exact invariance.
- **Two-class equivalence with regression:** $w$ is proportional to the OLS coefficients regressing a $\pm$ coded target on $X$, which links LDA to [Ordinary Least Squares](linear_models.md#ordinary-least-squares).
- **Sign and scaling:** the axis sign is arbitrary and `transform` outputs depend on solver normalisation; `explained_variance_ratio_` measures between-class variance, not total variance.

**See:** [Generative vs Discriminative Classifiers](instance_bayes.md#generative-vs-discriminative-classifiers) · [Naive Bayes](instance_bayes.md#naive-bayes) · [Eigenvalues and Eigendecomposition](../00_math/linear_algebra.md#eigenvalues-and-eigendecomposition) · [Bayes Theorem](../00_math/probability_stats.md#bayes-theorem) · [Logistic Regression](linear_models.md#logistic-regression) · [PCA](#pca) · **Learn more:** [scikit-learn LDA and QDA](https://scikit-learn.org/stable/modules/lda_qda.html)

---

### t-SNE

**What:** t-SNE converts pairwise distances into neighbour probabilities $p_{ij}$ (Gaussian, bandwidth $\sigma_i$ tuned to a target perplexity) and finds low-dimensional points whose heavy-tailed Student-$t$ similarities $q_{ij}$ match them, minimising $\mathrm{KL}(P\Vert Q)$ by gradient descent. It preserves local neighbourhoods, not global geometry.

**Why/When:** 2-D visualisation of embeddings and learned features for exploratory inspection.

**Key eq:**

$$p_{j\mid i}=\frac{e^{-\Vert x_i-x_j\Vert^2/2\sigma_i^2}}{\sum_{k\ne i}e^{-\Vert x_i-x_k\Vert^2/2\sigma_i^2}},\quad p_{ij}=\frac{p_{j\mid i}+p_{i\mid j}}{2n},\quad q_{ij}\propto\big(1+\Vert y_i-y_j\Vert^2\big)^{-1},\quad \mathrm{Perp}_i=2^{H(P_i)}$$

**Example:**

```python
import numpy as np
d2 = np.array([1., 1.2, 1.5, 4., 9., 25.])            # squared distances from point i to 6 others
def perp(sig):
    p = np.exp(-d2 / (2 * sig ** 2)); p /= p.sum(); return p, 2 ** (-(p * np.log2(p)).sum())
lo, hi = 0.1, 50.
for _ in range(60):                                   # bisection on sigma_i to hit perplexity 3
    mid = (lo + hi) / 2; lo, hi = (mid, hi) if perp(mid)[1] < 3 else (lo, mid)
p, pp = perp(mid)
print(round(mid, 4), round(pp, 4), p.round(4).tolist())   # 0.607 3.0 [0.4373, 0.3334, 0.2219, 0.0075, 0.0, 0.0]
q = 1 / (1 + d2); print((q / q.sum()).round(4).tolist())   # [0.2953, 0.2685, 0.2363, 0.1181, 0.0591, 0.0227]  Student-t (heavy tail), same distances
```

**Gotchas & Edge Cases:**

- **Perplexity must be below $n$:** `TSNE(perplexity=30)` raises an error when `perplexity >= n_samples`. It is roughly the effective number of neighbours; values of 5-50 are typical, small values fragment clusters and large values merge them, so run several.
- **Distances between clusters are meaningless:** cluster size, density and inter-cluster gaps in the plot do not reflect the data (the Distill article demonstrates this); do not run k-means or measure distances on t-SNE coordinates for conclusions.
- **Non-parametric and stochastic:** there is no `transform` for new points (`fit_transform` only), and results depend on `random_state`. Recent defaults are `init='pca'` (better global layout than random), `learning_rate='auto'` and `max_iter=1000` (renamed from `n_iter` in 1.5), with `early_exaggeration=12`.
- **Preprocess first:** reduce to about 50 dimensions with PCA before t-SNE to cut noise and time; run it on standardised or cosine-normalised embeddings, and set `metric='cosine'` for text vectors.
- **Cost:** `method='barnes_hut'` (default, $O(n\log n)$) supports at most 3 output dimensions; `method='exact'` is $O(n^2)$ and impractical past a few thousand points.
- **KL asymmetry:** neighbours placed far apart are penalised heavily while false neighbours are tolerated, so spurious clusters can appear; optimisation can also stop in poor local minima or leave a "ball of string" if learning rate is too low.
- **Crowding and heavy tails:** the Student-$t$ with one degree of freedom pushes moderately distant points apart (the 25-unit squared distance keeps 0.0227 mass under $t$ but about 0 under the Gaussian), which creates visible gaps.
- **Duplicates and zero distances:** identical points make $\sigma_i$ calibration degenerate for tiny perplexity; deduplicate.
- **Not a feature extractor:** the embedding is for display; models trained on it generalise poorly and cannot embed new samples consistently.

**See:** [KL Divergence](../00_math/information_theory.md#kl-divergence) · [Shannon Entropy](../00_math/information_theory.md#shannon-entropy) · [Perplexity](../00_math/information_theory.md#perplexity) · [Distance Metrics](instance_bayes.md#distance-metrics) · [UMAP](#umap) · [PCA](#pca) · **Learn more:** [How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/) · [scikit-learn decomposition](https://scikit-learn.org/stable/modules/decomposition.html)

---

### UMAP

**What:** UMAP builds a weighted $k$-nearest-neighbour graph with local fuzzy memberships (each point's nearest neighbour gets weight 1, farther ones decay with a per-point $\sigma_i$ chosen so weights sum to $\log_2 k$), symmetrises it by fuzzy union, and optimises a low-dimensional layout to match by cross-entropy.

**Why/When:** Faster, more global-structure-friendly alternative to t-SNE for visualisation and as a preprocessing step before density clustering.

**Key eq:**

$$\mu_{j\mid i}=\exp\Big(-\frac{\max(0,\,d_{ij}-\rho_i)}{\sigma_i}\Big),\quad \sum_j\mu_{j\mid i}=\log_2k,\quad \mu_{ij}=a+b-ab$$

**Example:**

```python
import numpy as np
d = np.array([1.0, 1.2, 1.5, 2.5, 4.0]); k = len(d)   # distances to k nearest neighbours
rho = d[0]                                            # local connectivity: nearest neighbour gets weight 1
f = lambda s: np.exp(-np.maximum(d - rho, 0) / s).sum()
lo, hi = 1e-3, 100.
for _ in range(60):                                   # solve sum exp(-(d-rho)/sigma) = log2(k)
    mid = (lo + hi) / 2; lo, hi = (mid, hi) if f(mid) < np.log2(k) else (lo, mid)
w = np.exp(-np.maximum(d - rho, 0) / mid)
print(round(rho, 2), round(mid, 4), w.round(4).tolist(), round(w.sum(), 4), round(np.log2(k), 4))   # 1.0 0.6607 [1.0, 0.7388, 0.4692, 0.1033, 0.0107] 2.3219 2.3219
a, b = 0.8, 0.5; print(a + b - a * b)                 # 0.9  symmetrise: fuzzy union of directed weights
```

**Gotchas & Edge Cases:**

- **Not in scikit-learn:** use the `umap-learn` package (`UMAP(n_neighbors=15, min_dist=0.1, n_components=2, metric='euclidean', init='spectral')`). It needs `numba`, compiles on first call, and setting `random_state` disables parallelism and fixes the seed.
- **Hyperparameter semantics:** `n_neighbors` trades local detail for global structure; `min_dist` only controls how tightly points pack in the layout and has no effect on neighbour structure. Low `min_dist` helps density-based clustering afterwards.
- **Distances and densities are not faithful:** like t-SNE, cluster sizes and between-cluster gaps in the plot are not quantitatively meaningful (see the interactive article); `densmap=True` partially preserves local density.
- **Has `transform`:** new points can be embedded approximately, but results are not identical to refitting; supervised UMAP (`fit(X, y)`) pulls same-class points together and can leak labels into evaluation, so fit within the cross-validation fold.
- **Disconnected graph:** with too small `n_neighbors` the kNN graph splits into components that are placed arbitrarily relative to each other; check connectivity or raise `n_neighbors`.
- **Reproducibility:** different versions, `n_jobs` and seeds give different layouts; compare embeddings via quantitative neighbour preservation, not visually.
- **Metric choice:** use `metric='cosine'` for normalised embeddings; high-dimensional Euclidean data benefits from a PCA step to roughly 50 dimensions first.
- **Manifold assumption:** the derivation assumes locally uniform sampling on a Riemannian manifold; with strong density variation, noise or duplicates the guarantees weaken. Duplicates produce zero distances and tie weights.
- **Clustering caveat:** HDBSCAN on UMAP output can over-split or invent clusters because UMAP compresses and sharpens structure; validate clusters against the original space.

**See:** [t-SNE](#t-sne) · [PCA](#pca) · [DBSCAN and HDBSCAN](clustering_mixtures.md#dbscan-and-hdbscan) · [Distance Metrics](instance_bayes.md#distance-metrics) · [Cross-Entropy](../00_math/information_theory.md#cross-entropy) · [Spectral Clustering](clustering_mixtures.md#spectral-clustering) · **Learn more:** [Understanding UMAP](https://pair-code.github.io/understanding-umap/) · [How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/)

---

### Random Projections and Johnson-Lindenstrauss

**What:** The Johnson-Lindenstrauss lemma says any $n$ points can be mapped to $k=O(\varepsilon^{-2}\log n)$ dimensions with all pairwise distances preserved within $1\pm\varepsilon$, independent of the original dimension. A random Gaussian (or sparse) matrix with variance $1/k$ achieves this with high probability, without looking at the data.

**Why/When:** Fast, data-oblivious compression for nearest-neighbour search, sketching and linear models on very high-dimensional or sparse data.

**Key eq:**

$$(1-\varepsilon)\Vert x-y\Vert^2\le\Vert Rx-Ry\Vert^2\le(1+\varepsilon)\Vert x-y\Vert^2,\qquad k\ge\frac{4\ln n}{\varepsilon^2/2-\varepsilon^3/3},\qquad R_{ij}\sim\mathcal N(0,1/k)$$

**Example:**

```python
import numpy as np
eps, n = 0.1, 1000
print(int(4 * np.log(n) / (eps ** 2 / 2 - eps ** 3 / 3)))   # 5920  JL bound = sklearn johnson_lindenstrauss_min_dim
rng = np.random.default_rng(0); X = rng.normal(size=(50, 5000))
R = rng.normal(size=(5000, 1000)) / np.sqrt(1000)          # Gaussian JL map, E||Rx||^2 = ||x||^2
Y = X @ R; i, j = np.triu_indices(50, 1)
ratio = np.linalg.norm(Y[i] - Y[j], axis=1) / np.linalg.norm(X[i] - X[j], axis=1)
print(ratio.min().round(4), ratio.max().round(4))          # 0.9266 1.0815  pairwise distance ratios stay near 1
print(ratio.std().round(4), round(1 / np.sqrt(2 * 1000), 4))  # 0.0245 0.0224  std ~ 1/sqrt(2k)
```

**Gotchas & Edge Cases:**

- **The bound is pessimistic and large:** $\varepsilon=0.1$, $n=1000$ needs $k=5920$, which exceeds the input dimension of many datasets. `GaussianRandomProjection(n_components='auto', eps=0.1)` raises a `ValueError` if that $k$ exceeds `n_features`; in practice far fewer dimensions often work, so tune $k$ empirically.
- **Scale by $1/\sqrt k$:** the matrix needs variance $1/k$ so $\mathbb{E}\Vert Rx\Vert^2=\Vert x\Vert^2$; forgetting it multiplies all distances by $\sqrt k$. Relative distortion has standard deviation about $1/\sqrt{2k}$, matching the last line.
- **Sparse projections:** `SparseRandomProjection` uses density `'auto'` $=1/\sqrt p$ (Achlioptas/Li style) with entries scaled by $\sqrt{1/(\text{density}\cdot k)}$; it is cheaper in memory and time and the output may be sparse (`dense_output=False`).
- **Guarantee is for a finite point set:** it protects pairwise distances among those $n$ points, not an entire subspace or points added later; subspace embeddings need $k\sim r/\varepsilon^2$ for rank $r$. Nearest-neighbour **ranks** can still change when many points are almost equidistant.
- **Data-oblivious:** unlike PCA it ignores the data, so it cannot exploit low intrinsic rank; PCA gives lower error at the same $k$ when the spectrum decays fast, but costs a decomposition.
- **Reproducibility:** fix `random_state` and reuse the same $R$ for train and test (`fit` stores `components_`); drawing a new matrix per split destroys the mapping. Components are not orthogonal and are not invertible; `compute_inverse_components=True` gives a pseudo-inverse.
- **Related hashes:** random hyperplane sign bits (SimHash) preserve angles for locality-sensitive hashing; CountSketch and feature hashing are sparse JL variants.
- **Failure probability:** the bound $k \ge 4\ln n/(\varepsilon^2/2 - \varepsilon^3/3)$ only guarantees success with probability $\ge 1/n$ per draw (in practice far higher). For $\ge 1 - n^{-\beta}$, use $k \ge (4 + 2\beta)\ln n/(\varepsilon^2/2 - \varepsilon^3/3)$, and verify distortion on a sample when it matters.

**See:** [Curse of Dimensionality](instance_bayes.md#curse-of-dimensionality) · [k-Nearest Neighbors](instance_bayes.md#k-nearest-neighbors) · [Vectors and Norms](../00_math/linear_algebra.md#vectors-and-norms) · [Jensens Inequality and Concentration Bounds](../00_math/probability_stats.md#jensens-inequality-and-concentration-bounds) · [PCA](#pca) · **Learn more:** [scikit-learn random projection](https://scikit-learn.org/stable/modules/random_projection.html) · [Wikipedia: Johnson-Lindenstrauss lemma](https://en.wikipedia.org/wiki/Johnson%E2%80%93Lindenstrauss_lemma)
