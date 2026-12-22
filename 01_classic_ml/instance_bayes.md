# Instance-Based Methods and Naive Bayes
> Scope: k-nearest neighbors, distance metrics, curse of dimensionality, Naive Bayes, generative vs discriminative classifiers, and kernel density estimation · **Related:** [README.md](README.md) · [ml_fundamentals.md](ml_fundamentals.md) · [../00_math/linear_algebra.md](../00_math/linear_algebra.md) · [../00_math/probability_stats.md](../00_math/probability_stats.md) · **Source:** Classic ML foundations

---

### k-Nearest Neighbors

**What:** $k$-nearest neighbors (kNN) is a nonparametric, lazy learner that stores the entire training set and predicts a query's label from the $k$ closest points under a distance metric (majority/weighted vote for classification, mean/weighted mean for regression). Small $k$ yields jagged low-bias, high-variance boundaries; large $k$ smooths toward the global prior.

**Why/When:** Simple baseline for low-dimensional smooth decision surfaces, recommender item-item lookup, anomaly scoring, imputation (`KNNImputer`), and embedding retrieval ([Ranking and Retrieval Metrics](../09_evaluation/gen_retrieval_metrics.md#ranking-and-retrieval-metrics) / [Dense, Sparse, and Hybrid Retrieval](../10_agentic_ai/rag.md#dense-sparse-and-hybrid-retrieval)). Virtually zero training time, expensive query time without approximate nearest-neighbor indexes.

**Key eq:** With neighbor set $\mathcal{N}_k(x)$ and weights $w_i = 1$ (`uniform`) or $w_i = 1 / d(x, x_i)$ (`distance`):

$$\hat y_{\mathrm{reg}}(x) = \frac{\sum_{i \in \mathcal{N}_k(x)} w_i y_i}{\sum_{i \in \mathcal{N}_k(x)} w_i}, \qquad \hat P(y = c \mid x) = \frac{\sum_{i \in \mathcal{N}_k(x)} w_i \mathbb{I}(y_i = c)}{\sum_{i \in \mathcal{N}_k(x)} w_i}$$

**Example:**

```python
import numpy as np
X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [3.0, 3.0], [3.0, 4.0]])
y = np.array([0, 0, 1, 1, 1])
q = np.array([0.8, 0.4])
d = np.linalg.norm(X - q, axis=1)
nn = np.argsort(d)[:3]
w = 1.0 / np.maximum(d[nn], 1e-12)
p_unif = float(y[nn].mean())
p_dist = float((w * y[nn]).sum() / w.sum())
print("nn:", nn.tolist(), "d:", [round(float(v), 3) for v in d[nn]])  # [1, 0, 2] [0.447, 0.894, 1.0]
print("P(y=1) unif/dist:", round(p_unif, 4), round(p_dist, 4))  # 0.3333 0.2297
```

**Gotchas & Edge Cases:**

- **Silent collapse without feature scaling:** Euclidean distance treats a dollar column (`1e5`) as $10^{10}\times$ more important in squared distance than a `[0, 1]` ratio, reducing kNN to matching solely on the largest-scale column. Fit `StandardScaler` or `RobustScaler` inside a CV `Pipeline`!
- **Tie-breaking silently depends on row order:** For even $k$ in binary classification (or 3-way ties in multiclass), `KNeighborsClassifier` picks the **smallest class label** (e.g., `0` over `1`); distance ties break by **training-set row order**! Shuffling data can alter predictions when discrete features create identical distances.
- **Exact duplicate query with `weights="distance"`:** When a query matches a training point exactly ($d = 0$), weight $1/0 = \infty$ dominates, ignoring all other $k-1$ neighbors (scikit-learn assigns weight `1` to exact matches and `0` to others). Great for memorizing clean data; catastrophic for noisy labels!
- **Exact `k=1` train accuracy is `1.0` (always misleading):** Evaluating on training data always selects each point as its own nearest neighbor ($d=0$). Even `kneighbors()` on the fitted set includes self unless queried out-of-sample (or `kneighbors(X=None)` which skips self in sklearn!).
- **Irrelevant features poison distances:** Unlike trees (which ignore noise columns), every noisy dimension adds variance to $d(x, x')$ equally. Run feature selection or metric learning first; beyond $d \gtrsim 20\text{--}50$ noisy dims, see [Curse of Dimensionality](#curse-of-dimensionality).
- **Spatial index fallback to brute force:** `KDTree` and `BallTree` accelerate queries in low $d$ ($\lesssim 20$), yet degrade to **slower** than naive vectorized `brute` force in high $d$ or on sparse matrices (where scikit-learn silently drops back to `brute`).
- **Query latency & memory scale linearly with $N$:** Predicting on $M$ test points costs $O(MNd)$ brute-force compute and stores the entire training set in RAM. Use HNSW/IVF/PQ approximate nearest neighbors for large $N$.
- **Zero extrapolation:** Like trees, `KNeighborsRegressor` averages training targets inside the neighbor convex hull and cannot extrapolate beyond `[min(y), max(y)]`.

**See:** [Distance Metrics](#distance-metrics) · [Curse of Dimensionality](#curse-of-dimensionality) · [Feature Scaling and Encoding](ml_fundamentals.md#feature-scaling-and-encoding) · **Learn more:** [scikit-learn Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html) · [k-nearest neighbors algorithm](https://en.wikipedia.org/wiki/K-nearest_neighbors_algorithm)

---

### Distance Metrics

**What:** A distance metric $d(x, y)$ satisfies non-negativity, identity of indiscernibles, symmetry, and the triangle inequality. Common ML choices include Minkowski ($L_1$ Manhattan, $L_2$ Euclidean, $L_\infty$ Chebyshev), Mahalanobis (covariance-whitened quadratic distance), and cosine distance (angle-based, magnitude-invariant).

**Why/When:** Governs neighborhoods in kNN, K-means, DBSCAN, hierarchical clustering, and RBF kernels (`svm_kernels.md`). Matching the metric to feature geometry (angular for text/embeddings, $L_1$ for sparse/high-$d$, Mahalanobis for correlated ellipsoidal clusters) dramatically shifts model quality.

**Key eq:** $d_p(x, y) = \left(\sum_i \lvert x_i - y_i \rvert^p\right)^{1/p}$, Mahalanobis $d_M(x, y) = \sqrt{(x - y)^\top \Sigma^{-1} (x - y)}$, and cosine distance (note: **not** a proper metric!):

$$d_{\cos}(x, y) = 1 - \frac{x^\top y}{\Vert x \Vert_2\,\Vert y \Vert_2}$$

**Example:**

```python
import numpy as np
a, b = np.array([1.0, 2.0, 3.0]), np.array([4.0, 0.0, 3.0])
l1 = float(np.sum(np.abs(a - b)))
l2 = float(np.linalg.norm(a - b))
linf = float(np.max(np.abs(a - b)))
cos_d = float(1.0 - (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))
S_inv = np.diag([0.25, 1.0, 10.0])
mah = float(np.sqrt((a - b) @ S_inv @ (a - b)))
print(round(l1, 4), round(l2, 4), round(linf, 4), round(cos_d, 4), round(mah, 4))  # 5.0 3.6056 3.0 0.3051 2.5
```

**Gotchas & Edge Cases:**

- **Cosine distance violates the triangle inequality:** $d_{\cos}$ is a *dissimilarity*, **not** a metric — `KDTree` and `BallTree` reject it! However, on **L2-normalized** vectors ($\Vert \hat x \Vert_2 = 1$), $\Vert \hat x - \hat y \Vert_2^2 = 2\,d_{\cos}(x, y)$, so Euclidean kNN/K-means reproduces exact cosine ranking (and lets `KDTree`/FAISS L2 indexes work!).
- **Zero-vector `NaN` in cosine distance:** Computing `a @ b / (||a|| * ||b||)` divides by `0` if any row is all-zeros (empty TF-IDF doc or zero embedding). Add `eps` guard or drop zero-norm rows first.
- **Catastrophic cancellation for tiny angles:** In float64, `1 - cos(1e-8)` rounds to `0.0` instead of `5e-17`. For L2-normalized vectors, compute $\frac{1}{2}\Vert \hat x - \hat y \Vert_2^2$ or `2 * sin(theta/2)**2` instead.
- **Fast pairwise L2 trick produces negative squared distances:** Expanding $\Vert x - y \Vert_2^2 = \Vert x \Vert_2^2 + \Vert y \Vert_2^2 - 2x^\top y$ is fast via BLAS matmul, yet rounding error yields `-1e-15` on identical vectors, turning `sqrt` into `NaN`! Always clamp with `np.maximum(d2, 0.0)` before `sqrt`.
- **Singular covariance breaks Mahalanobis:** When $d \ge N$ or features are collinear, $\Sigma$ is non-invertible. Use ridge-regularized $\Sigma + \lambda_{\mathrm{reg}} I$ (or Ledoit-Wolf shrinkage) and solve via Cholesky (`cho_solve`) rather than `np.linalg.inv(Sigma)`.
- **Fractional $L_p$ ($0 \lt p \lt 1$) loses triangle inequality:** Often improves distance contrast slightly in very high dimensions, yet becomes non-convex and unsupported by standard metric trees.
- **Mixed numeric + categorical columns:** Plugging one-hot binaries alongside standardized Gaussians into Euclidean distance distorts weights (a 1-bit flip gives distance `1`, and changing a one-hot category flips 2 bits giving `sqrt(2)`!). Use Gower distance, learned embeddings, or tree ensembles instead.
- **Exact Minkowski `p=2` vs `p=1` outlier sensitivity:** Squaring errors makes $L_2$ dominated by a single large coordinate mismatch (`(5, 0)` vs `(3, 3)`: $L_1$ gives `5 < 6` while $L_2$ gives `5 > 4.24`!). Prefer $L_1$ for sparse or heavy-tailed coordinates.

**See:** [Dot Product and Cosine Similarity](../00_math/linear_algebra.md#dot-product-and-cosine-similarity) · [Vectors and Norms](../00_math/linear_algebra.md#vectors-and-norms) · [k-Nearest Neighbors](#k-nearest-neighbors) · [DBSCAN and HDBSCAN](clustering_mixtures.md#dbscan-and-hdbscan) · **Learn more:** [scikit-learn Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html)

---

### Curse of Dimensionality

**What:** As feature dimension $d$ grows, volume expands exponentially, data becomes exponentially sparse, and random points concentrate on a thin spherical shell of radius $\sqrt{d}$ (for isotropic standard normals). Consequently, distances between nearest and farthest neighbors converge in relative terms, eroding local neighborhood methods and nonparametric density estimators.

**Why/When:** Explains why kNN, kernel density estimation, grid histograms, and unregularized RBF SVMs degrade sharply past $d \approx 20\text{--}50$ noisy features — and why dimensionality reduction, regularization, or low-dimensional intrinsic manifolds are essential.

**Key eq:** Unit hypersphere volume $V_d(1) = \frac{\pi^{d/2}}{\Gamma(d/2 + 1)} \to 0$; fraction of unit cube inside edge thickness $\epsilon$ is $1 - (1 - 2\epsilon)^d \to 1$; relative distance contrast collapses as:

$$\frac{d_{\max} - d_{\min}}{d_{\min}} \xrightarrow{d \to \infty} 0 \qquad (\text{for isotropic i.i.d. coords under } L_2)$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(0)
for d in (2, 10, 100, 1000):
    X = rng.normal(size=(500, d))
    dist = np.linalg.norm(X, axis=1)
    ratio = float((dist.max() - dist.min()) / dist.min())
    print(f"d={d:4d} contrast={ratio:.3f} mean_d={dist.mean():.2f}")
# d=   2 contrast=136.141 mean_d=1.22
# d=  10 contrast=3.503 mean_d=3.08
# d= 100 contrast=0.475 mean_d=9.99; d=1000 contrast=0.137 mean_d=31.64
```

**Gotchas & Edge Cases:**

- **Gaussian mass lives on the shell, NOT the mode:** Although $\mathcal{N}(0, I_d)$ peaks at the origin ($x=0$), almost zero samples occur near it in high $d$; nearly all mass lies in a thin shell around $\Vert x \Vert_2 \approx \sqrt{d}$ (`31.64 = sqrt(1000)` above!). Never equate "maximum density point" with "typical sample" in high-$d$ generative models.
- **Distance concentration hits noise, NOT low-rank manifolds:** If data in $\mathbb{R}^{1000}$ lies on a clean 5D manifold (plus low noise), nearest-neighbor contrast remains sharp! Adding 500 uninformative noise dimensions destroys contrast even when intrinsic dimension is tiny.
- **Euclidean side length needed to capture fraction $r$ of unit cube:** Scales as $r^{1/d}$! To capture just `10%` of training points in `d=10`, a local hypercube must span `0.1**0.1 = 79%` of *every* feature's range — no longer "local" at all!
- **RBF kernel collapse:** With fixed width $\gamma_{\mathrm{rbf}} = 1$, squared distances $\Vert x - x' \Vert_2^2 \approx 2d$ push $e^{-\gamma_{\mathrm{rbf}}\Vert x - x'\Vert^2} \approx e^{-2\gamma_{\mathrm{rbf}} d} \to 0$, making the kernel matrix approximate identity (memorization!). Scale $\gamma_{\mathrm{rbf}} \propto 1/d$ (sklearn default `"scale"` uses $1/(d \cdot \mathrm{Var}(X))$).
- **Exponential grid/histogram blowup:** Dividing each axis into just `10` bins requires $10^d$ bins — at $d=10$, 10 billion bins, nearly all empty. Avoid raw multivariate histograms; use KDE only in low $d$, or parametric/neural densities.
- **Sample count needed grows exponentially for nonparametric methods:** Achieving fixed density MSE error rate with KDE requires $N$ growing exponentially with $d$ (minimax rate $O(N^{-4/(d+4)})$).
- **Random orthogonal vectors in high $d$:** Nearly any two independent isotropic vectors are nearly orthogonal ($\cos\theta \sim \mathcal{O}(1/\sqrt{d})$). This *blessing* enables Johnson-Lindenstrauss random projections and high-$d$ superposition in deep nets!

**See:** [Distance Metrics](#distance-metrics) · [PCA](dim_reduction.md#pca) · [Random Projections and Johnson-Lindenstrauss](dim_reduction.md#random-projections-and-johnson-lindenstrauss) · [Kernel Density Estimation](#kernel-density-estimation) · **Learn more:** [Curse of dimensionality](https://en.wikipedia.org/wiki/Curse_of_dimensionality)

---

### Naive Bayes

**What:** Naive Bayes is a generative classifier applying Bayes' theorem under the strong ("naive") assumption that all features are conditionally independent given the class label. Depending on feature type, likelihoods use Gaussian (continuous), Multinomial (token counts), Bernoulli (binary presence), or Complement (imbalanced text) distributions.

**Why/When:** Ultra-fast, low-memory, tiny-sample baseline for text classification, spam filtering, and high-$d$ sparse features (`N` small, `d` huge). Often matches strong linear models in **ranking** accuracy even when its independence assumption fails badly.

**Key eq:** MAP class prediction (in log-space to prevent underflow):

$$\hat y = \arg\max_{c} \left[ \log P(y = c) + \sum_{j=1}^{d} \log P(x_j \mid y = c) \right], \qquad \hat\theta_{jc}^{\mathrm{MNB}} = \frac{N_{jc} + \alpha}{N_c + \alpha d}$$

**Example:**

```python
import numpy as np
vocab, n_pos = 4, 5
c_pos = np.array([3, 2, 0, 0])  # word 3 unseen in positive class
for a in (0.0, 1.0):
    p = (c_pos[3] + a) / (n_pos + a * vocab)
    lp = np.log(p) if p > 0 else float("-inf")
    print(f"alpha={a} P(w3|pos)={p:.4f} logP={lp:.4f}")
# alpha=0.0 P(w3|pos)=0.0000 logP=-inf
# alpha=1.0 P(w3|pos)=0.1111 logP=-2.1972
print("var_smooth floor:", round(float(np.var([1.0, 1.0]) + 1e-9 * 1.0), 10))  # 1e-09
```

**Gotchas & Edge Cases:**

- **Zero-frequency wipeout without smoothing:** With `alpha=0`, a single unseen word sets $P(w \mid c) = 0$, killing the entire posterior product (`logP = -inf`) regardless of how strongly all other words favor class $c$! Always use Laplace (`alpha=1.0`) or Lidstone (`alpha < 1`) smoothing.
- **Catastrophically overconfident probabilities:** Because correlated features (e.g., `"San"` and `"Francisco"`, or collinear sensors) are multiplied as if independent, Naive Bayes double-counts evidence and pushes posteriors sharply toward `0.0` or `1.0`! Ranking (ROC-AUC) is often solid, while Brier/log loss is terrible — apply Platt or isotonic calibration before thresholding.
- **`GaussianNB` variance collapse & `var_smoothing`:** A constant feature inside one class gives $\sigma_{jc}^2 = 0$, dividing by zero. Scikit-learn adds `var_smoothing * max_var(X)` (default `1e-9`) — notice that mixing one `1e6`-scale feature inflates the smoothing floor for every `[0, 1]` feature by `1e12`! Standardize inputs or inspect `var_smoothing` when scales vary wildly.
- **Never multiply raw probabilities:** Multiplying 500 token likelihoods of `0.01` gives $10^{-1000}$, flushing to `0.0` even in FP64. Always sum log-likelihoods and normalize via `logsumexp`.
- **Negative features break `MultinomialNB` / `ComplementNB`:** Both raise `ValueError` on negative values (e.g., after `StandardScaler`!). Use non-negative counts/TF-IDF for `MultinomialNB`, binary presence (`0/1`) for `BernoulliNB`, or `GaussianNB` for continuous signed features.
- **`BernoulliNB` penalizes *absence* of words:** Unlike `MultinomialNB` (which ignores words absent from a document), `BernoulliNB` explicitly multiplies $(1 - P(w \mid c))$ for every missing vocabulary term — drastically changing predictions on short docs with large vocabularies.
- **Unseen words at inference:** Words missing from the training vocabulary entirely should be dropped (same multiplier cancels across classes), **not** assigned class-dependent smoothing denominators unevenly.
- **Class priors & imbalanced text:** `GaussianNB` accepts `priors=` (no `fit_prior` flag), whereas `MultinomialNB`, `BernoulliNB`, `ComplementNB`, and `CategoricalNB` default to `fit_prior=True` (tracking training class frequencies); for imbalanced text classification, `ComplementNB` (estimating parameters from the *complement* of each class) typically outperforms `MultinomialNB`.

**See:** [Bayes Theorem](../00_math/probability_stats.md#bayes-theorem) · [Generative vs Discriminative Classifiers](#generative-vs-discriminative-classifiers) · [Log-Space Arithmetic and Log-Sum-Exp](../00_math/calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) · **Learn more:** [scikit-learn Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html)

---

### Generative vs Discriminative Classifiers

**What:** Generative classifiers model the joint distribution $P(x, y) = P(x \mid y) P(y)$ and invert via Bayes' rule to predict $P(y \mid x)$. Discriminative classifiers model the conditional boundary $P(y \mid x)$ (or a direct decision function $f(x)$) directly, without expending capacity on modeling the input density $P(x)$.

**Why/When:** Explains the classic Naive Bayes vs Logistic Regression trade-off: generative models reach their asymptotic error ceiling faster ($O(\log d)$ samples) when their distributional assumptions roughly hold, while discriminative models achieve lower or equal asymptotic error as $N$ grows.

**Key eq:** Equal-covariance Gaussian Discriminant Analysis (GDA) yields an **exact** logistic posterior:

$$P(y=1 \mid x) = \sigma(w^\top x + b), \quad w = \Sigma^{-1}(\mu_1 - \mu_0), \quad b = -\frac{1}{2}(\mu_1^\top\Sigma^{-1}\mu_1 - \mu_0^\top\Sigma^{-1}\mu_0) + \log\frac{\pi_1}{1-\pi_1}$$

**Example:**

```python
import numpy as np
mu0, mu1, var, pi1 = 0.0, 2.0, 1.0, 0.25
w = (mu1 - mu0) / var
b = -0.5 * (mu1**2 - mu0**2) / var + np.log(pi1 / (1.0 - pi1))
x = np.array([-1.0, 0.5, 1.5, 3.0])
p_gen = 1.0 / (1.0 + np.exp(-(w * x + b)))
l0 = np.exp(-0.5 * (x - mu0)**2 / var) * (1.0 - pi1)
l1 = np.exp(-0.5 * (x - mu1)**2 / var) * pi1
print("w, b:", w, round(float(b), 4))  # 2.0 -3.0986
print("max diff:", float(np.max(np.abs(p_gen - l1 / (l0 + l1)))))  # 1.1102230246251565e-16
```

**Gotchas & Edge Cases:**

- **Misspecified generative likelihood loses asymptotically:** Equal-variance GDA and logistic regression share the *same* linear decision-boundary family, yet if $X \mid Y$ is actually skewed, heavy-tailed, or multimodal, logistic regression still finds the optimal linear boundary while GDA/Naive Bayes converge to a biased one!
- **Small-$N$ reversal (Ng-Jordan regime):** With very few samples ($N \ll d$) and roughly reasonable distributional assumptions, Naive Bayes/LDA can beat logistic regression because fitting $P(x \mid y)$ leverages stronger structural bias (lower variance). Check both on learning curves!
- **Generative advantage on missing features & OOD detection:** Modeling $P(x \mid y)$ lets you marginalize missing $x_j$ analytically at inference, flag low-$P(x)$ out-of-distribution inputs, incorporate unlabeled data (EM/semi-supervised), and handle label shift directly — discriminative models silently extrapolate confident logits into empty regions!
- **Prior-shift invariance differs:** Under label shift ($P(y)$ changes while $P(x \mid y)$ stays fixed), generative models update cleanly by swapping $\log P(y)$ alone; discriminative models require Bayes log-odds adjustment (`Class Imbalance`).
- **Discriminative models are NOT always better calibrated:** Unregularized logistic regression can separate linearly separable data with $\Vert w \Vert \to \infty$, pushing probabilities to `0`/`1`, and margins from SVMs are not probabilities at all. Regularize or calibrate on validation data.
- **Unequal covariances turn GDA quadratic (QDA):** Allowing $\Sigma_1 \neq \Sigma_0$ produces quadratic decision boundaries, multiplying covariance parameters by $C$ ($O(Cd^2)$!) and risking severe overfitting/singular $\Sigma_c$ unless heavily regularized (`reg_param=` in sklearn `QuadraticDiscriminantAnalysis`).

**See:** [Naive Bayes](#naive-bayes) · [Logistic Regression](linear_models.md#logistic-regression) · [Linear Discriminant Analysis](dim_reduction.md#linear-discriminant-analysis) · [Gaussian Mixture Models and EM](clustering_mixtures.md#gaussian-mixture-models-and-em) · **Learn more:** [Generative model](https://en.wikipedia.org/wiki/Generative_model)

---

### Kernel Density Estimation

**What:** Kernel Density Estimation (KDE) is a nonparametric estimator that builds a smooth PDF by placing a symmetric kernel $K_h$ (typically Gaussian) of bandwidth $h$ on each data point and averaging. Bandwidth $h$ controls the bias-variance trade-off far more strongly than kernel shape.

**Why/When:** Useful for visualizing smooth 1D/2D distributions, anomaly detection (low-density tails), empirical Bayes prior estimation, and mean-shift clustering — without forcing data into a rigid parametric Gaussian or tuning mixture component counts.

**Key eq:** For $N$ samples in $\mathbb{R}^d$ with scalar bandwidth $h \gt 0$ and Gaussian kernel $K(u) = (2\pi)^{-d/2}\exp(-\frac{1}{2}\Vert u \Vert_2^2)$:

$$\hat f_h(x) = \frac{1}{N h^d}\sum_{i=1}^{N} K\left(\frac{x - x_i}{h}\right), \qquad h_{\mathrm{Silv}} = 0.9\,\min\left(\hat s, \frac{\mathrm{IQR}}{1.34}\right) N^{-1/5} \; (d=1)$$

**Example:**

```python
import numpy as np
data = np.array([-2.0, -1.5, -1.2, 1.8, 2.0, 2.3])
n = len(data)
s = min(data.std(ddof=1), (np.percentile(data, 75) - np.percentile(data, 25)) / 1.34)
h_silv = float(0.9 * s * n ** (-0.2))
def kde(xq, h):
    u = (xq[:, None] - data[None, :]) / h
    return np.exp(-0.5 * u ** 2).mean(axis=1) / (h * np.sqrt(2 * np.pi))
xq = np.array([-1.5, 0.0, 2.0])
print("h_silv:", round(h_silv, 4))  # 1.2545
print("h=0.2:", [round(float(v), 4) for v in kde(xq, 0.2)])  # [0.455, 0.0, 0.642]
print("h=h_s:", [round(float(v), 4) for v in kde(xq, h_silv)])  # [0.1567, 0.118, 0.1603]
```

**Gotchas & Edge Cases:**

- **Silverman's/Scott's rule oversmooths multimodal data:** Both rules assume an underlying *unimodal Gaussian*! On the bimodal data above (`[-2, -1.5, -1.2]` and `[1.8, 2.0, 2.3]`), Silverman picks `h = 1.2545`, spilling massive phantom density (`0.118`) right into the empty gap at `x = 0.0`! Tune $h$ with cross-validated log-likelihood (`GridSearchCV` on `KernelDensity`).
- **Bandwidth matters 10× more than kernel choice:** Switching from Gaussian to Epanechnikov/tophat barely changes density quality; doubling $h$ changes smoothness drastically ($h \to 0$ creates Dirac spikes memorizing samples; $h \to \infty$ flattens everything).
- **Hard-support kernels output `log(0) = -inf`:** `tophat`, `epanechnikov`, `cosine`, and `linear` kernels assign exact `0` density outside distance $h$. On held-out points in sparse regions, `score_samples()` returns `-inf`, breaking log-likelihood CV! Use Gaussian (or exponential) kernels when scoring arbitrary test points.
- **Boundary leakage on bounded domains:** Standard KDE on positive data ($x \ge 0$, e.g., latency or age) or probabilities ($[0, 1]$) leaks probability mass into impossible regions ($x \lt 0$), underestimating true density near `0`. Transform with `log(x)` (and include the Jacobian $1/x$!) or apply boundary reflection.
- **Curse of dimensionality destroys KDE past $d \approx 4\text{--}6$:** Because the normalization factor is $h^{-d}$ and sample requirements explode exponentially with $d$, KDE quickly degrades into spiky islands surrounded by near-zero density. Reduce dimensionality or use GMMs/normalizing flows.
- **Log-space underflow in high-$N$/small-$h$ KDE:** Summing raw `exp(-0.5 * u**2)` flushes to `0.0` when all points are far from $x$ (`u > 39`). Compute `logsumexp(-0.5 * u**2) - log(N) - d*log(h) - 0.5*d*log(2*pi)` (which is what sklearn `KernelDensity.score_samples` returns — **log**-density, not density!).
- **Missing normalization in custom $d$-dim code:** Forgetting the $h^{-d}$ factor (writing `1 / (N * h)` instead of `1 / (N * h**d)`) breaks integral $= 1$.
- **Unscaled features distort isotropic bandwidth:** Scalar $h$ uses the same radius along every axis — standardize features first so a huge-scale column doesn't smear narrow columns.

**See:** [Curse of Dimensionality](#curse-of-dimensionality) · [PMF, PDF, and CDF](../00_math/probability_stats.md#pmf-pdf-and-cdf) · [Gaussian Mixture Models and EM](clustering_mixtures.md#gaussian-mixture-models-and-em) · **Learn more:** [scikit-learn Density Estimation](https://scikit-learn.org/stable/modules/density.html)
