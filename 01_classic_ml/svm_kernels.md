# SVMs and Kernels
> Scope: max-margin classifiers, hinge loss, the dual and support vectors, kernel methods, RBF tuning, SVR and kernel ridge with libsvm/scikit-learn defaults · **Related:** [README.md](README.md) · [linear_models.md](linear_models.md) · [dim_reduction.md](dim_reduction.md) · [ml_fundamentals.md](ml_fundamentals.md) · **Source:** Classic ML foundations

### Hard-Margin SVM

**What:** For linearly separable data, choose the hyperplane $w^\top x+b=0$ that maximises the gap to the nearest points. Fixing the scale so the closest points satisfy $y_i(w^\top x_i+b)=1$ makes the margin width $2/\Vert w\Vert$, so maximising margin means minimising $\tfrac12\Vert w\Vert^2$.

**Why/When:** The geometric starting point for SVMs; it explains why only boundary points matter and why large margins generalise.

**Key eq:**

$$\min_{w,b}\ \tfrac12\Vert w\Vert_2^2\quad\text{s.t.}\quad y_i(w^\top x_i+b)\ge1,\qquad \text{margin}=\frac{2}{\Vert w\Vert_2},\qquad \mathrm{dist}(x)=\frac{\lvert w^\top x+b\rvert}{\Vert w\Vert_2}$$

**Example:**

```python
import numpy as np
X = np.array([[2., 2], [3, 3], [0, 0], [-1, 0.5]]); y = np.array([1, 1, -1, -1])
w, b = np.array([0.5, 0.5]), -1.0                      # max-margin solution (support vectors: rows 0, 2)
f = X @ w + b
print((y * f).tolist())                                # [1.0, 2.0, 1.0, 1.25]  ==1 only on support vectors
print(round(2 / np.linalg.norm(w), 4))                 # 2.8284  margin width 2/||w||
print(round(abs(X[0] @ w + b) / np.linalg.norm(w), 4)) # 1.4142  geometric distance of an SV to the plane
w2, b2 = 10 * w, 10 * b                                # rescale: same hyperplane, min y*f is now 10 ...
print(round(2 / np.linalg.norm(w2), 4), (y * (X @ w2 + b2)).min())  # 0.2828 10.0  ... so 2/||w|| is valid only when min y*f = 1
```

**Gotchas & Edge Cases:**

- **Infeasible when not separable:** a single mislabelled point or overlapping class makes the constraints unsatisfiable. In `SVC` a very large `C` (for example `1e10`) approximates a hard margin but is numerically fragile and can need many iterations.
- **Scale normalisation is a convention:** only the direction of $(w,b)$ is meaningful; the constraint $\min_i y_if(x_i)=1$ fixes the scale (last line above). Quoting $2/\Vert w\Vert$ without that normalisation is wrong.
- **Feature units set the margin:** the margin is measured in raw feature units, so a feature in large units dominates $\Vert w\Vert$. Standardise before fitting (inside a pipeline, fitted on the training fold only).
- **Only support vectors matter:** deleting any non-support point leaves the solution unchanged, but moving or flipping one support vector changes it, so the hard margin is highly sensitive to outliers.
- **Label convention:** the maths uses $y\in\lbrace-1,+1\rbrace$. scikit-learn accepts arbitrary labels and maps them internally; `decision_function>0` means `classes_[1]`.
- **Intercept is free:** $b$ is not penalised in `SVC`. `LinearSVC` (liblinear) penalises it via `intercept_scaling`, so its hyperplane differs slightly even with the same `C`.
- **Margin does not bound error alone:** generalisation bounds scale with $R^2/\gamma^2$ (data radius over margin), independent of dimension, but the bound is loose in practice and says nothing when the margin is tiny relative to the radius.
- **Implicit bias link:** on separable data, gradient descent on logistic or exponential loss converges in direction to this max-margin solution, which connects SVMs to unregularised linear classifiers.

**See:** [Lagrange Multipliers and KKT](../00_math/calculus_autodiff.md#lagrange-multipliers-and-kkt) · [Vectors and Norms](../00_math/linear_algebra.md#vectors-and-norms) · [Dot Product and Cosine Similarity](../00_math/linear_algebra.md#dot-product-and-cosine-similarity) · [Soft-Margin SVM and Hinge Loss](#soft-margin-svm-and-hinge-loss) · [Logistic Regression](linear_models.md#logistic-regression) · **Learn more:** [scikit-learn SVM](https://scikit-learn.org/stable/modules/svm.html) · [Wikipedia: SVM](https://en.wikipedia.org/wiki/Support_vector_machine)

---

### Soft-Margin SVM and Hinge Loss

**What:** Slack variables $\xi_i\ge0$ let points violate the margin at cost $C\xi_i$. Eliminating $\xi$ gives an unconstrained problem: L2-regularised hinge loss $\max(0,1-y_if(x_i))$, where $0<\xi\le1$ marks a margin violator and $\xi>1$ a misclassified point. Large $C$ approaches the hard margin.

**Why/When:** Real, noisy data; the SVM loss that sits beside log loss and squared loss as a convex surrogate for 0-1 error.

**Key eq:**

$$\min_{w,b}\ \tfrac12\Vert w\Vert_2^2+C\sum_{i}\max\big(0,\,1-y_i(w^\top x_i+b)\big),\qquad \xi_i=\max(0,1-y_if(x_i))$$

**Example:**

```python
import numpy as np
X = np.array([[2., 2], [1.5, 1.0], [0.2, 0.2], [0, 0], [3, -0.5]]); y = np.array([1, 1, 1, -1, -1])
w, b = np.array([0.5, 0.5]), -1.0
m = y * (X @ w + b)                                   # y f(x)
xi = np.maximum(0, 1 - m)                             # hinge slack
print(m.round(2).tolist(), xi.round(2).tolist())      # [1.0, 0.25, -0.8, 1.0, -0.25] [0.0, 0.75, 1.8, 0.0, 1.25]
for C in [0.1, 1, 10]:                                # primal objective 0.5||w||^2 + C sum(xi)
    print(C, round(0.5 * w @ w + C * xi.sum(), 3))    # 0.1 0.63 | 1 4.05 | 10 38.25
print((m < 0).sum(), (xi > 0).sum())                  # 2 3  misclassified vs margin violators
```

**Gotchas & Edge Cases:**

- **`C` is inverse regularisation on a sum:** it multiplies the **sum** of hinge losses, so the best `C` grows with $n$ and rescaling the data changes it. `SVC` defaults to `C=1.0`; search a log grid such as $10^{-3}$ to $10^{3}$ together with the kernel parameter. Small `C` shrinks $w$ toward 0 and makes almost every point a support vector.
- **`LinearSVC` is not `SVC(kernel='linear')`:** `LinearSVC` (liblinear) uses **squared hinge** by default, penalises the intercept, defaults to `dual='auto'` in recent versions and scales roughly $O(n)$. `SVC` (libsvm) uses plain hinge, leaves the intercept free and scales between $O(n^2)$ and $O(n^3)$. Same `C`, different solutions.
- **Not differentiable at 1:** hinge has a kink at $y f=1$, so gradient methods use subgradients. `SGDClassifier(loss='hinge', alpha=...)` corresponds to $\alpha=1/(nC)$; losses `'log_loss'` and `'modified_huber'` give probabilities.
- **Scores are not probabilities:** `decision_function` is a signed margin (distance-like), not a calibrated posterior. Calibrate with `CalibratedClassifierCV` or see Platt scaling in [Dual Formulation and Support Vectors](#dual-formulation-and-support-vectors).
- **`class_weight='balanced'` rescales `C` per class:** $C_k=C\cdot n/(K\,n_k)$, so minority errors cost more; it moves the boundary toward the majority class and is distinct from resampling.
- **Convex surrogate, Fisher-consistent:** hinge minimisation targets $\mathrm{sign}(2\eta(x)-1)$, so it is classification-calibrated but throws away probability information, unlike log loss.
- **Convergence warnings:** `LinearSVC(max_iter=1000)` frequently warns on unscaled features; standardising helps more than raising `max_iter`.
- **Counting mistakes:** $\xi>1$ means misclassified (2 above) while $\xi>0$ also counts correctly classified margin violators (3 above); training hinge loss upper-bounds the 0-1 error count.

**See:** [Hard-Margin SVM](#hard-margin-svm) · [Logistic Regression](linear_models.md#logistic-regression) · [Class Imbalance](ml_fundamentals.md#class-imbalance) · [Convexity and Global Optima](../00_math/calculus_autodiff.md#convexity-and-global-optima) · [Calibration, Brier Score, and ECE](metrics.md#calibration-brier-score-and-ece) · **Learn more:** [Wikipedia: Hinge loss](https://en.wikipedia.org/wiki/Hinge_loss) · [scikit-learn SVM](https://scikit-learn.org/stable/modules/svm.html)

---

### Dual Formulation and Support Vectors

**What:** Lagrange duality rewrites the SVM as a quadratic program over one multiplier $\alpha_i$ per training point, with box constraints $0\le\alpha_i\le C$. Training data enter only through inner products, so the weight vector is $w=\sum_i\alpha_iy_ix_i$ and only points with $\alpha_i>0$, the support vectors, matter.

**Why/When:** It exposes the sparsity of SVMs and is the doorway to kernels; libsvm solves it with SMO.

**Key eq:**

$$\max_{\alpha}\ \sum_i\alpha_i-\tfrac12\sum_{i,j}\alpha_i\alpha_jy_iy_jk(x_i,x_j)\ \ \text{s.t.}\ \ \sum_i\alpha_iy_i=0,\ 0\le\alpha_i\le C,\qquad f(x)=\sum_i\alpha_iy_ik(x_i,x)+b$$

**Example:**

```python
import numpy as np
X = np.array([[0., 0], [2, 2], [3, 3]]); y = np.array([-1., 1, 1])
S = [0, 1]                                            # candidate support set
Q = (y[S, None] * y[S]) * (X[S] @ X[S].T)             # Q_ij = y_i y_j x_i.x_j
A = np.block([[Q, y[S, None]], [y[S][None], np.zeros((1, 1))]])
sol = np.linalg.solve(A, np.r_[np.ones(2), 0])        # KKT: Q a + b y = 1, y.a = 0
a, b = sol[:2], sol[2]; w = (a * y[S]) @ X[S]
print(a.round(4).tolist(), round(b, 4), w.round(4).tolist())  # [0.25, 0.25] -1.0 [0.5, 0.5]
print((y * (X @ w + b)).round(2).tolist())            # [1.0, 1.0, 2.0]  point 3 has margin 2 > 1 => alpha=0
```

**Gotchas & Edge Cases:**

- **Complementary slackness:** $\alpha_i=0\Rightarrow y_if\ge1$ (inside, non-support); $0\lt\alpha_i\lt C\Rightarrow y_if=1$ (free SVs on the margin); $\alpha_i=C\Rightarrow y_if\le1$ (bounded SVs: violators or errors). The bias $b$ is recovered by averaging over free SVs.
- **What scikit-learn exposes:** `dual_coef_` stores the **signed** $y_i\alpha_i$ for support vectors only, alongside `support_`, `support_vectors_`, `n_support_` (per class) and `intercept_`. For a linear kernel, `coef_ = dual_coef_ @ support_vectors_`.
- **`SVC(probability=True)` is expensive:** it fits Platt scaling by an internal 5-fold cross-validation, multiplying training time, and `predict_proba` can disagree with `predict` because the sigmoid is fitted separately. Results depend on `random_state`; for speed prefer `decision_function` or `CalibratedClassifierCV`.
- **Multiclass is one-vs-one:** `SVC` trains $K(K-1)/2$ binary machines internally; `decision_function_shape='ovr'` merely reshapes the scores into a $K$-column array and does not change what was trained.
- **Cost:** libsvm training is between $O(n^2)$ and $O(n^3)$ and the kernel cache (`cache_size=200` MB by default) dominates memory; past roughly $10^5$ rows use `LinearSVC`, `SGDClassifier`, or a kernel approximation plus a linear model.
- **SV count tracks noise:** the fraction of support vectors upper-bounds the leave-one-out error, so a model with $n_{\mathrm{SV}}\approx n$ is memorising. More noise or a smaller `C` means more SVs and slower prediction ($O(n_{\mathrm{SV}})$ per query).
- **Non-unique multipliers:** duplicate or collinear support points make $\alpha$ non-unique even though $f$ is unique; do not compare $\alpha$ across solvers.
- **Primal vs dual choice:** for linear models with $n\gg p$ solve the primal; for $p\gg n$ or any kernel solve the dual. Strong duality holds because the problem is a convex QP with a feasible point.

**See:** [Lagrange Multipliers and KKT](../00_math/calculus_autodiff.md#lagrange-multipliers-and-kkt) · [Convexity and Global Optima](../00_math/calculus_autodiff.md#convexity-and-global-optima) · [Hard-Margin SVM](#hard-margin-svm) · [The Kernel Trick and Mercer Condition](#the-kernel-trick-and-mercer-condition) · [Calibration, Brier Score, and ECE](metrics.md#calibration-brier-score-and-ece) · **Learn more:** [scikit-learn SVM](https://scikit-learn.org/stable/modules/svm.html) · [Wikipedia: SVM](https://en.wikipedia.org/wiki/Support_vector_machine)

---

### The Kernel Trick and Mercer Condition

**What:** A kernel $k(x,z)=\langle\phi(x),\phi(z)\rangle$ returns the inner product in a feature space without building $\phi$. By Mercer's theorem a symmetric $k$ is valid exactly when every finite Gram matrix $K_{ij}=k(x_i,x_j)$ is positive semi-definite. The representer theorem then says the optimum lies in $\mathrm{span}\lbrace k(x_i,\cdot)\rbrace$.

**Why/When:** Lets linear algorithms (SVM, ridge, PCA, GP) fit nonlinear functions at the cost of an $n\times n$ Gram matrix.

**Key eq:**

$$c^\top Kc\ge0\ \ \forall c,\qquad f^{\ast}(x)=\sum_{i=1}^{n}\alpha_i\,k(x_i,x),\qquad (x^\top z)^2=\phi(x)^\top\phi(z),\ \ \phi(x)=\big(x_1^2,\ \sqrt2\,x_1x_2,\ x_2^2\big)$$

**Example:**

```python
import numpy as np
X = np.array([[1., 2], [3, 1], [0, 1], [2, 2]])
phi = lambda x: np.array([x[0] ** 2, np.sqrt(2) * x[0] * x[1], x[1] ** 2])
K = (X @ X.T) ** 2                                    # poly kernel (x.z)^2, no feature map needed
Phi = np.array([phi(x) for x in X])
print(np.allclose(K, Phi @ Phi.T), np.linalg.eigvalsh(K).min().round(4) >= -1e-9)  # True True
D = ((X[:, None] - X[None]) ** 2).sum(-1)             # squared distances
for name, Kb in [("-||x-z||^2", -D), ("sigmoid tanh(2x.z-5)", np.tanh(2 * X @ X.T - 5))]:
    print(name, np.linalg.eigvalsh(Kb).min().round(3))   # -||x-z||^2 -13.062 | sigmoid tanh(2x.z-5) -1.49  (negative => not PSD)
```

**Gotchas & Edge Cases:**

- **Non-PSD kernels break convexity:** the sigmoid kernel $\tanh(\gamma x^\top z+r)$ is PSD only for some parameters, and $-\Vert x-z\Vert^2$ is merely conditionally PD. libsvm still runs, but the dual is no longer convex and may converge to a poor stationary point. Check `np.linalg.eigvalsh(K).min()` on a sample.
- **Closure rules:** sums, products, positive scalings, and pointwise limits of valid kernels are valid; differences are not. $\exp(k)$ and polynomials with non-negative coefficients of a valid kernel are valid.
- **Precomputed kernels:** `kernel='precomputed'` needs an $n\times n$ train Gram matrix and an $n_{\mathrm{test}}\times n_{\mathrm{train}}$ block at predict time, with columns in training order; mixing them up fails silently only in shape-compatible square cases.
- **Memory:** the Gram matrix is $8n^2$ bytes in float64; $n=10^5$ needs about 80 GB. Use Nystroem or random Fourier features, or subsample.
- **Numerical PSD violations:** floating-point Gram matrices have eigenvalues like $-10^{-12}$; clip them or add jitter $\varepsilon I$ before Cholesky.
- **Normalise kernels:** $\tilde k(x,z)=k(x,z)/\sqrt{k(x,x)k(z,z)}$ makes all points unit norm in feature space and removes magnitude effects, the cosine analogue.
- **Representer theorem requires an RKHS-norm penalty:** it holds when the regulariser is a nondecreasing function of $\Vert f\Vert_{\mathcal H}$; it does not hold for arbitrary losses with $\ell_1$ penalties on $\alpha$.
- **Kernels on structured data:** string, graph and set kernels work if PSD; always verify the Mercer condition on a sample rather than assuming it.
- **Centre for kernel PCA, not SVM:** kernel PCA needs the centred Gram matrix $HKH$; SVMs absorb the mean in $b$.

**See:** [Eigenvalues and Eigendecomposition](../00_math/linear_algebra.md#eigenvalues-and-eigendecomposition) · [Special Matrices](../00_math/linear_algebra.md#special-matrices) · [Dual Formulation and Support Vectors](#dual-formulation-and-support-vectors) · [Common Kernels and RBF](#common-kernels-and-rbf) · [Kernel PCA and Incremental SVD](dim_reduction.md#kernel-pca-and-incremental-svd) · **Learn more:** [Wikipedia: Mercer's theorem](https://en.wikipedia.org/wiki/Mercer%27s_theorem) · [Wikipedia: Kernel method](https://en.wikipedia.org/wiki/Kernel_method)

---

### Common Kernels and RBF

**What:** Linear $x^\top z$, polynomial $(\gamma_{\mathrm{poly}}x^\top z+r)^d$ and the Gaussian RBF $\exp(-\gamma_{\mathrm{rbf}}\Vert x-z\Vert^2)$ are the standard choices. RBF is a universal similarity with an infinite-dimensional feature space; $\gamma_{\mathrm{rbf}}=1/(2\sigma^2)$ sets how fast similarity decays with distance.

**Why/When:** RBF is the default nonlinear kernel for SVM, kernel ridge, kernel PCA and GPs on standardised, moderate-dimensional data.

**Key eq:**

$$k_{\mathrm{rbf}}(x,z)=e^{-\gamma_{\mathrm{rbf}}\Vert x-z\Vert^2}=e^{-\Vert x-z\Vert^2/(2\sigma^2)},\qquad k_{\mathrm{poly}}=(\gamma_{\mathrm{poly}}x^\top z+r)^d,\qquad \gamma_{\mathrm{scale}}=\frac{1}{p\,\mathrm{Var}(X)}$$

**Example:**

```python
import numpy as np
X = np.array([[0., 0], [1, 0], [3, 0]])
D = ((X[:, None] - X[None]) ** 2).sum(-1)
for g in [0.01, 0.5, 5]:                              # K = exp(-gamma * ||x-z||^2)
    K = np.exp(-g * D); print(g, K[0, 1].round(4), K[0, 2].round(4))   # 0.01 0.99 0.9139 | 0.5 0.6065 0.0111 | 5 0.0067 0.0
print(np.round(np.exp(-D / (2 * 2.0 ** 2))[0], 4).tolist())  # [1.0, 0.8825, 0.3247]  gamma = 1/(2 sigma^2), sigma=2
X2 = np.random.default_rng(0).normal(size=(200, 4)) * 5
print(round(1 / (4 * X2.var()), 5))                   # 0.00999  sklearn gamma='scale' = 1/(n_features * X.var())
```

**Gotchas & Edge Cases:**

- **$\gamma_{\mathrm{rbf}}$ extremes:** as $\gamma_{\mathrm{rbf}}\to0$ the kernel matrix tends to all ones (0.99 for neighbours above) and the model is nearly linear and underfits; as $\gamma_{\mathrm{rbf}}\to\infty$ it tends to the identity (0.0067 vs 0.0), so every point is its own support vector, training accuracy is 100% and test accuracy collapses to the prior.
- **Scikit-learn defaults:** `gamma='scale'` ($1/(p\cdot\mathrm{Var}(X))$, with variance over **all** entries of `X`) is the default; `'auto'` is $1/p$. Because `'scale'` uses the whole-matrix variance, features on different scales are not equalised; standardise first.
- **Tune `C` and $\gamma_{\mathrm{rbf}}$ jointly:** use a log grid ($C\in[10^{-2},10^{3}]$, $\gamma_{\mathrm{rbf}}\in[10^{-4},10^{1}]$) with cross-validation inside a pipeline. High $\gamma_{\mathrm{rbf}}$ with high `C` overfits hardest; low both underfits. Good models lie along a diagonal.
- **Median heuristic:** set $\sigma$ to the median pairwise distance, i.e. $\gamma_{\mathrm{rbf}}=1/(2\,\mathrm{median}^2)$, as a starting point.
- **High-dimensional concentration:** in large $p$ pairwise distances become nearly equal, so RBF values are near-constant for any $\gamma_{\mathrm{rbf}}$ in a narrow band; reduce dimension or use a task-specific metric.
- **Polynomial kernel defaults:** `degree=3`, `coef0=0` (homogeneous, so only degree-3 monomials), and `gamma='scale'`. Without scaling, $(x^\top z)^d$ can overflow; with `coef0>0` lower-order terms enter.
- **Categoricals:** RBF on integer-coded categories imposes a fake metric; one-hot encode, or use a Hamming or Gower kernel.
- **Scale-up:** for $n\gtrsim10^5$ use `Nystroem` or `RBFSampler` (random Fourier features) with a linear model, accepting an approximation error that shrinks as the feature count grows.

**See:** [The Kernel Trick and Mercer Condition](#the-kernel-trick-and-mercer-condition) · [Feature Scaling and Encoding](ml_fundamentals.md#feature-scaling-and-encoding) · [Distance Metrics](instance_bayes.md#distance-metrics) · [Curse of Dimensionality](instance_bayes.md#curse-of-dimensionality) · [Cross-Validation Strategies](ml_fundamentals.md#cross-validation-strategies) · **Learn more:** [scikit-learn SVM](https://scikit-learn.org/stable/modules/svm.html) · [Wikipedia: Kernel method](https://en.wikipedia.org/wiki/Kernel_method)

---

### Support Vector Regression and Kernel Ridge

**What:** SVR fits a function with an $\varepsilon$-insensitive loss that ignores errors inside a tube of half-width $\varepsilon$, which makes the solution sparse in support vectors. Kernel ridge regression (KRR) uses squared loss with an RKHS penalty, solving $\alpha=(K+\lambda_{\mathrm{ridge}}I)^{-1}y$ in closed form and keeping every point active.

**Why/When:** Nonlinear regression on small and medium $n$; KRR equals the Gaussian-process posterior mean, SVR gives sparse, outlier-tolerant fits.

**Key eq:**

$$\ell_\varepsilon(r)=\max(0,\lvert r\rvert-\varepsilon),\qquad \hat\alpha_{\mathrm{krr}}=(K+\lambda_{\mathrm{ridge}}I)^{-1}y,\qquad f(x)=\sum_i\alpha_i\,k(x_i,x)$$

**Example:**

```python
import numpy as np
x = np.linspace(0, 3, 7)[:, None]; y = np.sin(x[:, 0]); xs = np.array([[1.5]])
K = lambda A, B, g=1.0: np.exp(-g * ((A[:, None] - B[None]) ** 2).sum(-1))
for lam in [1e-8, 1e-2, 1.0]:                         # KRR: alpha = (K + lam I)^-1 y (no intercept)
    a = np.linalg.solve(K(x, x) + lam * np.eye(7), y)
    print(lam, (K(xs, x) @ a).round(4).tolist(), round(abs(a).max(), 2))   # 1e-08 [0.9975] 2.56 | 0.01 [0.9891] 0.95 | 1.0 [0.7314] 0.27
eps_loss = lambda r, e: np.maximum(0, np.abs(r) - e)  # SVR: zero inside the epsilon tube
print(eps_loss(np.array([-0.5, -0.05, 0.05, 0.3]), 0.1).round(2).tolist())   # [0.4, 0.0, 0.0, 0.2]
print(round(np.sin(1.5), 4))                          # 0.9975  true value at x=1.5
```

**Gotchas & Edge Cases:**

- **$\varepsilon$ and `C` live in target units:** `SVR(epsilon=0.1, C=1.0)` assumes $y$ is roughly unit scale. If $y\sim10^4$ the tube is negligible and `C=1` underfits; standardise the target with `TransformedTargetRegressor`.
- **No intercept in `KernelRidge`:** it fits none, so an RBF fit reverts to 0 away from the data. Centre $y$ yourself (or add a constant kernel term); `SVR` does fit an intercept.
- **Sparse vs dense:** points inside the $\varepsilon$-tube get $\alpha=0$ (sparse prediction), whereas KRR's $\alpha$ is dense. Both pay $O(n)$ per query unless SVR's sparsity is high.
- **Ill-conditioning as $\lambda_{\mathrm{ridge}}\to0$:** RBF Gram matrices are nearly singular, so $\max\lvert\alpha\rvert$ grows (2.56 at $10^{-8}$ vs 0.27 at 1.0) and the interpolant oscillates. `KernelRidge(alpha=1.0)` is the default; solve with Cholesky, not an inverse.
- **Leave-one-out is free:** residual$_i=\alpha_i/[(K+\lambda_{\mathrm{ridge}}I)^{-1}]_{ii}$, so cross-validating $\lambda_{\mathrm{ridge}}$ and $\gamma_{\mathrm{rbf}}$ costs one factorisation per setting.
- **Scaling:** KRR is $O(n^3)$ time and $O(n^2)$ memory; SVR training is between $O(n^2)$ and $O(n^3)$. For large $n$ use Nystroem features plus ridge, or sparse GPs.
- **Multi-output:** KRR solves all targets with one factorisation (pass a matrix `y`); `SVR` needs `MultiOutputRegressor` and one fit per target.
- **`NuSVR` reparameterises:** $\nu\in(0,1]$ upper-bounds the fraction of points outside the tube and lower-bounds the fraction of support vectors, trading `epsilon` for a more interpretable knob.
- **Extrapolation:** with a local kernel such as RBF predictions fall to the intercept (SVR) or 0 (KRR) outside the data; use a polynomial or linear component if trends must continue.

**See:** [Ridge Regression](linear_models.md#ridge-regression) · [Regression Metrics](metrics.md#regression-metrics) · [Linear Systems, Least Squares, and Pseudoinverse](../00_math/linear_algebra.md#linear-systems-least-squares-and-pseudoinverse) · [Common Kernels and RBF](#common-kernels-and-rbf) · [Kernel Density Estimation](instance_bayes.md#kernel-density-estimation) · **Learn more:** [scikit-learn kernel ridge](https://scikit-learn.org/stable/modules/kernel_ridge.html) · [scikit-learn SVM](https://scikit-learn.org/stable/modules/svm.html)
