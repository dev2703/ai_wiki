# Linear Models
> Scope: least squares, penalised regression, logistic/softmax classifiers, GLMs, robust fits and basis expansions with their scikit-learn defaults · **Related:** [README.md](README.md) · [ml_fundamentals.md](ml_fundamentals.md) · [metrics.md](metrics.md) · [svm_kernels.md](svm_kernels.md) · **Source:** Classic ML foundations

### Ordinary Least Squares

**What:** OLS picks $\hat\beta$ minimising the squared residuals $\Vert y-X\beta\Vert_2^2$. The normal-equation geometry lives in the linear-algebra card; the statistical delta is that under Gauss–Markov assumptions $\hat\beta$ is the best linear unbiased estimator, with a closed-form covariance that gives standard errors, t-tests and intervals.

**Why/When:** Default baseline for regression, covariate adjustment in experiments, and linear probes on frozen embeddings.

**Key eq:**

$$\hat\beta=(X^\top X)^{-1}X^\top y,\qquad \hat\sigma^2=\frac{\Vert y-X\hat\beta\Vert_2^2}{n-p},\qquad \widehat{\mathrm{Cov}}(\hat\beta)=\hat\sigma^2(X^\top X)^{-1}$$

**Example:**

```python
import numpy as np
X = np.c_[np.ones(5), [1., 2, 3, 4, 5]]; y = np.array([1.1, 1.9, 3.2, 3.9, 5.1])
b = np.linalg.lstsq(X, y, rcond=None)[0]
r = y - X @ b; s2 = r @ r / (5 - 2)                  # divide by n-p, not n
se = np.sqrt(s2 * np.diag(np.linalg.inv(X.T @ X)))   # SE(b_j) = sqrt(s2 [(X'X)^-1]_jj)
print(b.round(4).tolist(), se.round(4).tolist())     # [0.04, 1.0] [0.1625, 0.049]
print((b / se).round(2).tolist())                    # [0.25, 20.41]  t-statistics
print(round(1 - r @ r / ((y - y.mean()) ** 2).sum(), 4))  # 0.9929  R^2
h = np.diag(X @ np.linalg.inv(X.T @ X) @ X.T)        # leverages sum to p
print(h.round(2).tolist(), h.sum().round(4))         # [0.6, 0.3, 0.2, 0.3, 0.6] 2.0
```

**Gotchas & Edge Cases:**

- **Divisor is $n-p$, not $n$:** $\hat\sigma^2=\mathrm{RSS}/(n-p)$ is unbiased (here $5-2=3$); the MLE under Gaussian noise divides by $n$ and underestimates. $p$ counts the intercept column.
- **Never invert $X^\top X$ in production:** forming it squares the condition number ($\kappa(X^\top X)=\kappa(X)^2$). `np.linalg.lstsq`, QR or SVD solve the problem directly; the `inv` above is only to read off standard errors on a tiny well-conditioned design.
- **Rank deficiency:** perfectly collinear columns make $X^\top X$ singular and the solution non-unique. `LinearRegression` (scipy `lstsq`) silently returns the minimum-norm solution, so coefficients are arbitrary even though predictions are fine. Check `np.linalg.matrix_rank(X)` and variance inflation factors before interpreting coefficients.
- **Dummy-variable trap:** a full one-hot block plus an intercept is exactly rank-deficient. Use `OneHotEncoder(drop='first')` for unregularised OLS; regularised models do not need the drop.
- **Normality is not required for BLUE:** Gauss–Markov needs only zero-mean, uncorrelated, equal-variance errors. Exact t and F tests need Gaussian errors (or large $n$); under heteroscedasticity use robust (HC3) standard errors. scikit-learn exposes **no** standard errors or p-values; use `statsmodels`.
- **$R^2$ conventions:** without an intercept `statsmodels` reports an uncentred $R^2$, whereas `sklearn.metrics.r2_score` is always centred and goes negative when the model is worse than predicting the mean, which is common on a held-out set.
- **Leverage and influence:** $h_{ii}=x_i^\top(X^\top X)^{-1}x_i$ sums to $p$ (2.0 above); the end points carry 0.6 each. Residual variance is $\sigma^2(1-h_{ii})$, so raw residuals understate error at high-leverage points. Cook's distance combines leverage and residual size.
- **$p\ge n$ interpolates:** with more features than rows the fit is exact ($R^2=1$), the solution is min-norm, and test error is unbounded in the double-descent peak at $p\approx n$. Add a penalty (see [Ridge Regression](#ridge-regression)).
- **Units change coefficients, not predictions:** rescaling a column rescales its coefficient and standard error, leaving $t$ and predictions unchanged. Standardise only to compare magnitudes or before penalising.

**See:** [Linear Systems, Least Squares, and Pseudoinverse](../00_math/linear_algebra.md#linear-systems-least-squares-and-pseudoinverse) · [Orthogonal Projections](../00_math/linear_algebra.md#orthogonal-projections) · [MLE and MAP](../00_math/probability_stats.md#mle-and-map) · [Regression Metrics](metrics.md#regression-metrics) · [Robust Regression](#robust-regression) · **Learn more:** [scikit-learn linear models](https://scikit-learn.org/stable/modules/linear_model.html) · [Wikipedia: OLS](https://en.wikipedia.org/wiki/Ordinary_least_squares) · [CS229 notes](https://cs229.stanford.edu/notes2022fall/main_notes.pdf)

---

### Ridge Regression

**What:** Ridge adds an $\ell_2$ penalty $\lambda_{\mathrm{ridge}}\Vert\beta\Vert_2^2$ to least squares. In the SVD basis it shrinks each direction by $\sigma_i^2/(\sigma_i^2+\lambda_{\mathrm{ridge}})$, so low-variance directions are damped hardest; it equals the MAP estimate under a Gaussian prior and is always solvable.

**Why/When:** Collinear features, $p\ge n$, and any model where variance dominates; the template for weight decay.

**Key eq:**

$$\hat\beta_{\mathrm{ridge}}=(X^\top X+\lambda_{\mathrm{ridge}}I)^{-1}X^\top y=\sum_i\frac{\sigma_i}{\sigma_i^2+\lambda_{\mathrm{ridge}}}(u_i^\top y) v_i,\qquad \lambda_{\mathrm{ridge}}=\sigma_{\varepsilon}^2/\tau^2$$

**Example:**

```python
import numpy as np
X = np.array([[1., 1.01], [2., 2.0], [3., 2.99], [4., 4.02]]); y = np.array([2., 4.1, 5.9, 8.0])
Xc, yc = X - X.mean(0), y - y.mean()               # centre => intercept is unpenalised
for lam in [0, 0.1, 10]:
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(2), Xc.T @ yc)
    print(lam, (w + 0.0).round(4).tolist())        # 0 [-0.525, 2.5] | 0.1 [0.9747, 0.9839] | 10 [0.4945, 0.4956]
s = np.linalg.svd(Xc, compute_uv=False)
print((s ** 2 / (s ** 2 + 0.1)).round(4).tolist())  # [0.9901, 0.0024]  shrink factor per singular direction
```

**Gotchas & Edge Cases:**

- **Intercept is not penalised:** scikit-learn centres $X$ and $y$ when `fit_intercept=True`. PyTorch `weight_decay` applies to every tensor in the param group, **including biases and norm gains**, unless you split parameter groups. With SGD, `weight_decay=`$\lambda_{\mathrm{wd}}$ adds $\lambda_{\mathrm{wd}}w$ to the gradient, i.e. a penalty $\tfrac{\lambda_{\mathrm{wd}}}{2}\Vert w\Vert^2$; AdamW decouples the decay from the adaptive step.
- **Not scale invariant:** the penalty treats all coefficients equally, so a feature in millimetres is penalised far less than the same feature in metres. `Ridge` does not scale for you; put `StandardScaler` in a pipeline fitted on the training fold only.
- **`alpha` scalings differ across estimators:** `Ridge` minimises $\Vert y-Xw\Vert^2+\alpha\Vert w\Vert^2$ (no $1/n$), `Lasso`/`ElasticNet` use $\tfrac{1}{2n}\Vert y-Xw\Vert^2$, and `LogisticRegression` uses inverse strength `C` on a **sum** of losses. The same numeric `alpha` is therefore not comparable across them.
- **Ill-conditioned limit:** at $\lambda_{\mathrm{ridge}}=0$ the nearly collinear design gives the unstable $[-0.525, 2.5]$; a tiny penalty gives $[0.9747, 0.9839]$. The shrink factor 0.0024 shows the near-null direction is almost erased. As $\lambda_{\mathrm{ridge}}\to\infty$, $\hat\beta\to0$ (intercept-only model); as $\lambda_{\mathrm{ridge}}\to0^+$ with $p>n$ the solution tends to the **minimum-norm** interpolant.
- **No sparsity, deliberately biased:** coefficients shrink but never hit exactly zero, and classical t-tests no longer apply because the estimator is biased. Use a Bayesian or bootstrap interval if you need uncertainty.
- **Fixed $\lambda_{\mathrm{ridge}}$ weakens as $n$ grows:** the loss sums over rows but the penalty does not, so the same `alpha` regularises less on more data. Re-tune with CV; `RidgeCV` computes efficient leave-one-out (generalised CV) over an `alphas` grid via SVD.
- **Solvers matter:** `solver='auto'` picks Cholesky for dense data, `sparse_cg`/`lsqr` for large sparse data, and `sag`/`saga` only converge quickly on standardised features.
- **Dual form for $p\gg n$:** $\hat\beta=X^\top(XX^\top+\lambda_{\mathrm{ridge}}I)^{-1}y$ costs $O(n^3)$ instead of $O(p^3)$ and is the linear case of kernel ridge regression.

**See:** [Regularization and L1 vs L2](ml_fundamentals.md#regularization-and-l1-vs-l2) · [SVD and Low-Rank Approximation](../00_math/linear_algebra.md#svd-and-low-rank-approximation) · [MLE and MAP](../00_math/probability_stats.md#mle-and-map) · [Support Vector Regression and Kernel Ridge](svm_kernels.md#support-vector-regression-and-kernel-ridge) · [Feature Scaling and Encoding](ml_fundamentals.md#feature-scaling-and-encoding) · **Learn more:** [scikit-learn linear models](https://scikit-learn.org/stable/modules/linear_model.html) · [Wikipedia: Ridge regression](https://en.wikipedia.org/wiki/Ridge_regression)

---

### Lasso and Elastic Net

**What:** Lasso penalises $\Vert w\Vert_1$, which zeroes coefficients exactly through soft-thresholding; elastic net adds an $\ell_2$ term so correlated features are kept or dropped together. With an orthogonal design each coefficient is just the OLS value passed through $\mathrm{soft}(z,t)=\mathrm{sign}(z)\max(\lvert z\rvert-t,0)$.

**Why/When:** Feature selection with $p\gg n$ (genomics, text), sparse linear probes, and any setting where an interpretable subset of features matters.

**Key eq:**

$$\min_w\ \frac{1}{2n}\Vert y-Xw\Vert_2^2+\alpha\rho \Vert w\Vert_1+\frac{\alpha(1-\rho)}{2}\Vert w\Vert_2^2,\qquad \hat w_j=\frac{\mathrm{soft}(\hat w_j^{\mathrm{ols}}, \alpha\rho)}{1+\alpha(1-\rho)}\ \ (X^\top X=nI)$$

**Example:**

```python
import numpy as np
soft = lambda z, t: np.sign(z) * np.maximum(np.abs(z) - t, 0)
rng = np.random.default_rng(0)
Q, _ = np.linalg.qr(rng.normal(size=(50, 3))); X = Q * np.sqrt(50)   # X'X = n I
y = X @ np.array([2., 0.3, 0.]) + 0.1 * rng.normal(size=50)
ols = X.T @ y / 50                                    # OLS under orthogonal design
print(ols.round(4).tolist())                          # [1.9802, 0.2865, 0.0017]
print((soft(ols, 0.5) + 0.0).round(4).tolist())       # [1.4802, 0.0, 0.0]  lasso alpha=0.5: bias on the big one
print((ols / (1 + 0.5)).round(4).tolist())            # [1.3201, 0.191, 0.0011]  ridge: shrinks, never exactly 0
print((soft(ols, 0.25) / 1.25 + 0.0).round(4).tolist())  # [1.3841, 0.0292, 0.0]  elastic net alpha=0.5, l1_ratio=0.5
```

**Gotchas & Edge Cases:**

- **Objective scaling:** scikit-learn's `Lasso(alpha=...)` uses $\tfrac{1}{2n}\Vert y-Xw\Vert^2$, so $\alpha_{\max}=\max_j\lvert X_j^\top y\rvert/n$ (centred data) is the smallest value giving the all-zero model, and `lasso_path` starts there. Under the $\tfrac{1}{2n}$ loss, `alpha * l1_ratio` corresponds to $\lambda_{\mathrm{lasso}}$ in [Regularization and L1 vs L2](ml_fundamentals.md#regularization-and-l1-vs-l2); the same `alpha` means a different shrinkage than in `Ridge`.
- **Correlated features:** lasso keeps one feature of a correlated group arbitrarily and the choice flips across bootstrap samples; elastic net's $\ell_2$ term gives a grouping effect. Selection stability, not just accuracy, should be checked.
- **Cardinality limit:** lasso selects at most $\min(n,p)$ features, so with $p>n$ it cannot keep more than $n$ even when more are relevant.
- **Bias on large coefficients:** the true weight 2 shrinks to 1.4802 at $\alpha=0.5$. Refit OLS on the selected support (relaxed lasso) or use adaptive-lasso weights if unbiased magnitudes matter.
- **Post-selection inference is invalid:** naive p-values and intervals computed after lasso selection ignore the selection step. Use sample splitting or selective-inference methods.
- **Convergence:** coordinate descent has `max_iter=1000` and `tol=1e-4`; unscaled features trigger `ConvergenceWarning`. `selection='random'` can help on correlated designs.
- **`l1_ratio` edge cases:** `ElasticNet(l1_ratio=1)` is lasso and `l1_ratio=0` is ridge, though scikit-learn's docstring notes that `l1_ratio` $\le0.01$ is unreliable (call `Ridge` instead). `ElasticNetCV` searches `alpha` and `l1_ratio` jointly.
- **Gradient methods never reach exact zeros:** the subgradient of $\lvert w\rvert$ at 0 oscillates under SGD/Adam. Exact sparsity needs proximal steps (soft-threshold after each update) or coordinate descent.
- **Logistic L1 needs the right solver:** `LogisticRegression(penalty='l1')` works only with `solver='liblinear'` or `'saga'`; the default `lbfgs` raises an error. `liblinear` also penalises the intercept.

**See:** [Regularization and L1 vs L2](ml_fundamentals.md#regularization-and-l1-vs-l2) · [Vectors and Norms](../00_math/linear_algebra.md#vectors-and-norms) · [Convexity and Global Optima](../00_math/calculus_autodiff.md#convexity-and-global-optima) · [Ridge Regression](#ridge-regression) · [Data Leakage](ml_fundamentals.md#data-leakage) · **Learn more:** [scikit-learn linear models](https://scikit-learn.org/stable/modules/linear_model.html) · [Wikipedia: Lasso](https://en.wikipedia.org/wiki/Lasso_(statistics))

---

### Logistic Regression

**What:** Models the log-odds of the positive class as linear in $x$, so $P(y=1\mid x)=\sigma(w^\top x+b)$. Training minimises the convex negative log-likelihood (log loss); Newton's method (IRLS) converges in a handful of steps, and the gradient is the residual $X^\top(p-y)$.

**Why/When:** Calibrated linear baseline for tabular classification, the last layer of binary classifiers, and the model behind odds-ratio reporting.

**Key eq:**

$$\mathrm{NLL}=-\sum_i\big[y_i\log p_i+(1-y_i)\log(1-p_i)\big],\qquad \nabla=X^\top(p-y),\qquad H=X^\top S X,\ \ S=\mathrm{diag}\big(p_i(1-p_i)\big)$$

**Example:**

```python
import numpy as np
x = np.array([-2., -1, 0, 1, 2, 3]); y = np.array([0., 0, 1, 0, 1, 1])
X = np.c_[np.ones(6), x]; w = np.zeros(2)
for it in range(5):                                   # Newton / IRLS
    p = 1 / (1 + np.exp(-X @ w))
    nll = -(y * np.log(p) + (1 - y) * np.log(1 - p)).sum()
    print(it, w.round(4).tolist(), round(nll, 4))
    w = w + np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]), X.T @ (y - p))
# 0 [0.0, 0.0] 4.1589 | 1 [-0.4, 0.8] 2.6065 | 2 [-0.5549, 1.1098] 2.4849 | 3 [-0.6031, 1.2061] 2.478 | 4 [-0.607, 1.214] 2.478
print(w.round(4).tolist(), np.abs(X.T @ (y - 1 / (1 + np.exp(-X @ w)))).max().round(6))  # [-0.607, 1.214] 0.0  (score = 0)
```

**Gotchas & Edge Cases:**

- **Regularised by default:** `LogisticRegression(C=1.0)` applies an L2 penalty, and `C` is the **inverse** strength on a **sum** of losses ($\lambda_{\mathrm{wd}}=1/C$ relative to the summed loss). Plain maximum likelihood needs `penalty=None`; smaller `C` means stronger shrinkage, the opposite of `Ridge(alpha=...)`.
- **Perfect separation:** when a hyperplane separates the classes the MLE does not exist, $\Vert w\Vert\to\infty$ and the Hessian vanishes. `statsmodels` ≥0.14 emits `PerfectSeparationWarning` by default (older versions raised `PerfectSeparationError`); scikit-learn returns a finite answer only because the default L2 penalty and iteration cap stop it. Use regularisation or Firth's penalty.
- **Intercept penalty:** `solver='liblinear'` treats the intercept as an extra feature and penalises it (`intercept_scaling=1`); `lbfgs`, `newton-cg` and `saga` do not.
- **Convergence:** `max_iter=100` with `lbfgs` often raises `ConvergenceWarning` on unscaled features. Standardise first rather than just raising `max_iter`.
- **Probabilities shift under reweighting:** `class_weight='balanced'` improves recall but moves the intercept, so `predict_proba` no longer matches base rates. Re-calibrate, or add $\log\frac{\pi}{1-\pi}$ back (prior-shift correction).
- **Threshold 0.5 is arbitrary:** `predict` thresholds at 0.5 regardless of cost or prevalence; tune it against the cost matrix.
- **Coefficients are log-odds:** $e^{w_j}$ is an odds ratio, not a probability change, and logistic coefficients are non-collapsible: adding an independent covariate changes the other coefficients.
- **Numerical stability:** `1/(1+exp(-z))` overflows for very negative `z` in float32 and `log(p)` hits $-\infty$ at saturation; use `scipy.special.expit`/`log_expit`, `np.logaddexp`, or PyTorch `BCEWithLogitsLoss`.
- **Multiclass default:** recent scikit-learn versions fit the multinomial (softmax) model with `lbfgs`; one-vs-rest requires wrapping in `OneVsRestClassifier`.

**See:** [Log Loss and Multi-Class Scoring](metrics.md#log-loss-and-multi-class-scoring) · [Calibration, Brier Score, and ECE](metrics.md#calibration-brier-score-and-ece) · [Threshold Selection and Cost Matrices](metrics.md#threshold-selection-and-cost-matrices) · [Class Imbalance](ml_fundamentals.md#class-imbalance) · [MLE and MAP](../00_math/probability_stats.md#mle-and-map) · [Cross-Entropy](../00_math/information_theory.md#cross-entropy) · **Learn more:** [scikit-learn linear models](https://scikit-learn.org/stable/modules/linear_model.html) · [Wikipedia: Logistic regression](https://en.wikipedia.org/wiki/Logistic_regression)

---

### Softmax Regression

**What:** The multiclass generalisation of logistic regression: one linear score per class, converted to probabilities by softmax and trained with cross-entropy. The gradient is $X^\top(P-Y)/n$, the same residual form as the binary case, and the model is the last layer of every classification network.

**Why/When:** Multiclass linear baseline and probe, the output head of deep classifiers, and the case where class probabilities must sum to one.

**Key eq:**

$$P_{ik}=\frac{e^{x_i^\top w_k}}{\sum_{j}e^{x_i^\top w_j}},\qquad \mathcal L=-\frac1n\sum_i\log P_{i,y_i},\qquad \nabla_W\mathcal L=\frac1n X^\top(P-Y)$$

**Example:**

```python
import numpy as np
def sm(Z): Z = Z - Z.max(1, keepdims=True); E = np.exp(Z); return E / E.sum(1, keepdims=True)
X = np.array([[1., 0], [0, 1], [1, 1]]); y = np.array([0, 1, 2]); Y = np.eye(3)[y]
W = np.zeros((2, 3)); P = sm(X @ W)
print(P[0].round(4).tolist(), -np.log(P[np.arange(3), y]).mean().round(4))   # [0.3333, 0.3333, 0.3333] 1.0986  uniform, CE = ln 3
G = X.T @ (P - Y) / 3                                        # grad of mean CE: X'(P-Y)/n
print((G.round(4) + 0.0).tolist(), (G.sum(1).round(4) + 0.0).tolist())   # [[-0.1111, 0.2222, -0.1111], [0.2222, -0.1111, -0.1111]] [0.0, 0.0]
W2 = np.random.default_rng(0).normal(size=(2, 3)); W3 = W2 + np.array([[5.], [-3]])  # add a constant per row
print(np.allclose(sm(X @ W2), sm(X @ W3)))                   # True  same probabilities: not identifiable
```

**Gotchas & Edge Cases:**

- **Over-parameterised:** adding any constant to every class's weights for a feature leaves probabilities unchanged (shift invariance, last line above), and each gradient row sums to 0. The unpenalised Hessian is singular; fix it by pinning a reference class (`statsmodels` `MNLogit` drops class 0) or rely on the L2 penalty as scikit-learn does.
- **`CrossEntropyLoss` takes raw logits:** applying softmax first and then `nn.CrossEntropyLoss` double-softmaxes and silently flattens gradients. Use `log_softmax` plus NLL, or the fused loss.
- **One-vs-rest is a different model:** $K$ independent sigmoids do not sum to 1; scikit-learn's OvR `predict_proba` renormalises them post hoc, and the result is not the multinomial likelihood optimum.
- **Independence of irrelevant alternatives:** the odds between two classes ignore all others, so adding a near-duplicate class steals probability proportionally (the red-bus/blue-bus problem). Nested logit or tree models relax this.
- **Overflow and temperature:** logits of size 1000 overflow `exp` without the max-shift; dividing logits by a temperature $T<1$ sharpens and $T>1$ flattens probabilities, which is the knob used in calibration.
- **Class imbalance and priors:** the intercepts encode class frequencies; reweighting or resampling shifts them, so re-calibrate before using probabilities as such.
- **Linear boundaries only:** decision regions are convex polytopes; XOR-like structure needs features, kernels or a hidden layer.
- **Label smoothing and ties:** smoothing targets to $1-\varepsilon$ prevents weights from diverging on separable data; with exact ties `argmax` returns the first class.

**See:** [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · [Cross-Entropy](../00_math/information_theory.md#cross-entropy) · [Log-Space Arithmetic and Log-Sum-Exp](../00_math/calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) · [Logistic Regression](#logistic-regression) · [Log Loss and Multi-Class Scoring](metrics.md#log-loss-and-multi-class-scoring) · **Learn more:** [scikit-learn linear models](https://scikit-learn.org/stable/modules/linear_model.html) · [CS229 notes](https://cs229.stanford.edu/notes2022fall/main_notes.pdf)

---

### Generalized Linear Models

**What:** A GLM models $\mathbb{E}[y\mid x]=g^{-1}(x^\top\beta)$ for a response from an exponential family (Gaussian, Bernoulli, Poisson, Gamma) through a link $g$. Fitting is IRLS: repeated weighted least squares on a working response. Logistic regression is the Bernoulli GLM with logit link.

**Why/When:** Count and rate data (Poisson), positive skewed amounts (Gamma, Tweedie for insurance and claims), and any target where a Gaussian assumption is wrong.

**Key eq:**

$$g(\mu_i)=x_i^\top\beta,\qquad X^\top(y-\mu)=0\ \ \text{(canonical link)},\qquad D=2\sum_i\Big[y_i\log\frac{y_i}{\mu_i}-(y_i-\mu_i)\Big]\ \ \text{(Poisson)}$$

**Example:**

```python
import numpy as np
x = np.array([0., 1, 2, 3, 4]); y = np.array([1., 2, 2, 5, 9]); X = np.c_[np.ones(5), x]
w = np.array([np.log(y.mean()), 0.])                     # start at the constant model
for _ in range(8):                                       # IRLS for Poisson, log link
    mu = np.exp(X @ w); z = X @ w + (y - mu) / mu        # working response; weights W = mu
    w = np.linalg.solve(X.T @ (X * mu[:, None]), X.T @ (mu * z))
mu = np.exp(X @ w)
dev = 2 * (y * np.log(y / mu) - (y - mu)).sum()          # all y > 0 here
print(w.round(4).tolist(), round(dev, 4), np.exp(w[1]).round(4))   # [-0.0979, 0.5661] 0.3738 1.7614  coef, deviance, rate ratio per unit x
print(mu.round(4).tolist(), (mu.sum() - y.sum()).round(6) + 0.0)   # [0.9068, 1.5972, 2.8132, 4.9551, 8.7278] 0.0  score eq: sum(mu) = sum(y)
```

**Gotchas & Edge Cases:**

- **Canonical links give a concave log-likelihood:** the intercept's score equation forces $\sum\mu_i=\sum y_i$ (printed 0.0). Non-canonical links (e.g., identity link for Poisson/Bernoulli) can lose global concavity and fail from poor starts; IRLS may need step-halving.
- **Log link means multiplicative effects:** $e^{\beta_1}=1.7614$ is a rate ratio per unit of $x$. Fitting OLS on $\log y$ instead models $\mathbb{E}[\log y]$, not $\log\mathbb{E}[y]$, and back-transforming is biased low (Jensen); it also fails at $y=0$.
- **Overdispersion:** Poisson forces variance $=\mu$. Real counts usually have variance $>\mu$, so standard errors are too small. Use quasi-Poisson (scale by Pearson ${\chi^2/(n-p)}$), negative binomial, or robust standard errors.
- **Exposure/offset:** rate models need $\log(\text{exposure})$ with coefficient fixed at 1. scikit-learn's `PoissonRegressor` has no `offset`; fit the rate $y/\text{exposure}$ with `sample_weight=exposure`.
- **Regularised by default:** `PoissonRegressor`, `GammaRegressor` and `TweedieRegressor` default to `alpha=1.0` (L2 penalty on the **mean** deviance), so set `alpha=0` for unpenalised estimates. Targets must satisfy $y\ge0$ (Poisson) or $y>0$ (Gamma); `TweedieRegressor(power=...)` interpolates: 0 normal, 1 Poisson, 2 Gamma, and $1<\text{power}<2$ is compound Poisson-Gamma with exact zeros.
- **Deviance, not RSS:** compare fits by deviance (`mean_poisson_deviance`); $y\log(y/\mu)$ at $y=0$ is $0$ by convention, so use `xlogy` rather than `np.log` directly.
- **Zero inflation is not modelled:** excess zeros need zero-inflated or hurdle models.
- **Numerical range:** $\exp(X\beta)$ overflows with unscaled features or large coefficients; standardise inputs and clip the linear predictor in custom code.

**See:** [MLE and MAP](../00_math/probability_stats.md#mle-and-map) · [Core ML Distributions](../00_math/probability_stats.md#core-ml-distributions) · [Fisher Information](../00_math/information_theory.md#fisher-information) · [Logistic Regression](#logistic-regression) · [Regression Metrics](metrics.md#regression-metrics) · **Learn more:** [scikit-learn linear models](https://scikit-learn.org/stable/modules/linear_model.html) · [Wikipedia: Generalized linear model](https://en.wikipedia.org/wiki/Generalized_linear_model)

---

### Robust Regression

**What:** Robust estimators bound the influence of outliers: L1 (median) regression, Huber loss (quadratic near zero, linear in the tails), RANSAC (fit on random inlier subsets) and Theil–Sen (median of pairwise slopes). Huber is solved by IRLS with weights $\min(1,\delta/\lvert r_i\rvert)$ that down-weight large residuals.

**Why/When:** Sensor and log data with gross errors, mislabelled regression targets, and any fit where squared error lets one bad point drag the line.

**Key eq:**

$$\rho_\delta(r)=\tfrac12r^2\ \ (\lvert r\rvert\le\delta),\qquad \rho_\delta(r)=\delta\big(\lvert r\rvert-\tfrac12\delta\big)\ \ (\lvert r\rvert>\delta),\qquad w_i=\min\Big(1,\frac{\delta}{\lvert r_i\rvert}\Big)$$

**Example:**

```python
import numpy as np
x = np.arange(8.); y = 2 * x + 1 + np.array([.2, -.1, .1, -.2, .1, -.1, .2, 0]); y[7] += 30   # one gross outlier
X = np.c_[np.ones(8), x]
w = ols = np.linalg.lstsq(X, y, rcond=None)[0]
for _ in range(50):                                           # Huber IRLS, delta = 1.345 * MAD scale
    r = y - X @ w; s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
    wt = np.minimum(1, 1.345 * s / np.maximum(np.abs(r), 1e-12))
    w = np.linalg.solve(X.T @ (X * wt[:, None]), X.T @ (wt * y))
print(ols.round(4).tolist(), w.round(4).tolist())             # [-3.9667, 4.4976] [0.9291, 2.0497]  true (1, 2)
print(wt.round(3).tolist())                                   # [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.012]
```

**Gotchas & Edge Cases:**

- **Leverage points defeat Huber:** Huber bounds influence in $y$ but not in $x$; a far-away predictor value with a bad response still pulls the fit. Use LTS/MM-estimators or RANSAC when leverage outliers are possible.
- **$\delta$ needs a scale:** the threshold must be in units of the residual scale, so IRLS estimates a robust scale ($\mathrm{MAD}\times1.4826$ above). `HuberRegressor(epsilon=1.35)` estimates the scale jointly and adds `alpha=1e-4` L2 by default; the constant 1.345 gives about 95% efficiency under Gaussian noise.
- **Degenerate scale:** on exactly-fit data the MAD is 0 and every residual looks like an outlier; the `1e-9` floor above is needed.
- **`QuantileRegressor` is penalised:** `QuantileRegressor(quantile=0.5)` defaults to `alpha=1.0` L1 regularisation and solver `'highs'`; set `alpha=0` for plain LAD. L1 loss has a non-unique minimiser when an even number of points straddle the median.
- **RANSAC is random:** `RANSACRegressor` picks `min_samples` points per trial (default $p+1$ for linear base), `max_trials=100`, and `residual_threshold` defaults to the MAD of $y$. Without `random_state` results differ per run, and a weak threshold either keeps outliers or discards signal.
- **Theil–Sen scaling:** `TheilSenRegressor` enumerates subsets (capped by `max_subpopulation=10000`); breakdown is about 29% for a straight line and degrades as $p$ grows.
- **Redescending losses are non-convex:** Tukey's bisquare has multiple optima; initialise from a robust fit such as LAD, not OLS.
- **Do not trim before splitting:** removing outliers using the full dataset leaks test information; fit robustly on the training fold and report MAE or median error alongside RMSE.

**See:** [Regression Metrics](metrics.md#regression-metrics) · [Data Leakage](ml_fundamentals.md#data-leakage) · [Convexity and Global Optima](../00_math/calculus_autodiff.md#convexity-and-global-optima) · [Ordinary Least Squares](#ordinary-least-squares) · [Expectation, Variance, and Covariance](../00_math/probability_stats.md#expectation-variance-and-covariance) · **Learn more:** [scikit-learn linear models](https://scikit-learn.org/stable/modules/linear_model.html) · [Wikipedia: Huber loss](https://en.wikipedia.org/wiki/Huber_loss) · [Wikipedia: RANSAC](https://en.wikipedia.org/wiki/Random_sample_consensus)

---

### Polynomial and Basis Expansions

**What:** Map each input through fixed nonlinear functions $\phi_j(x)$ (powers, splines, Fourier, RBF bumps) and fit a linear model in the new features. The model stays linear in the parameters, so every closed form and convex guarantee carries over, while the fitted function in $x$ is nonlinear.

**Why/When:** Cheap nonlinearity for tabular regression and classification, interaction terms, and the conceptual bridge from linear models to kernels and learned hidden features.

**Key eq:**

$$f(x)=\sum_{j=0}^{d}\beta_j \phi_j(x),\qquad V_{ij}=x_i^{ j}\ \ \text{(Vandermonde)},\qquad \text{number of terms}=\binom{p+d}{d}$$

**Example:**

```python
import numpy as np
x = np.linspace(100, 101, 20)                                  # raw feature far from 0
for name, t in [("raw", x), ("centred", x - x.mean()), ("scaled", 2 * (x - x.min()) / np.ptp(x) - 1)]:
    V = np.vander(t, 6, increasing=True)
    print(name, f"{np.linalg.cond(V):.3g}")                    # raw 7.32e+22 | centred 728 | scaled 38.8
V = np.polynomial.legendre.legvander(2 * (x - x.min()) / np.ptp(x) - 1, 5)
print(f"legendre {np.linalg.cond(V):.3g}")                     # legendre 3.07
```

**Gotchas & Edge Cases:**

- **Vandermonde ill-conditioning:** raw powers of a feature near 100 give $\kappa\approx7\times10^{22}$, far above the $10^{16}$ float64 limit, so the least-squares solve is meaningless. Centre and scale to $[-1,1]$ (38.8) and prefer orthogonal bases such as Legendre or Chebyshev (3.07).
- **Runge phenomenon and extrapolation:** high-degree polynomials on equispaced points oscillate near the edges, and outside the training range they grow like $x^d$. Use splines, Chebyshev nodes or a low degree, and do not extrapolate.
- **Feature explosion:** `PolynomialFeatures(degree=3)` on $p=100$ inputs yields $\binom{103}{3}=176{,}851$ columns including the bias; `interaction_only=True` drops pure powers.
- **Duplicate intercept:** `PolynomialFeatures(include_bias=True)` (the default) adds a constant column, which clashes with `fit_intercept=True` and makes the design rank-deficient for OLS; set `include_bias=False`.
- **Scale after expanding:** $x$ and $x^6$ have wildly different magnitudes, so standardise **after** the expansion (and pair with ridge); fit the scaler on the training fold only.
- **Splines are local:** `SplineTransformer(degree=3, n_knots=5)` places B-spline knots (`knots='uniform'` by default, `'quantile'` available) and by default extrapolates as constants (`extrapolation='constant'`); knot positions are learned from training data, so fit them inside the pipeline.
- **Capacity is chosen by CV:** degree, knot count and penalty trade bias against variance; degree selected on the test set overstates performance.
- **Collinearity and interpretability:** neighbouring powers are highly correlated, so individual coefficients are unstable and meaningless; interpret the fitted curve or partial dependence instead.
- **Link to kernels:** RBF and random Fourier features approximate kernel methods without forming the $n\times n$ Gram matrix.

**See:** [Bias-Variance and Model Complexity](ml_fundamentals.md#bias-variance-and-model-complexity) · [Overfitting, Underfitting, and Capacity](ml_fundamentals.md#overfitting-underfitting-and-capacity) · [Cross-Validation Strategies](ml_fundamentals.md#cross-validation-strategies) · [Trace, Determinant, and Invertibility](../00_math/linear_algebra.md#trace-determinant-and-invertibility) · [The Kernel Trick and Mercer Condition](svm_kernels.md#the-kernel-trick-and-mercer-condition) · [Ridge Regression](#ridge-regression) · **Learn more:** [scikit-learn linear models](https://scikit-learn.org/stable/modules/linear_model.html) · [CS229 notes](https://cs229.stanford.edu/notes2022fall/main_notes.pdf)
