# ML Fundamentals
> Scope: Generalization, bias-variance in CV, capacity, splits, cross-validation, regularization, data leakage, preprocessing, and class imbalance · **Related:** [README.md](README.md) · [metrics.md](metrics.md) · [linear_models.md](linear_models.md) · [trees_ensembles.md](trees_ensembles.md) · [../00_math/probability_stats.md](../00_math/probability_stats.md) · **Source:** Classic ML foundations

---

### Bias-Variance and Model Complexity

**What:** Classical ML tunes effective model complexity to balance underfitting (high bias) against overfitting (high variance) across resampling regimes. Beyond the interpolation threshold where parameters match sample count, double descent can lower test error again as implicit norm minimization selects smoother interpolators.

**Why/When:** Guides regularization sweeps, cross-validation model selection, and ensemble design. Bagging and Random Forests reduce variance while leaving bias near a single deep tree's level; boosting reduces bias first and risks variance growth if run too long.

**Key eq:** See [Bias-Variance Tradeoff](../00_math/probability_stats.md#bias-variance-tradeoff) for the MSE decomposition. For an ensemble of $B$ estimators with pairwise correlation $\rho$ and variance $\sigma^2$, variance follows:

$$\mathrm{Var}\left(\frac{1}{B}\sum_{b=1}^{B}\hat f_b(x)\right) = \rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(0)
xg = np.linspace(-1, 1, 200)
f_true, preds = xg ** 2, {d: [] for d in (1, 2, 7)}
for _ in range(200):
    x = rng.uniform(-1, 1, 18)
    y = x ** 2 + rng.normal(0, 0.2, 18)
    for d in preds:
        preds[d].append(np.polyval(np.polyfit(x, y, d), xg))
for d, P in preds.items():
    P = np.array(P)
    print(d, round(float(((P.mean(0)-f_true)**2).mean()), 4), round(float(P.var(0).mean()), 4))  # 1: 0.091 0.0184; 2: 0.0 0.0084; 7: 0.0145 68.5104
```

**Gotchas & Edge Cases:**

- **CV curve conflates bias and variance:** A single validation score estimates total expected error plus irreducible noise, not the bias/variance split. Diagnose the split with learning curves (train vs validation error as $N$ grows): a persistent high plateau indicates bias, while a wide train–val gap indicates variance.
- **Double descent peak at $p \approx N$:** Unregularized least squares (`LinearRegression`, unpenalized polynomials) spikes violently in test error when effective degrees of freedom match training size because the smallest singular value collapses. Adding even small Ridge penalty $\lambda_{\mathrm{ridge}}$ eliminates the interpolation cusp.
- **Effective complexity $\neq$ parameter count:** A heavily regularized Ridge model with 1,000 features can have lower effective degrees of freedom $\mathrm{df}(\lambda_{\mathrm{ridge}}) = \mathrm{tr}(X(X^\top X + \lambda_{\mathrm{ridge}} I)^{-1}X^\top)$ than an unregularized degree-7 polynomial with 8 coefficients. Compare effective capacity, not raw parameter counts.
- **Classification bias-variance differs from MSE:** Under 0-1 loss, high variance can *help* a slightly biased classifier cross back to the right side of the decision boundary, and there is no clean additive decomposition matching squared error. Use Brier score or log loss when analyzing probability error decomposition.
- **Irreducible noise shifts with feature set:** Dropping an informative feature moves variance into irreducible error $\sigma^2$. Two models evaluated on different feature sets cannot have their bias–variance numbers compared as if $\sigma^2$ were fixed.
- **Ensembling correlated models plateaus:** Increasing `n_estimators` from 100 to 10,000 in bagging cannot push variance below $\rho\sigma^2$. Decorrelating trees via feature subsampling (`max_features`) lowers $\rho$, which is why Random Forest beats plain bagging.
- **Distribution shift breaks classical U-curve:** A low-bias, low-variance model fit on stationary CV folds still suffers systematic bias under covariate or concept shift. Monitor slice-level residuals over time rather than relying solely on pooled CV error.

**See:** [Bias-Variance Tradeoff](../00_math/probability_stats.md#bias-variance-tradeoff) · [Double Descent and Interpolation](../02_deep_learning/training_dynamics.md#double-descent-and-interpolation) · [Overfitting, Underfitting, and Capacity](#overfitting-underfitting-and-capacity) · [Bagging and Out-of-Bag Error](trees_ensembles.md#bagging-and-out-of-bag-error) · [Random Forest and Extra-Trees](trees_ensembles.md#random-forest-and-extra-trees) · **Learn more:** [Bias-variance tradeoff](https://en.wikipedia.org/wiki/Bias%E2%80%93variance_tradeoff) · [scikit-learn Cross-Validation](https://scikit-learn.org/stable/modules/cross_validation.html)

---

### Overfitting, Underfitting, and Capacity

**What:** Underfitting occurs when a model's hypothesis class is too constrained to capture the true signal, leaving both training and validation errors high. Overfitting occurs when excess capacity memorizes training noise, driving training error near zero while validation error degrades.

**Why/When:** Diagnoses whether to add features/capacity (fix underfitting) or add data, regularization, pruning, or early stopping (fix overfitting) before investing in expensive hyperparameter sweeps or model-family switches.

**Key eq:** Generalization gap $G = \mathcal{R}_ {\mathrm{test}}(\hat f) - \hat{\mathcal{R}}_ {\mathrm{train}}(\hat f)$, with classic Rademacher/VC bound (probability $\ge 1-\delta$):

$$\mathcal{R}(\hat f) \le \hat{\mathcal{R}}(\hat f) + \mathcal{O}\left(\sqrt{\frac{d_{\mathrm{VC}}\log(N/d_{\mathrm{VC}}) + \log(1/\delta)}{N}}\right)$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(1)
x = np.linspace(-1, 1, 12)
y = np.sin(np.pi * x) + rng.normal(0, 0.25, 12)
xt = np.linspace(-1, 1, 200)
yt = np.sin(np.pi * xt)
for d in (1, 3, 10):
    w = np.polyfit(x, y, d)
    tr = float(np.mean((np.polyval(w, x) - y) ** 2))
    te = float(np.mean((np.polyval(w, xt) - yt) ** 2))
    print(d, round(tr, 4), round(te, 4))  # 1: 0.2997 0.2186; 3: 0.0322 0.0094; 10: 0.0 0.2033
```

**Gotchas & Edge Cases:**

- **Training error below noise floor means overfitting:** If irreducible noise variance is `0.0625` ($\sigma=0.25$) and training MSE is `0.0000`, the model is guaranteed to have memorized noise. Compare training loss against a human/Bayes-error estimate when available.
- **High train error does not always mean underfitting:** Strong regularization (`C=1e-4`), heavy dropout, aggressive data augmentation, or mislabeled training rows inflate training loss even when capacity is ample. Temporarily disable regularization on a tiny slice to verify the model *can* overfit it.
- **Validation error lower than train error:** Small samples or heavy regularization/augmentation applied only at train time frequently invert the gap (and at degree 1 above, `0.2997` train vs `0.2186` test also reflects evaluating test MSE against the noiseless `sin` target, dropping the `0.0625` noise floor). Check target noise, augmentation symmetry, and split variance before assuming a bug.
- **Hyperparameter overfitting to validation:** Evaluating 200 configs on a single 20% validation set selects whichever config got lucky on that fold; the reported val score is optimistically biased. Hold out a final untouched test set or use nested CV.
- **Capacity grows silently with feature engineering:** Adding high-cardinality interaction features, unregularized target encodings, or polynomial terms (`PolynomialFeatures(degree=3)`) explodes effective capacity inside even a "simple" linear model.
- **Early stopping as implicit capacity control:** Stopping GBDTs (`early_stopping_rounds`) or iterative solvers early caps effective capacity, but tuning the stopping round on the test set leaks test information and masks overfitting.
- **Worst-case VC bounds are vacuous for deep nets:** Bounds based on raw parameter count fail to explain why smooth, norm-controlled interpolators generalize. In classical ML, prefer empirical learning curves and nested CV over theoretical bounds for capacity decisions.

**See:** [Bias-Variance and Model Complexity](#bias-variance-and-model-complexity) · [Regularization and L1 vs L2](#regularization-and-l1-vs-l2) · [Polynomial and Basis Expansions](linear_models.md#polynomial-and-basis-expansions) · **Learn more:** [scikit-learn Common Pitfalls](https://scikit-learn.org/stable/common_pitfalls.html) · [Bias-variance tradeoff](https://en.wikipedia.org/wiki/Bias%E2%80%93variance_tradeoff)

---

### Train, Validation, and Test Splits

**What:** Partitioning data into train (parameter fitting), validation (model, feature, and threshold selection), and test (one-shot unbiased generalization estimate) prevents optimism bias. Without a separate validation set, repeated tuning against the test set turns the test set into a second training set.

**Why/When:** Mandatory for every supervised ML workflow — from quick baselines to production gating. Typical splits (e.g., 60/20/20 or 80/10/10, or CV + locked test) depend on sample size, class rarity, entity grouping, and time ordering.

**Key eq:** Disjoint partition $\mathcal{D} = \mathcal{D}_ {\mathrm{train}} \sqcup \mathcal{D}_ {\mathrm{val}} \sqcup \mathcal{D}_ {\mathrm{test}}$ with $\mathcal{D}_ i \cap \mathcal{D}_ j = \emptyset$ and matching deployment distribution $P_{\mathrm{test}}(x, y) \approx P_{\mathrm{deploy}}(x, y)$.

**Example:**

```python
import numpy as np
rng = np.random.default_rng(42)
y = np.array([0] * 90 + [1] * 10)
idx = rng.permutation(len(y))
print([round(float(y[s].mean()), 3) for s in (idx[:60], idx[60:80], idx[80:])])  # [0.133, 0.05, 0.05]
pos, neg = rng.permutation(np.where(y == 1)[0]), rng.permutation(np.where(y == 0)[0])
tr_s = np.r_[pos[:6], neg[:54]]
va_s = np.r_[pos[6:8], neg[54:72]]
te_s = np.r_[pos[8:], neg[72:]]
print([round(float(y[s].mean()), 3) for s in (tr_s, va_s, te_s)])  # [0.1, 0.1, 0.1]
```

**Gotchas & Edge Cases:**

- **Random splits violate time order:** On temporal data (churn, fraud, forecasting), randomly splitting rows puts future transactions into train to predict past rows. Always split chronologically (`t < t_val < t_test`), optionally with an embargo/purge gap equal to the label horizon so overlapping outcome windows never bleed across the boundary.
- **Unstratified splits skew rare classes:** With 10% positives and $N=100$, a plain random split yields `[0.133, 0.05, 0.05]` across train/val/test, distorting PR-AUC, log loss, and threshold calibration. Always use `stratify=y` in `train_test_split` for classification.
- **Entity/group overlap inflates test scores:** Multiple rows per user, patient, device, or document let models memorize entity IDs if split at row level. Split at the entity/group level (`GroupShuffleSplit`) and deduplicate exact/near-duplicate rows *before* splitting.
- **Test-set peeking destroys unbiasedness:** Selecting the best model or decision threshold after checking the test set introduces selection bias ($\approx \sigma\sqrt{2\log M}$ optimism for $M$ trials). Log test evaluations and lock the test set behind a single final run.
- **Stratifying regression targets:** `train_test_split(..., stratify=y)` raises on continuous targets. Bin `y` into quantiles (`pd.qcut`) when you need balanced tail representation in small regression splits.
- **Reproducibility trap with `train_test_split`:** Leaving `random_state=None` shuffles differently on every run, letting downstream pipelines accidentally train on earlier test rows during re-runs. Hard-code integer seeds or persist split IDs to disk.
- **Final refit after selection:** After locking hyperparameters on train+val, refitting on train+val boosts sample efficiency — but re-check whether early-stopping iteration counts and probability calibrators need scaling/refitting (a calibrator must never be fit on its own training residuals).
- **Small-N variance of a single split:** With only 200 validation rows, a 1% accuracy difference is 2 examples (standard error $\approx \sqrt{0.8 \cdot 0.2 / 200} \approx 2.8$%). Prefer repeated/nested CV over a single holdout when $N$ is small.

**See:** [Cross-Validation Strategies](#cross-validation-strategies) · [Data Leakage](#data-leakage) · [LLN, CLT, and Confidence Intervals](../00_math/probability_stats.md#lln-clt-and-confidence-intervals) · **Learn more:** [scikit-learn Cross-Validation](https://scikit-learn.org/stable/modules/cross_validation.html) · [scikit-learn Common Pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)

---

### Cross-Validation Strategies

**What:** $K$-fold cross-validation rotates through $K$ disjoint validation folds so every observation is evaluated out-of-fold once, reducing split variance compared to a single holdout. Specialized variants preserve class ratios (stratified), entity boundaries (grouped), or chronological order (time-series/purged).

**Why/When:** Standard for model comparison and hyperparameter tuning on small-to-medium tabular datasets ($N \lesssim 10^5$), and essential for generating leak-free out-of-fold (OOF) predictions for stacking, target encoding, and threshold calibration.

**Key eq:** $\widehat{\mathcal{R}}_ {\mathrm{CV}} = \frac{1}{K}\sum_{k=1}^{K}\frac{1}{\lvert \mathcal{V}_ k \rvert}\sum_{i \in \mathcal{V}_ k} L(y_i, \hat f^{(-k)}(x_i))$, with training fraction $\frac{K-1}{K}$ per fold.

**Example:**

```python
import numpy as np
y_sorted = np.array([0]*5 + [1]*5 + [2]*5)
k = 3
unshuf = [np.unique(y_sorted[f]).tolist() for f in np.array_split(np.arange(15), k)]
perm = np.random.default_rng(0).permutation(15)
shuf = [np.unique(y_sorted[perm[f]]).tolist() for f in np.array_split(np.arange(15), k)]
folds = [np.concatenate([np.where(y_sorted == c)[0][i::k] for c in range(3)]) for i in range(k)]
print("unshuf:", unshuf)  # [[0], [1], [2]]
print("shuf:  ", shuf)    # [[0, 2], [0, 1, 2], [0, 1, 2]]
print("strat: ", [np.bincount(y_sorted[f], minlength=3).tolist() for f in folds])  # [[2, 2, 2], [2, 2, 2], [1, 1, 1]]
```

**Gotchas & Edge Cases:**

- **`KFold(shuffle=False)` default trap:** Scikit-learn's `KFold` does **not** shuffle by default; sorted targets produce single-class folds (`[[0], [1], [2]]`) and catastrophic scores. `StratifiedKFold` also defaults to `shuffle=False` (it stratifies by class order, ignoring feature sorting unless `shuffle=True`).
- **`cross_val_score` ignores `groups` unless a group splitter is passed:** Passing `groups=` to `cross_val_score` with default `cv=5` (`StratifiedKFold`) silently ignores groups in many workflows or warns without preventing group leakage. Explicitly pass `GroupKFold` or `StratifiedGroupKFold`.
- **`StratifiedGroupKFold` class-size imbalance:** Hard group constraints make exact stratification impossible when a few large groups dominate one class. Inspect fold sizes and class counts manually; degenerate folds can drop a minority class entirely, crashing `roc_auc_score`.
- **Nested CV for unbiased tuning estimates:** Choosing the best hyperparameter across $K$ folds and reporting that *same* winning CV score overestimates test performance (winner's curse). Use outer CV for evaluation and inner CV for tuning, or hold out a locked test set.
- **LOOCV variance and computational cost:** Leave-one-out CV ($K=N$) is nearly unbiased for true risk on size $N-1$, yet has high variance because all $N$ training sets overlap by $N-2$ rows. It also fails on exact-median/ROC-AUC metrics (each fold has 1 sample!). Prefer 5- or 10-fold CV (repeated for stability).
- **CV variance underestimation:** Treating $K$ fold scores as i.i.d. when computing `std / sqrt(K)` underestimates true uncertainty because training folds share $(K-2)/(K-1)$ of their data. Use repeated CV with corrected resampled $t$-tests or paired fold-level comparisons.
- **Time-series leakage with `KFold(shuffle=True)`:** Always use `TimeSeriesSplit` (expanding or rolling window via `max_train_size`) and set `gap=` when label horizons span multiple rows so target information cannot leak across the split boundary.
- **Averaging fold metrics vs pooling OOF predictions:** For nonlinear metrics like ROC-AUC, PR-AUC, F1, and log loss, fold-wise mean AUC can differ materially from AUC over concatenated OOF predictions (and fold-wise AUC fails if a fold lacks a class). Report **both** when classes are rare.

**See:** [Train, Validation, and Test Splits](#train-validation-and-test-splits) · [Data Leakage](#data-leakage) · [ROC-AUC](metrics.md#roc-auc) · **Learn more:** [scikit-learn Cross-Validation](https://scikit-learn.org/stable/modules/cross_validation.html) · [Cross-validation (statistics)](https://en.wikipedia.org/wiki/Cross-validation_(statistics))

---

### Regularization and L1 vs L2

**What:** Regularization adds a complexity penalty $\Omega(w)$ to empirical loss to shrink weights, reduce variance, and improve conditioning. L2 (Ridge) shrinks all weights smoothly toward zero with closed-form solutions; L1 (Lasso) induces exact sparsity via soft-thresholding, performing embedded feature selection.

**Why/When:** Controls overfitting in linear models (`Ridge`, `Lasso`, `ElasticNet`, `LogisticRegression`), SVMs, and GBDTs (`reg_lambda`, `reg_alpha`). Choose L2 for collinear dense signal, L1 when true support is sparse, and Elastic Net to group correlated predictors while staying sparse.

**Key eq:** Regularized objective $J(w) = \tfrac{1}{2}\Vert y - Xw \Vert_2^2 + \Omega(w)$, with $\Omega_{\mathrm{L2}}(w) = \tfrac{\lambda_{\mathrm{ridge}}}{2}\Vert w \Vert_2^2$ and $\Omega_{\mathrm{L1}}(w) = \lambda_{\mathrm{lasso}}\Vert w \Vert_1$. For orthonormal design ($X^\top X = I$):

$$\hat w_j^{\mathrm{L2}} = \frac{\hat w_j^{\mathrm{OLS}}}{1 + \lambda_{\mathrm{ridge}}}, \qquad \hat w_j^{\mathrm{L1}} = \mathrm{sign}(\hat w_j^{\mathrm{OLS}}) \max\left(\lvert \hat w_j^{\mathrm{OLS}} \rvert - \lambda_{\mathrm{lasso}}, 0\right)$$

**Example:**

```python
import numpy as np
def soft(z, t): return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)
w_ols = np.array([2.0, 0.4, -0.15])
lam = 0.5
w_l2 = w_ols / (1.0 + lam)
w_l1 = soft(w_ols, lam)
print("ols:", w_ols.tolist())  # [2.0, 0.4, -0.15]
print("l2: ", [round(float(v), 4) for v in w_l2])  # [1.3333, 0.2667, -0.1]
print("l1: ", [round(float(v + 0.0), 4) for v in w_l1])  # [1.5, 0.0, 0.0]
```

**Gotchas & Edge Cases:**

- **`C` vs `alpha` inversion in scikit-learn:** `Ridge(alpha=...)` and `Lasso(alpha=...)` increase regularization as `alpha` **grows**, whereas `LogisticRegression(C=...)` and `SVC(C=...)` use **inverse** strength ($\lambda_{\mathrm{wd}} = 1/C$): smaller `C` means stronger penalty. Moreover, `LogisticRegression` defaults to `penalty="l2", C=1.0`, **not** unregularized MLE.
- **Scale dependence of penalties:** Without standardizing features first, a column measured in millimeters gets a tiny weight penalized lightly while the same feature in kilometers gets a huge weight penalized heavily. Always scale before L1/L2 (and never penalize unscaled dummy encodings unevenly).
- **Penalizing the intercept:** Regularizing $b$ shrinks predictions toward 0 instead of the target mean/base rate. Scikit-learn excludes the intercept from penalties in `Ridge`/`Lasso`/`LogisticRegression` (except `LogisticRegression(solver='liblinear')`, which penalizes it via `intercept_scaling`), whereas naive PyTorch `weight_decay` penalizes biases (and LayerNorm scales) unless filtered into separate parameter groups.
- **L1 instability under collinearity:** When two features are nearly identical, Lasso picks one arbitrarily (or flips between them across CV folds), making selected-feature sets unstable. Use Elastic Net (`l1_ratio` in `(0, 1)`) so correlated features are shrunk and kept together.
- **Factor-of-N convention mismatch:** `Ridge` minimizes $\Vert y - Xw \Vert_2^2 + \alpha\Vert w \Vert_2^2$ (sum loss), while `Lasso` minimizes $\frac{1}{2N}\Vert y - Xw \Vert_2^2 + \alpha\Vert w \Vert_1$ (mean loss). Moving a tuned `alpha` across estimators or sample sizes changes effective regularization by $2N$.
- **L1 non-differentiability at zero:** Standard gradient descent zigzags around $w_j = 0$ without hitting exact zeros. Lasso solvers use coordinate descent or proximal soft-thresholding; subgradient descent produces dense near-zero weights instead of true sparsity.
- **L1 shrinks large weights (bias):** Unlike `L0` subset selection, soft-thresholding subtracts $\lambda_{\mathrm{lasso}}$ from *every* surviving coefficient (notice `2.0 -> 1.5` above). Relaxed Lasso / refitting an unregularized or lightly Ridge-penalized model on the selected support reduces estimation bias (fit carefully inside CV to avoid leakage).
- **One-hot drop-first trap with regularization:** Dropping one dummy level (`drop="first"`) avoids rank deficiency in unregularized OLS, **not** in Ridge/Lasso/L2-logistic regression. Dropping a category forces the reference level to have zero penalty/coefficient while all other categories are shrunk asymmetrically toward it.

**See:** [Ridge Regression](linear_models.md#ridge-regression) · [Lasso and Elastic Net](linear_models.md#lasso-and-elastic-net) · [AdamW and Decoupled Weight Decay](../02_deep_learning/optimizers.md#adamw-and-decoupled-weight-decay) · [Convexity and Global Optima](../00_math/calculus_autodiff.md#convexity-and-global-optima) · [MLE and MAP](../00_math/probability_stats.md#mle-and-map) · **Learn more:** [Regularization (mathematics)](https://en.wikipedia.org/wiki/Regularization_(mathematics)) · [scikit-learn Common Pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)

---

### Data Leakage

**What:** Data leakage occurs when information from outside the training fold — future timestamps, test-set statistics, target proxies, or duplicate entities — enters model fitting or feature engineering. It produces inflated validation metrics that collapse immediately once deployed on unseen production data.

**Why/When:** The single most destructive failure mode in applied ML. Audit every pipeline before trusting any surprising metric jump (especially suspiciously high AUC/R² or top features that feel "too good to be true").

**Key eq:** Leak-free fold pipeline applies fit-transform strictly on training indices $\mathcal{T}_ k$: $\tilde X_{\mathcal{T}_ k} = T_{\mathcal{T}_ k}(X_{\mathcal{T}_ k})$, $\tilde X_{\mathcal{V}_ k} = T_{\mathcal{T}_ k}(X_{\mathcal{V}_ k})$, and never $T_{\mathcal{D}}(X)$.

**Example:**

```python
import numpy as np
rng = np.random.default_rng(7)
X, y = rng.normal(size=(40, 500)), rng.integers(0, 2, 40)
# Leaky: feature selection uses ALL rows (pure noise still looks predictive!)
top_l = np.argsort(np.abs(X.T @ (y - y.mean())))[-5:]
w_l = np.linalg.lstsq(X[:20, top_l], y[:20] - 0.5, rcond=None)[0]
print("leaky acc:", round(float(((X[20:, top_l] @ w_l > 0) == y[20:]).mean()), 3))  # 0.75
# Clean: feature selection uses ONLY training rows
top_c = np.argsort(np.abs(X[:20].T @ (y[:20] - y[:20].mean())))[-5:]
w_c = np.linalg.lstsq(X[:20, top_c], y[:20] - 0.5, rcond=None)[0]
print("clean acc:", round(float(((X[20:, top_c] @ w_c > 0) == y[20:]).mean()), 3))  # 0.35
```

**Gotchas & Edge Cases:**

- **Supervised preprocessing leakage is catastrophic:** Fitting `StandardScaler` on the full dataset leaks minor distribution stats, whereas fitting supervised feature selection, target encoding, or `TF-IDF` + SVD on the full dataset can turn pure random noise into `0.75` test accuracy (as above!). Wrap **every** transform inside a scikit-learn `Pipeline`.
- **Target encoding memorization:** Computing category mean targets using all of $\mathcal{T}_ k$ lets rare/unique IDs encode their exact label inside the feature (`mean == y_i`). Always compute target encodings out-of-fold with additive Bayesian smoothing toward the global training prior (or `TargetEncoder(cv=5)`).
- **Resampling (SMOTE) before CV:** Oversampling or running SMOTE on the full dataset places synthetic interpolations of validation points inside the training fold, inflating CV F1/ROC-AUC wildly. Perform resampling strictly inside each training fold (and never resample validation/test folds!).
- **Post-outcome ("future") features:** Columns populated *after* the prediction timestamp (`refund_amount`, `days_to_resolution`, `account_closed_flag`, mutable `updated_at` aggregates) give near-perfect offline AUC and fail silently at serving time. Audit point-in-time availability for every column using an "as-of" feature join.
- **Train-test duplicate & near-duplicate contamination:** ETL retries, syndicated text, or overlapping sliding windows put copies of the same event into both splits. Deduplicate by canonical ID, content hash, or MinHash/timestamp window before splitting.
- **Group / entity leakage:** Predicting hospital readmission or click fraud with row-level random splits leaks patient/user baselines across train and test. Always ask "what is the unit of generalization at inference?" (new user vs existing user) and split accordingly.
- **Missingness & ID proxies:** Arbitrary auto-increment IDs (`user_id`, `row_num`) or batch-ingestion timestamps encode collection order, label batching, or survival time. Test dropping IDs and check if a "dummy" classifier trained on metadata alone beats chance (adversarial validation).
- **Adversarial validation detects leakage/shift:** Train a classifier to distinguish train rows (`y=0`) from test rows (`y=1`); AUC $\gg 0.5$ reveals distribution shift or leaky timestamp/batch columns via top feature importances.

**See:** [Train, Validation, and Test Splits](#train-validation-and-test-splits) · [Cross-Validation Strategies](#cross-validation-strategies) · [Feature Scaling and Encoding](#feature-scaling-and-encoding) · **Learn more:** [Leakage (machine learning)](https://en.wikipedia.org/wiki/Leakage_(machine_learning)) · [scikit-learn Common Pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)

---

### Feature Scaling and Encoding

**What:** Scaling transforms numeric features to comparable ranges so distance-based and regularized models weight features equitably; encoding converts categorical variables into numeric representations suitable for linear, distance, or tree learners. Stateful scalers and encoders must be fit on training folds only.

**Why/When:** Essential for kNN, SVMs, K-means, PCA, linear/logistic/Ridge/Lasso models, and neural networks. Trees are monotone-transform invariant (no scaling needed), though categorical encoding strategy still heavily impacts tree split efficiency and overfitting.

**Key eq:** Standard $z = (x - \mu)/\sigma$, min-max $x' = (x - x_{\min})/(x_{\max} - x_{\min})$, robust $x' = (x - \mathrm{median}(x))/\mathrm{IQR}(x)$, smoothed target encoding $\hat\mu_c = \frac{n_c \bar y_c + m \bar y}{n_c + m}$.

**Example:**

```python
import numpy as np
X = np.array([[100.0, 0.1], [200.0, 0.2], [300.0, 0.9], [1000.0, 0.3]])
z = (X - X.mean(0)) / X.std(0)
mm = (X - X.min(0)) / (X.max(0) - X.min(0))
med = np.median(X, axis=0)
iqr = np.percentile(X, 75, axis=0) - np.percentile(X, 25, axis=0)
rob = (X - med) / iqr
print("z col0:  ", [round(float(v), 3) for v in z[:, 0]])    # [-0.849, -0.566, -0.283, 1.697]
print("mm col0: ", [round(float(v), 3) for v in mm[:, 0]])   # [0.0, 0.111, 0.222, 1.0]
print("rob col0:", [round(float(v), 3) for v in rob[:, 0]])  # [-0.5, -0.167, 0.167, 2.5]
```

**Gotchas & Edge Cases:**

- **`MinMaxScaler` crushes inliers under one outlier:** Notice how `1000.0` squeezes `[100, 200, 300]` into `[0.0, 0.111, 0.222]` above. Furthermore, test values outside `[x_min, x_max]` silently produce values `< 0` or `> 1` unless `clip=True`. Use `RobustScaler` or log-transform heavy tails first.
- **Zero-variance or zero-IQR columns:** Constant features give `0/0` (scikit-learn replaces `scale=0` with `1.0` silently, leaving zeros/shifts unchanged). Binary sparse columns have `IQR = 0`, so `RobustScaler` leaves them unscaled and vulnerable to huge outlier steps.
- **Variance divisor mismatch (`ddof=0` vs `1`):** `StandardScaler` and `np.std` divide by $N$ (`ddof=0`), while `pandas` `.std()` and `torch.std` default to $N-1$ (`ddof=1`). Minor at large $N$, noticeable in small-fold unit tests.
- **Calling `fit_transform` on validation/test:** Re-fitting `StandardScaler` on test shifts coordinates relative to trained weights (`x=200` maps to different `z` values). Always call `fit_transform` on train and `transform` only on val/test via a `Pipeline`.
- **Scaling sparse matrices destroys sparsity:** Subtracting a dense mean (`StandardScaler(with_mean=True)`) raises on CSR sparse matrices because it densifies them into gigabytes of RAM. Use `with_mean=False` or `MaxAbsScaler`.
- **Ordinal-encoding unordered categories:** Assigning `city = 0, 1, 2` imposes artificial order and equal spacing (`Paris - London == Tokyo - Paris`). Use `OneHotEncoder(handle_unknown="ignore")` for linear/distance models (note: `drop="first"` breaks symmetry under L1/L2 penalties!).
- **Unseen categories at inference:** Default `OneHotEncoder()` throws `ValueError` on new categories in production, and `TargetEncoder` must fall back to the global prior $\bar y$. Use `handle_unknown="ignore"` or `"infrequent_if_exist"` (`min_frequency=`).
- **One-hot bloat in trees:** One-hot encoding a 500-level category creates sparse binary columns that starve feature subsampling (`max_features="sqrt"`). Use CatBoost ordered target stats, LightGBM Fisher-optimal categorical splits, or regularized out-of-fold target encoding.

**See:** [Data Leakage](#data-leakage) · [k-Nearest Neighbors](instance_bayes.md#k-nearest-neighbors) · [Regularization and L1 vs L2](#regularization-and-l1-vs-l2) · [PCA](dim_reduction.md#pca) · **Learn more:** [scikit-learn Preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html) · [scikit-learn Common Pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)

---

### Class Imbalance

**What:** Class imbalance occurs when target classes have heavily skewed priors (e.g., 0.1%–5% positives in fraud, click prediction, or rare disease detection). Standard accuracy and default `0.5` probability thresholds fail because predicting the majority class dominates overall error counts while missing every minority case.

**Why/When:** Determines metric selection (PR-AUC, log loss, Brier, cost matrix over accuracy), sampling/weighting strategy, and post-hoc probability recalibration whenever priors are altered during training.

**Key eq:** Training under a balanced/altered prior $p_{\mathrm{bal}}$ shifts true calibrated log-odds $\mathrm{logit}(q_{\mathrm{true}})$ from model output $\mathrm{logit}(q_{\mathrm{bal}})$ by Bayes' rule:

$$\mathrm{logit}(q_{\mathrm{true}}) = \mathrm{logit}(q_{\mathrm{bal}}) + \log\left(\frac{p_{\mathrm{true}}(1 - p_{\mathrm{bal}})}{(1 - p_{\mathrm{true}}) p_{\mathrm{bal}}}\right)$$

**Example:**

```python
import numpy as np
p_true, p_bal, q_bal = 0.01, 0.50, 0.80
shift = float(np.log((p_true * (1 - p_bal)) / ((1 - p_true) * p_bal)))
q_cal = float(1.0 / (1.0 + np.exp(-(np.log(q_bal / (1 - q_bal)) + shift))))
print("shift:", round(shift, 4), "q_cal:", round(q_cal, 4))  # -4.5951 0.0388
y = np.array([0] * 99 + [1])
yhat = np.zeros_like(y)
print("dummy acc:", float((y == yhat).mean()), "dummy f1:", 0.0)  # 0.99 0.0
```

**Gotchas & Edge Cases:**

- **Prior shift ruins probability calibration:** Training with `class_weight="balanced"`, `scale_pos_weight`, or random undersampling changes the learned base rate; a predicted `0.80` actually means `0.0388` true probability at 1% prevalence (`shift = -4.5951` above). Apply the exact Bayes log-odds correction (or calibrate on an unmodified validation fold) before using probabilities for expected-value decisions.
- **Accuracy & ROC-AUC can deceive under extreme skew:** A dummy all-zero predictor hits `0.99` accuracy at 1% prevalence. Even a good ROC-AUC (`0.98`) can hide terrible precision (e.g., 10× more false positives than true positives). Always report PR-AUC alongside ROC-AUC and pick thresholds via a cost matrix.
- **SMOTE creates impossible points & leaks:** Interpolating linearly between minority neighbors crosses class boundaries in high-d or multimodal spaces, breaks discrete/one-hot columns into fractions like `0.37`, and destroys calibration. Furthermore, applying SMOTE before CV splits leaks synthetic validation copies into train.
- **Class weights beat naive oversampling for well-specified losses:** For convex proper scoring losses (logistic regression, GBDTs with log loss), `sample_weight` / `class_weight` matches the expected weighted loss without duplicating rows (which inflates effective $N$ and causes trees/early stopping to overfit repeated minority examples).
- **Double-correcting imbalance:** Combining `scale_pos_weight=neg/pos` *and* downsampling negatives *and* lowering the threshold stacks three prior shifts, destroying calibration and flooding false positives. Usually tune the **decision threshold** first before altering the training objective!
- **Proper scoring rules stay optimal at the true prior:** Log loss and Brier score are strictly proper — a sufficiently expressive model trained at the true prior learns calibrated true posteriors directly. Reweighting is only needed when optimizing a constrained model's recall focus or fighting extreme gradient underflow/mini-batch starvation.
- **Minimum positive count limits evaluation precision:** With only 20 positive test examples, a single flipped prediction shifts recall by 5 percentage points and creates wide confidence intervals on PR-AUC and F1. Report counts (`TP/FP/FN`) and bootstrap CIs rather than point estimates alone.
- **XGBoost `scale_pos_weight` destabilizes Newton steps:** Very large `scale_pos_weight` (e.g., `1000`) scales both gradients and Hessians for positives by `1000`, letting a single positive dominate leaf splits relative to `min_child_weight`. Adjust `min_child_weight` and check `max_delta_step=1` alongside it.

**See:** [Precision, Recall, and F1](metrics.md#precision-recall-and-f1) · [PR-AUC and Average Precision](metrics.md#pr-auc-and-average-precision) · [Threshold Selection and Cost Matrices](metrics.md#threshold-selection-and-cost-matrices) · [Calibration, Brier Score, and ECE](metrics.md#calibration-brier-score-and-ece) · **Learn more:** [scikit-learn Common Pitfalls](https://scikit-learn.org/stable/common_pitfalls.html) · [scikit-learn Cross-Validation](https://scikit-learn.org/stable/modules/cross_validation.html)
