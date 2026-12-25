# Trees and Ensembles
> Scope: CART, impurity/split criteria, bagging/OOB, Random Forest & Extra-Trees, AdaBoost, Gradient Boosting, XGBoost/LightGBM/CatBoost, and feature importance/SHAP · **Related:** [README.md](README.md) · [ml_fundamentals.md](ml_fundamentals.md) · [metrics.md](metrics.md) · [../00_math/information_theory.md](../00_math/information_theory.md) · **Source:** Classic ML foundations

---

### Decision Trees and CART

**What:** CART (Classification and Regression Trees) recursively partitions feature space with axis-aligned binary splits ($x_j \le t$) to greedily minimize child node impurity or variance. Each terminal leaf predicts a constant value (majority class, class proportion, or target mean/median), producing an interpretable piecewise-constant function.

**Why/When:** Workhorse base learner for Random Forests and GBDTs, and occasionally used standalone for transparent rule extraction or threshold discovery on small tabular datasets where explainability beats peak accuracy.

**Key eq:** Greedy split objective at node $S$ of size $N_S$, splitting into $S_L(j, t) = \lbrace i \in S : x_{ij} \le t \rbrace$ and $S_R(j, t) = S \setminus S_L$:

$$\Delta I(S; j, t) = I(S) - \frac{N_L}{N_S} I(S_L) - \frac{N_R}{N_S} I(S_R)$$

**Example:**

```python
import numpy as np
X, y = np.array([1, 2, 3, 4, 5, 6]), np.array([0, 0, 0, 1, 1, 1])
def gini(lbl):
    p = np.bincount(lbl, minlength=2) / len(lbl)
    return float(1.0 - (p ** 2).sum())
parent = gini(y)
best = max(((t, parent - (len(y[X<=t])*gini(y[X<=t]) + len(y[X>t])*gini(y[X>t]))/len(y))
            for t in [1.5, 2.5, 3.5, 4.5, 5.5]), key=lambda z: z[1])
print(f"parent={parent:.4f} best_t={best[0]} gain={best[1]:.4f}")  # parent=0.5000 best_t=3.5 gain=0.5000
print("predict x=100:", float(y[X > best[0]].mean()))  # 1.0
```

**Gotchas & Edge Cases:**

- **Zero extrapolation beyond training range:** Leaves output constants computed from training targets, so a regression tree trained on `x in [1, 6]` predicts the exact same leaf value at `x = 100` (and cannot extrapolate time trends like growing revenue!). Detrend, predict residuals/deltas, or blend with a linear model when extrapolating.
- **Extreme instability (high variance):** Changing a single training row can flip the root split, cascading into a completely different tree structure. Never interpret a single unpruned tree's splits as stable causal rules — stabilize via bagging/Random Forest.
- **Greedy myopia misses XOR & diagonal boundaries:** A single axis-aligned split has zero gain on 2D XOR (`(0,0)->0, (1,1)->0, (0,1)->1, (1,0)->1`), requiring deeper splits or rotated features (`x1 + x2`, `x1 - x2`, PCA). Deep trees approximate diagonal boundaries with ugly staircase artifacts.
- **Invariant to monotone feature transforms (only):** Scaling, `log`, or `exp` leaves tree splits identical — so `StandardScaler` is unnecessary — **except** cross-feature combinations (`x1 / x2`, `x1 - x2`) are *not* automatic and often dramatically boost accuracy!
- **Unpruned trees memorize perfectly:** Default `DecisionTreeClassifier(max_depth=None, min_samples_leaf=1)` grows until every leaf is pure (or identical feature vectors), hitting 100% train accuracy and badly overfitting noise. Control complexity with `max_depth`, `min_samples_leaf`, or cost-complexity pruning (`ccp_alpha`).
- **Missing-value handling differs across versions/APIs:** Older scikit-learn `DecisionTree*` raised on `NaN`s; newer scikit-learn (≥1.3 for `splitter='best'`, ≥1.4 for `splitter='random'` and `RandomForest*`) routes missing values to whichever child maximizes gain, whereas `HistGradientBoosting*`, XGBoost, LightGBM, and CatBoost learn native default directions per split.
- **Sample-size bias in `min_samples_split` vs `min_samples_leaf`:** Passing `min_samples_split=2` still allows a split creating a 1-row outlier leaf. Setting `min_samples_leaf` (e.g., 5–50) directly prevents tiny high-variance leaves and smooths predicted probabilities.
- **Memory & tie-breaking nondeterminism:** Scikit-learn's `random_state` affects feature ordering ties even when `max_features=None` (deterministic splits can still tie on constant-gain features).

**See:** [Split Criteria and Impurity](#split-criteria-and-impurity) · [Bagging and Out-of-Bag Error](#bagging-and-out-of-bag-error) · [Random Forest and Extra-Trees](#random-forest-and-extra-trees) · **Learn more:** [scikit-learn Decision Trees](https://scikit-learn.org/stable/modules/tree.html) · [Decision tree learning](https://en.wikipedia.org/wiki/Decision_tree_learning)

---

### Split Criteria and Impurity

**What:** Split criteria measure node homogeneity so CART selects the most informative partition. Classification uses Gini impurity or Shannon entropy (information gain); regression uses MSE (variance reduction), Poisson deviance, or MAE. All three classification criteria peak at uniform class mixtures and vanish at pure nodes.

**Why/When:** Determines split sensitivity, computational cost, and robustness to outliers across tree learners. Gini and entropy agree on roughly 98% of splits in practice, while regression criterion choice shifts predictions between conditional mean (MSE) and median (MAE).

**Key eq:** For class proportions $p_c$ at a node: $G(p) = 1 - \sum_{c=1}^C p_c^2$, $H(p) = -\sum_{c=1}^C p_c \log_2 p_c$, and misclassification error $E(p) = 1 - \max_c p_c$. Regression MSE gain equals variance reduction: $\Delta \mathrm{Var} = \mathrm{Var}(y_S) - \frac{N_L}{N_S}\mathrm{Var}(y_L) - \frac{N_R}{N_S}\mathrm{Var}(y_R)$.

**Example:**

```python
import numpy as np
def entropy(p): return float(-np.sum(p * np.log2(np.clip(p, 1e-15, 1.0)))) + 0.0
def gini_p(p): return float(1.0 - np.sum(p ** 2))
def miscls(p): return float(1.0 - np.max(p))
for name, p in [("pure", [1.0, 0.0]), ("80/20", [0.8, 0.2]), ("50/50", [0.5, 0.5])]:
    p = np.array(p)
    print(name, round(gini_p(p), 4), round(entropy(p), 4), round(miscls(p), 4))  # pure 0.0 0.0 0.0; 80/20 0.32 0.7219 0.2; 50/50 0.5 1.0 0.5
y = np.array([1.0, 2.0, 9.0, 10.0])
print("var_red:", round(float(y.var() - 0.5*(y[:2].var() + y[2:].var())), 4))  # 16.0
```

**Gotchas & Edge Cases:**

- **Why misclassification error fails for splitting:** $E(p) = 1 - \max_c p_c$ is piecewise linear (not strictly concave!), so splitting an `(800, 200)` node into `(400, 50)` and `(400, 150)` gives **zero gain** (`0.2 = 0.45*(50/450) + 0.55*(150/550)`) because both children keep the majority class. Strictly concave Gini (`+0.0129`) and entropy (`+0.0305` bits) still reward the purer split and strongly improve leaf probability estimates.
- **High-cardinality split bias:** Greedy information gain and Gini reduction favor features with many unique values (IDs, timestamps, continuous noise) because more candidate thresholds increase the max spurious gain over a finite sample! Use `min_samples_leaf`, regularization, or permutation/SHAP evaluation rather than raw split gain.
- **Gini vs entropy scaling and speed:** Entropy uses `log` (slightly slower in exact scans) and peaks at `1.0` (binary) vs `0.5` for Gini; entropy penalizes rare misclassifications slightly more steeply near `0`/`1`, while Gini equals expected error of a random class-proportional guess. `criterion="log_loss"` and `"entropy"` are aliases (same splits).
- **`0 * log(0) = NaN` in hand-rolled entropy:** Pure nodes contain `p = 0`; clip probabilities before `log` (or filter `p > 0`) and add `+ 0.0` to eliminate `-0.0`.
- **MAE (`absolute_error`) regression trees are $O(N^2)$ slow:** Unlike MSE (exact $O(N)$ incremental prefix sums of $\sum y$ and $\sum y^2$), scikit-learn's `criterion="absolute_error"` must recompute medians across candidate splits, making deep trees orders of magnitude slower on large $N$. Use Huber/MSE on trimmed targets or `HistGradientBoostingRegressor(loss="absolute_error")` instead.
- **MSE splits chased by single outliers:** One target value of `1e6` dominates node variance and forces the tree to isolate that single outlier at the root instead of modeling the bulk distribution. Winsorize targets, log-transform skewed positives, or use `poisson` / `absolute_error` loss.
- **Binary-split categorical encoding explosion:** For an unordered category with $K$ levels, finding the exact optimal binary subset checks $2^{K-1} - 1$ partitions. For binary classification or MSE regression, sorting categories by target mean reduces this to $K - 1$ linear thresholds (Fisher's theorem — used by LightGBM!), though it overfits rare categories without smoothing.

**See:** [Decision Trees and CART](#decision-trees-and-cart) · [Shannon Entropy](../00_math/information_theory.md#shannon-entropy) · [Feature Importance and SHAP](#feature-importance-and-shap) · **Learn more:** [scikit-learn Decision Trees](https://scikit-learn.org/stable/modules/tree.html) · [Decision tree learning](https://en.wikipedia.org/wiki/Decision_tree_learning)

---

### Bagging and Out-of-Bag Error

**What:** Bagging (bootstrap aggregating) trains $B$ independent estimators in parallel on bootstrap samples (sampling $N$ rows with replacement) and averages their predictions (or votes). Each bootstrap draw omits roughly $e^{-1} \approx 36.8$% of rows, providing a free out-of-bag (OOB) validation estimate without holding out a separate split.

**Why/When:** Dramatically cuts variance of unstable, low-bias learners (deep decision trees, unpruned regressors) without inflating bias. Parallelizable across cores and robust to modest hyperparameter choices.

**Key eq:** Probability row $i$ is excluded from one bootstrap draw of size $N$: $P(i \notin \mathcal{B}_b) = \left(1 - \frac{1}{N}\right)^N \xrightarrow{N\to\infty} e^{-1} \approx 0.3679$. Bagged estimator variance with pairwise tree correlation $\rho$ and single-tree variance $\sigma^2$:

$$\mathrm{Var}\left(\frac{1}{B}\sum_{b=1}^{B} \hat f_b(x)\right) = \rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$$

**Example:**

```python
import numpy as np
n = 1000
print("(1-1/n)^n:", round((1.0 - 1.0/n) ** n, 4), "exp(-1):", round(float(np.exp(-1)), 4))  # 0.3677 0.3679
rng = np.random.default_rng(0)
oob_cnt = np.zeros(n)
for _ in range(200):
    oob = np.setdiff1d(np.arange(n), rng.integers(0, n, n))
    oob_cnt[oob] += 1
print("mean OOB:", round(float(oob_cnt.mean()), 2), "min:", int(oob_cnt.min()))  # 73.4 51
print("var ratio B=100 rho=0.25:", round(0.25 + 0.75 / 100, 4))  # 0.2575
```

**Gotchas & Edge Cases:**

- **OOB error is NOT leak-free for temporal, grouped, or preprocessed data:** Row-level bootstrapping puts future rows and same-user records into the "in-bag" trees predicting an "OOB" row, giving wildly optimistic OOB scores! Likewise, fitting scalers/target encoders before bagging leaks into OOB predictions.
- **Too few trees break OOB estimates:** With `n_estimators=10`, some rows are never OOB (`(1 - 0.368)^10 ≈ 1%`), causing `oob_score=True` to warn or drop rows. Use `B >= 100` (above, `B=200` gives mean `73.4` and min `51` OOB trees per row).
- **Bagging does NOT reduce bias (and can slightly increase it):** Each bootstrap tree sees only ~`63.2%` unique rows, so bagging a high-bias model (linear regression, depth-1 stumps) leaves bias unchanged (or slightly worse due to smaller effective sample size).
- **Correlated trees hit a variance floor $\rho\sigma^2$:** When one dominant feature always wins the root split, every bootstrap tree looks almost identical ($\rho \to 1$), starving bagging gains. Random Forest fixes this by subsampling features at each split.
- **Bootstrap vs subsampling without replacement (`max_samples < 1.0`):** `RandomForest*(max_samples=0.5)` still bootstraps **with** replacement (OOB $\approx e^{-0.5} \approx$ 60.7%, not `1 - max_samples`). Sampling without replacement is `BaggingClassifier(bootstrap=False, max_samples=0.5)`, which then cannot compute `oob_score`.
- **Soft vs hard voting:** Averaging predicted probabilities (`predict_proba`) preserves confidence and generally beats majority voting on hard `0/1` class predictions for Brier/log loss and ROC-AUC.
- **Tuning hyperparameters on OOB error still overfits:** Checking 50 configs against `oob_score_` induces the same validation-set selection bias as tuning on a single holdout split. Keep a final test set untouched.

**See:** [Random Forest and Extra-Trees](#random-forest-and-extra-trees) · [Bias-Variance and Model Complexity](ml_fundamentals.md#bias-variance-and-model-complexity) · [Cross-Validation Strategies](ml_fundamentals.md#cross-validation-strategies) · **Learn more:** [scikit-learn Ensembles](https://scikit-learn.org/stable/modules/ensemble.html) · [scikit-learn Decision Trees](https://scikit-learn.org/stable/modules/tree.html)

---

### Random Forest and Extra-Trees

**What:** Random Forest decorrelates bagged trees by selecting a random subset of $m$ features at *every* split rather than scanning all $d$ features, lowering inter-tree correlation $\rho$. Extra-Trees (Extremely Randomized Trees) goes further by picking split thresholds at random (usually without bootstrapping), trading slight bias increase for lower variance and faster training.

**Why/When:** Best zero-fuss, low-tuning tabular baseline: resists overfitting as `n_estimators` grows, handles nonlinearities and interactions out of the box, supports parallel training, and exposes reliable OOB diagnostics on i.i.d. data.

**Key eq:** Default split subset $m \approx \sqrt{d}$ (classification) or $m \approx d/3$ (regression; note scikit-learn uses `max_features=1.0` for regression!), reducing ensemble variance from $\rho_{\mathrm{bag}}\sigma^2 + \frac{1-\rho_{\mathrm{bag}}}{B}\sigma^2$ to $\rho_{\mathrm{RF}}\sigma^2 + \frac{1-\rho_{\mathrm{RF}}}{B}\sigma^2$ with $\rho_{\mathrm{RF}} \ll \rho_{\mathrm{bag}}$.

**Example:**

```python
import numpy as np
for B in (1, 10, 100, 1000):
    v_bag = 0.60 + 0.40 / B   # bagging (high corr rho=0.60)
    v_rf  = 0.25 + 0.75 / B   # RF feature subsampling (rho=0.25)
    print(f"B={B:4d} bag={v_bag:.4f} rf={v_rf:.4f}")
d = 100
print("sqrt(d):", int(np.sqrt(d)), "d/3:", d // 3)  # 10 33
# Note output: B=1 (1.0000, 1.0000), B=10 (0.6400, 0.3250), B=100 (0.6040, 0.2575), B=1000 (0.6004, 0.2507)
```

**Gotchas & Edge Cases:**

- **`RandomForestRegressor` default `max_features=1.0` trap:** Scikit-learn ≥1.1 changed `RandomForestRegressor` from `"auto"` (`1.0`, plain bagging!) to explicit `1.0` (still **all** features — zero feature subsampling!), while `RandomForestClassifier` defaults to `"sqrt"`. For regression with correlated features, tune `max_features=0.33` or `"sqrt"` explicitly!
- **Adding more trees does NOT overfit (usually):** Unlike GBDTs, increasing `n_estimators` only shrinks the $\frac{1-\rho}{B}\sigma^2$ Monte Carlo term toward the asymptotic floor $\rho\sigma^2$ — it rarely causes overfitting (though it increases RAM and inference latency linearly).
- **Poor calibration near `0` and `1`:** Averaging votes/probabilities from deep trees pulls extreme predictions *inward* away from `0` and `1` (sigmoid-shaped distortion in reliability diagrams). Apply Platt scaling or isotonic calibration on held-out data if true probabilities matter.
- **High noise-to-signal feature ratio starves `max_features="sqrt"`:** With 10 informative features and 1,000 pure-noise features, `sqrt(1010) ≈ 32` draws only `~0.3` real features per split! Increase `max_features` or prune pure-noise columns first.
- **Extra-Trees default `bootstrap=False`:** `ExtraTreesClassifier`/`Regressor` disable bootstrapping by default (using 100% of rows per tree) and randomize thresholds — making them much faster and smoother, though `oob_score=True` raises unless you explicitly set `bootstrap=True`.
- **Huge model size on disk:** Deep trees on $N=10^6$ rows with `n_estimators=500` easily consume gigabytes of RAM and slow inference. Cap `max_depth` or `min_samples_leaf=5–20` (often improves generalization too!).
- **Cannot extrapolate & struggles with sparse high-d linear signal:** Like CART, forests cannot extrapolate trends outside training targets and need far more data than Ridge/logistic regression to learn smooth linear sums across hundreds of weak features (e.g., TF-IDF).
- **MDI feature importance bias:** Default `feature_importances_` overweights high-cardinality continuous features and noise — see [Feature Importance and SHAP](#feature-importance-and-shap).

**See:** [Bagging and Out-of-Bag Error](#bagging-and-out-of-bag-error) · [Gradient Boosting](#gradient-boosting) · [Feature Importance and SHAP](#feature-importance-and-shap) · **Learn more:** [scikit-learn Ensembles](https://scikit-learn.org/stable/modules/ensemble.html) · [scikit-learn Permutation Importance](https://scikit-learn.org/stable/modules/permutation_importance.html)

---

### AdaBoost

**What:** AdaBoost (Adaptive Boosting) trains weak learners sequentially (typically depth-1 decision stumps), exponentially reweighting misclassified training examples so each subsequent learner focuses on harder errors. Final predictions take a weighted vote proportional to each learner's log-odds accuracy.

**Why/When:** Classic boosting algorithm illustrating additive exponential loss minimization. Today largely superseded by Gradient Boosting (XGBoost/LightGBM/CatBoost) on noisy tabular tasks, yet remains valuable conceptually and for clean low-noise binary classification.

**Key eq:** Discrete AdaBoost (AdaBoost.M1 with $y_i \in \lbrace -1, +1 \rbrace$) computes weighted error $\epsilon_m = \sum_{h_m(x_i) \ne y_i} w_i^{(m)}$, learner weight $\alpha_m = \frac{1}{2}\ln\frac{1 - \epsilon_m}{\epsilon_m}$, and updates (note scikit-learn's `SAMME` uses $\alpha_m = \ln\frac{1-\epsilon_m}{\epsilon_m} + \ln(K-1)$ with no $\frac{1}{2}$, which at $K=2$ is $2\times$ textbook $\alpha_m$ and gives identical `sign(F)` and normalized weights):

$$w_i^{(m+1)} \propto w_i^{(m)}\exp\left(-\alpha_m y_i h_m(x_i)\right), \qquad F_M(x) = \mathrm{sign}\left(\sum_{m=1}^{M} \alpha_m h_m(x)\right)$$

**Example:**

```python
import numpy as np
y = np.array([1, 1, 1, -1, -1, -1])
w = np.full(len(y), 1.0 / len(y))
h = np.array([1, 1, -1, -1, -1, -1])
err = float(w[h != y].sum())
alpha = 0.5 * np.log((1.0 - err) / err)
w_new = w * np.exp(-alpha * y * h)
w_new /= w_new.sum()
print(f"err={err:.4f} alpha={alpha:.4f}")  # err=0.1667 alpha=0.8047
print("ok/miss:", round(float(w_new[0]), 4), round(float(w_new[2]), 4))  # 0.1 0.5
print("miss sum:", round(float(w_new[h != y].sum()), 4))  # 0.5
```

**Gotchas & Edge Cases:**

- **Extreme sensitivity to label noise and outliers:** Because AdaBoost minimizes **exponential loss** $\exp(-y F(x))$ (which grows vastly faster than log loss or hinge loss for negative margins!), a single mislabeled row accumulates runaway weight $w_i$ and hijacks later stumps. Switch to Gradient Boosting with log loss or Huber loss on noisy data.
- **Zero-error division / infinity:** If a weak learner achieves $\epsilon_m = 0$ (e.g., passing a deep overfit tree instead of a stump!), $\log((1-\epsilon)/\epsilon) = +\infty$. Implementations stop early or clip $\epsilon$ away from `0` and `0.5`.
- **Worse-than-random learner ($\epsilon_m \ge 0.5$):** Yields $\alpha_m \le 0$ (flipping the learner's sign!). Binary AdaBoost stops or requires weak learners strictly better than `50%` (multiclass `SAMME` only needs $\epsilon_m \lt 1 - 1/K$).
- **Exact `0.5` total error invariant:** After every binary update, the sum of renormalized weights on misclassified rows **always** equals `0.5` (`0.5` above!), guaranteeing the next learner cannot trivially copy the previous one.
- **Deprecated `SAMME.R` in scikit-learn:** Scikit-learn ≥1.4 deprecated `algorithm="SAMME.R"` (which required `predict_proba`) and ≥1.6 removed it, leaving discrete `SAMME` (which does not) as the sole option — silently changing scores when migrating older code.
- **Default `learning_rate=1.0` overfits fast:** Lowering `learning_rate` (e.g., `0.05–0.1`) while raising `n_estimators` shrinks $\alpha_m$ updates and acts as regularization against noisy outliers.
- **Miscalibrated margins:** AdaBoost optimizes exponential loss, producing predictions centered around the log-odds scaled by `1/2` ($F(x) = \frac{1}{2}\log\frac{P(y=1\mid x)}{P(y=-1\mid x)}$) — uncalibrated without scaling/Platt calibration.

**See:** [Gradient Boosting](#gradient-boosting) · [Log Loss and Multi-Class Scoring](metrics.md#log-loss-and-multi-class-scoring) · [Bias-Variance and Model Complexity](ml_fundamentals.md#bias-variance-and-model-complexity) · **Learn more:** [scikit-learn Ensembles](https://scikit-learn.org/stable/modules/ensemble.html)

---

### Gradient Boosting

**What:** Gradient boosting builds an additive ensemble $F_M(x)$ sequentially by fitting each new shallow tree $h_m(x)$ to the negative gradient (pseudo-residuals) of a differentiable loss with respect to the current ensemble predictions. Shrinking each step by a learning rate $\eta$ regularizes updates and prevents aggressive overfitting.

**Why/When:** Dominant paradigm for structured/tabular ML across regression, binary/multiclass classification, ranking, and quantile forecasting. Flexibly accepts *any* smooth loss (MSE, log loss, Huber, Poisson, pinball) unlike AdaBoost's rigid exponential loss.

**Key eq:** Functional gradient descent in prediction space: initialize $F_0(x) = \arg\min_c \sum_i L(y_i, c)$; at step $m = 1,\dots,M$, compute pseudo-residuals $r_{im} = -\left[\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}\right]_ {F=F_{m-1}}$, fit tree $h_m$ to $\lbrace (x_i, r_{im}) \rbrace$, and update:

$$F_m(x) = F_{m-1}(x) + \eta \gamma_m h_m(x)$$

**Example:**

```python
import numpy as np
y = np.array([1.0, 2.0, 5.0, 6.0])
F = np.full_like(y, y.mean())
eta = 0.5
for m in range(1, 4):
    r = y - F
    step = np.where(np.arange(4) < 2, r[:2].mean(), r[2:].mean())
    F = F + eta * step
    mse = float(np.mean((y - F) ** 2))
    print(f"m={m} F={[round(float(v), 3) for v in F]} mse={mse:.4f}")
# m=1 F=[2.5, 2.5, 4.5, 4.5] mse=1.2500
# m=2 F=[2.0, 2.0, 5.0, 5.0] mse=0.5000; m=3 F=[1.75, 1.75, 5.25, 5.25] mse=0.3125
```

**Gotchas & Edge Cases:**

- **Can overfit with too many trees:** Unlike Random Forest, running `n_estimators` too high memorizes residual noise and degrades validation loss! Pair a small `learning_rate` (`0.01–0.1`) with early stopping on a held-out validation fold (never the test set!).
- **`learning_rate` vs `n_estimators` trade-off:** Halving `learning_rate` usually needs ~`2x` more trees (not exact for stochastic subsampling) and yields smoother, lower-variance fits at higher training/inference cost.
- **Residual ≠ target for non-MSE losses:** Only squared error gives $r_{im} = y_i - F_{m-1}(x_i)$. For binary log loss in log-odds space, $r_{im} = y_i - \sigma(F_{m-1}(x_i))$ and leaf values require a Newton step dividing by the Hessian $p(1-p)$ (not the raw mean of $r_{im}$!).
- **Early-stopping leakage:** Passing `test` data as `eval_set` leaks test loss directly into choosing `n_estimators`, making reported metrics optimistically biased. Use an inner validation split or CV-mean stopping round, then refit carefully.
- **Shallow trees control interaction order:** Depth $D$ trees can capture at most $D$-way feature interactions (`max_depth=1` gives an additive model with zero interactions; `3–8` is typical for tabular data). Using `max_depth=20` like Random Forest drastically overfits GBDTs.
- **Row/column subsampling (`subsample < 1.0`, `colsample_bytree < 1.0`):** Stochastic gradient boosting lowers variance, speeds up training, and breaks correlation between sequential trees — typically `0.6–0.9` works best.
- **Classic sklearn `GradientBoosting*` is slow & lacks `NaN` support:** Historically single-threaded exact splitting that rejected `NaN`s. Prefer `HistGradientBoostingClassifier`/`Regressor` (histogram binning + native `NaN` + categorical support) or XGBoost/LightGBM/CatBoost.
- **Zero-mean initialization bug in custom loops:** Starting classification GBDTs at `F_0 = 0` (`p = 0.5`) instead of $\mathrm{logit}(\bar y)$ wastes early trees just learning the base rate (and slows convergence severely at 0.5% prevalence).

**See:** [XGBoost, LightGBM, and CatBoost](#xgboost-lightgbm-and-catboost) · [AdaBoost](#adaboost) · [Overfitting, Underfitting, and Capacity](ml_fundamentals.md#overfitting-underfitting-and-capacity) · **Learn more:** [scikit-learn Ensembles](https://scikit-learn.org/stable/modules/ensemble.html)

---

### XGBoost, LightGBM, and CatBoost

**What:** Modern histogram-based GBDT libraries accelerate gradient boosting with second-order (Newton) leaf updates, explicit L1/L2 leaf regularization, native missing-value handling, and specialized tree growth/categorical strategies: XGBoost (depth-wise, exact/hist), LightGBM (leaf-wise + GOSS/EFB), and CatBoost (oblivious/symmetric trees + ordered boosting).

**Why/When:** Default top-performing models for medium-to-large tabular data ($N \sim 10^3$ to $10^7$). Pick based on dataset shape: LightGBM for speed on huge $N$, CatBoost for heavy categorical features and minimal tuning, XGBoost for mature GPU/ecosystem support and fine-grained regularization.

**Key eq:** With first/second gradients $g_i = \partial_{\hat y} L(y_i, \hat y_i)$, $h_i = \partial_{\hat y}^2 L(y_i, \hat y_i)$, node sums $G = \sum_{i\in I} g_i$, $H = \sum_{i\in I} h_i$, L2 penalty $\lambda_{\mathrm{leaf}}$, and complexity cost $\gamma_{\mathrm{split}}$:

$$w_j^{\ast} = -\frac{G_j}{H_j + \lambda_{\mathrm{leaf}}}, \qquad \mathrm{Gain} = \frac{1}{2}\left[\frac{G_L^2}{H_L + \lambda_{\mathrm{leaf}}} + \frac{G_R^2}{H_R + \lambda_{\mathrm{leaf}}} - \frac{G^2}{H + \lambda_{\mathrm{leaf}}}\right] - \gamma_{\mathrm{split}}$$

**Example:**

```python
import numpy as np
def leaf_stats(g, h, lam=1.0):
    G, H = float(np.sum(g)), float(np.sum(h))
    return -G / (H + lam), 0.5 * (G ** 2) / (H + lam)
g, h = np.array([-2.0, -1.0, 1.5, 2.5]), np.ones(4)
_, s_root = leaf_stats(g, h, lam=1.0)
wL, sL = leaf_stats(g[:2], h[:2], lam=1.0)
wR, sR = leaf_stats(g[2:], h[2:], lam=1.0)
gain = sL + sR - s_root - 2.0
print(f"wL={wL:.3f} wR={wR:.3f} gain={gain:.3f}")  # wL=1.000 wR=-1.333 gain=2.067
```

**Gotchas & Edge Cases:**

- **LightGBM leaf-wise overfitting:** LightGBM splits the single leaf with highest loss reduction (best-first) instead of growing full levels like XGBoost (depth-wise). On small $N$ or deep `num_leaves`, it grows lopsided skinny trees that overfit rapidly — constrain `num_leaves` ($\lt 2^{\text{max depth}}$), `min_child_samples`, and `max_depth` together!
- **CatBoost oblivious trees act as strong regularizers:** Every node at the same depth uses the **exact same feature and threshold**, producing balanced decision tables ($2^D$ leaves) that are blazing fast at CPU inference and naturally resist overfitting — though they can slightly underfit sharp asymmetric interactions unless depth is raised (`6–10`).
- **XGBoost `min_child_weight` is a Hessian sum, not a row count:** In XGBoost binary log loss, the Hessian is $h_i = p_i(1 - p_i) \le 0.25$! Therefore `min_child_weight=1` requires at least `4` balanced rows — or `~100` confident rows at `p=0.01` — making `min_child_weight` behave **totally differently** than `min_samples_leaf` (row count) in LightGBM/sklearn!
- **Native missing-value direction shifts silently:** XGBoost learns a default left/right branch for `NaN`s at *training* time; if a feature has zero `NaN`s during training and suddenly gets `NaN`s at inference, it falls back arbitrarily (typically right/default branch). Test serving robustness with injected `NaN`s.
- **Native categorical traps:** LightGBM needs integer-coded `category` dtype (and `min_data_per_group` / `cat_smooth` to avoid overfitting rare IDs via Fisher sorting!). CatBoost computes ordered target statistics (permutation-based to prevent target leakage) directly from string columns, whereas XGBoost requires `enable_categorical=True` (`hist`/`approx` tree method) + `category` dtype.
- **Histogram binning loses fine threshold precision:** Default `max_bin=255` (LightGBM) or `256` (XGBoost) merges continuous values into quantile bins — usually great, occasionally hurting exact boundary tasks (e.g., legal cutoffs, sparse counts) where raising `max_bin` or switching to `tree_method="exact"` helps.
- **`eval_metric` vs `objective` mismatch & multi-metric early stopping:** XGBoost/LightGBM train with smooth `objective` and monitor `eval_metric` for early stopping. XGBoost early-stops on the **last** metric in the `eval_metric` list, whereas LightGBM stops using **all** metrics unless `first_metric_only=True`.
- **CatBoost ordered boosting slowness & `allow_writing_files=False`:** By default CatBoost writes `catboost_info/` logs to disk and uses slower ordered boosting on small datasets (`<50k` rows); pass `allow_writing_files=False` in clean pipelines and verify `boosting_type="Plain"` vs `"Ordered"` when benchmarking speed.

**See:** [Gradient Boosting](#gradient-boosting) · [Feature Importance and SHAP](#feature-importance-and-shap) · [Feature Scaling and Encoding](ml_fundamentals.md#feature-scaling-and-encoding) · **Learn more:** [XGBoost Model Tutorial](https://xgboost.readthedocs.io/en/stable/tutorials/model.html) · [LightGBM Features](https://lightgbm.readthedocs.io/en/stable/Features.html) · [CatBoost Algorithm Stages](https://catboost.ai/docs/en/concepts/algorithm-main-stages)

---

### Feature Importance and SHAP

**What:** Feature importance attributes model predictive power or individual predictions to input features. Built-in MDI/gain aggregates in-sample split impurity reductions; permutation importance measures held-out score drop when a column is shuffled; SHAP computes game-theoretic Shapley values guaranteeing local accuracy (contributions sum exactly to $f(x) - \mathbb{E}[f(X)]$).

**Why/When:** Drives debugging (catching leaked columns and spurious shortcuts), feature pruning, stakeholder explanations, and slice-level model auditing — provided importance is computed on held-out data and collinearity traps are accounted for.

**Key eq:** Efficiency (local accuracy): $\sum_{j=1}^d \phi_j(x) = f(x) - \mathbb{E}[f(X)]$. Exact Shapley value over all feature subsets $S \subseteq F \setminus \lbrace j \rbrace$:

$$\phi_j(x) = \sum_{S \subseteq F \setminus \lbrace j \rbrace} \frac{\lvert S \rvert! (\lvert F \rvert - \lvert S \rvert - 1)!}{\lvert F \rvert!}\Big[v(S \cup \lbrace j \rbrace) - v(S)\Big]$$

**Example:**

```python
# Exact 2-feature Shapley: v({}) = 0, v({0}) = 2, v({1}) = 1, v({0,1}) = 5
v = {frozenset(): 0.0, frozenset([0]): 2.0, frozenset([1]): 1.0, frozenset([0, 1]): 5.0}
phi = []
for i in (0, 1):
    j = 1 - i
    s = 0.5 * (v[frozenset([i])] - v[frozenset()]) + 0.5 * (v[frozenset([0, 1])] - v[frozenset([j])])
    phi.append(s)
print("shap:", phi, "sum:", sum(phi), "delta:", v[frozenset([0, 1])] - v[frozenset()])  # [3.0, 2.0] 5.0 5.0
```

**Gotchas & Edge Cases:**

- **Gini / MDI (`feature_importances_`) bias toward high-cardinality & noise:** Computing split impurity reduction on the **training** set rewards continuous IDs and random uniform columns that offer thousands of split points — even when they hurt test error! Never trust MDI alone; compute permutation importance or SHAP on **held-out** data.
- **XGBoost `importance_type` defaults to `"weight"` (split count) in `.get_score()`:** Counting how often a feature splits favors high-cardinality columns even more than impurity reduction! Note `feature_importances_` on the sklearn wrapper defaults to `"gain"`, whereas `Booster.get_score()` defaults to `"weight"` (`total_gain` or SHAP is far more informative).
- **Collinear features dilute permutation importance:** If `x1` and `x2` are near-duplicates, shuffling `x1` leaves `x2` carrying the signal — making **both** look unimportant in permutation importance! Group correlated columns or check dendrogram clusters before pruning.
- **Permutation importance creates impossible off-manifold points:** Shuffling `is_pregnant` independently of `sex` evaluates the model on unrealistic combinations (`male & pregnant`), attributing noisy drops to unrelated interactions. Conditional permutation or Shapley interventional/observational choices matter here.
- **TreeSHAP `path_dependent` vs `interventional` correlation trap:** Path-dependent TreeSHAP assigns **zero** credit to features a tree never splits on (attributing credit to correlated unused features is a property of observational/conditional Shapley in general, not path-dependent TreeSHAP). Note `feature_perturbation="auto"` selects interventional mode when `data=` is passed, which stays strictly faithful to the model at the cost of evaluating off-manifold combinations.
- **SHAP space mismatch (log-odds vs probability):** For binary XGBoost/LightGBM classifiers, TreeSHAP outputs raw **margin (log-odds)** by default (where contributions add linearly!), NOT probabilities! Passing `model_output="probability"` requires interventional mode and background data (`data=X_bg`), and makes attributions nonlinear.
- **Importance ≠ causality:** A high-SHAP feature (e.g., `ice_cream_sales` predicting drownings, or a leaked post-outcome timestamp) reflects **association** used by the model, never causal intervention effect (`do(X=x)`).
- **Overfit model produces bogus SHAP explanations:** Computing SHAP on training rows of an overfit tree just explains memorized noise. Always compute SHAP and permutation importance on out-of-fold / validation sets.

**See:** [Decision Trees and CART](#decision-trees-and-cart) · [XGBoost, LightGBM, and CatBoost](#xgboost-lightgbm-and-catboost) · [Data Leakage](ml_fundamentals.md#data-leakage) · **Learn more:** [scikit-learn Permutation Importance](https://scikit-learn.org/stable/modules/permutation_importance.html) · [SHAP Introduction](https://shap.readthedocs.io/en/latest/example_notebooks/overviews/An%20introduction%20to%20explainable%20AI%20with%20Shapley%20values.html)
