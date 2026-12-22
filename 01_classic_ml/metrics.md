# Classification and Regression Metrics
> Scope: Confusion matrix, precision/recall/F1, ROC-AUC, PR-AUC/AP, calibration/Brier/ECE, log loss, regression metrics, and cost-optimal thresholds · **Related:** [README.md](README.md) · [ml_fundamentals.md](ml_fundamentals.md) · [../00_math/information_theory.md](../00_math/information_theory.md) · [../00_math/probability_stats.md](../00_math/probability_stats.md) · **Source:** Classic ML foundations

---

### Confusion Matrix and Accuracy

**What:** A confusion matrix cross-tabulates true labels against predicted labels into true positives ($\mathrm{TP}$), false positives ($\mathrm{FP}$), false negatives ($\mathrm{FN}$), and true negatives ($\mathrm{TN}$). Accuracy measures the fraction of correct predictions overall, whereas balanced accuracy and Matthews Correlation Coefficient (MCC) remain informative under class skew.

**Why/When:** Foundation for all thresholded classification diagnostics, error-type slicing (cost of $\mathrm{FP}$ vs $\mathrm{FN}$), and multiclass confusion pattern inspection (e.g., which class pairs a classifier confuses).

**Key eq:** $\mathrm{Acc} = \frac{\mathrm{TP}+\mathrm{TN}}{N}$, $\mathrm{BalAcc} = \frac{1}{2}\left(\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}} + \frac{\mathrm{TN}}{\mathrm{TN}+\mathrm{FP}}\right)$, and:

$$\mathrm{MCC} = \frac{\mathrm{TP}\cdot\mathrm{TN} - \mathrm{FP}\cdot\mathrm{FN}}{\sqrt{(\mathrm{TP}+\mathrm{FP})(\mathrm{TP}+\mathrm{FN})(\mathrm{TN}+\mathrm{FP})(\mathrm{TN}+\mathrm{FN})}}$$

**Example:**

```python
import numpy as np
y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
p = np.array([1, 1, 0, 1, 0, 0, 0, 0, 0, 0])
tp, fn = int(((y==1)&(p==1)).sum()), int(((y==1)&(p==0)).sum())
fp, tn = int(((y==0)&(p==1)).sum()), int(((y==0)&(p==0)).sum())
acc = (tp + tn) / len(y)
bal_acc = 0.5 * (tp / (tp + fn) + tn / (tn + fp))
mcc = (tp * tn - fp * fn) / np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
print(f"cm=[[TN={tn},FP={fp}],[FN={fn},TP={tp}]]")  # cm=[[TN=6,FP=1],[FN=1,TP=2]]
print(round(acc, 4), round(bal_acc, 4), round(float(mcc), 4))  # 0.8 0.7619 0.5238
```

**Gotchas & Edge Cases:**

- **Confusion matrix layout convention differs:** Scikit-learn's `confusion_matrix(y_true, y_pred)` places **true labels on rows** and **predicted labels on columns**, with class `0` first (`[[TN, FP], [FN, TP]]`). Textbooks and some dashboards put predicted on rows or class `1` first — always verify axes before reading `FP` vs `FN`.
- **Silent argument reversal `(y_pred, y_true)`:** Swapping the arguments transposes the matrix, silently swapping `FP` and `FN` (and swapping precision with recall!) while leaving accuracy and MCC unchanged.
- **Accuracy paradox:** At 0.5% positive rate, predicting all negatives scores `99.5%` accuracy with zero recall. Always pair accuracy with a majority-class baseline, balanced accuracy, or MCC.
- **Zero denominator in MCC:** If a model predicts only one class (e.g., $\mathrm{TP}+\mathrm{FP}=0$) or the ground truth is single-class, the denominator is 0. Scikit-learn's `matthews_corrcoef` returns `0.0` (treating the undefined correlation as uninformative), whereas raw NumPy yields `nan`.
- **Balanced accuracy ignores precision:** Predicting 100 positives to catch 10 true positives with 1,000 negatives yields `TPR=1.0, TNR=0.91`, so `BalAcc=0.955` even though precision is `10%`. Check MCC or precision alongside it.
- **Missing class shrinks matrix shape:** `confusion_matrix([0, 0], [0, 0])` returns a `(1, 1)` array instead of `(2, 2)`, crashing `cm.ravel()` unpacking (`tn, fp, fn, tp = cm.ravel()`). Always pass `labels=[0, 1]` (or the full class list) explicitly.
- **MCC requires all four cells:** Unlike F1, MCC uses $\mathrm{TN}$ symmetrically and ranges in $[-1, 1]$ (`0` = random, `-1` = perfectly inverted), making it invariant to swapping the positive/negative label definition.
- **Threshold dependence:** Every confusion-matrix entry changes when the decision threshold changes; comparing two models at fixed `0.5` conflates ranking quality with calibration/prior bias.

**See:** [Precision, Recall, and F1](#precision-recall-and-f1) · [Class Imbalance](ml_fundamentals.md#class-imbalance) · [Threshold Selection and Cost Matrices](#threshold-selection-and-cost-matrices) · **Learn more:** [Confusion matrix](https://en.wikipedia.org/wiki/Confusion_matrix) · [scikit-learn Model Evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)

---

### Precision, Recall, and F1

**What:** Precision measures the fraction of predicted positives that are truly positive (purity); recall (sensitivity, TPR) measures the fraction of true positives detected (coverage). The $F_\beta$ score takes their weighted harmonic mean, with $F_1$ weighting both equally and $F_\beta$ ($\beta \gt 1$) favoring recall.

**Why/When:** Default summary metrics for imbalanced detection, information retrieval, and NER/extraction tasks where true negatives are massive or undefined. Multiclass averaging (macro vs micro vs weighted) decides whether rare classes matter equally with frequent ones.

**Key eq:** $P = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}}$, $R = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}}$, and:

$$F_\beta = (1 + \beta^2)\frac{P \cdot R}{\beta^2 P + R}, \qquad F_1 = \frac{2 P R}{P + R} = \frac{2\mathrm{TP}}{2\mathrm{TP}+\mathrm{FP}+\mathrm{FN}}$$

**Example:**

```python
import numpy as np
tp, fp, fn = np.array([88, 6]), np.array([4, 2]), np.array([2, 4])
prec, rec = tp / (tp + fp), tp / (tp + fn)
f1_c = 2 * prec * rec / (prec + rec)
macro = f1_c.mean()
micro = 2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum())
weighted = (f1_c * (tp + fn)).sum() / (tp + fn).sum()
print("per-class:", [round(float(v), 4) for v in f1_c])  # [0.967, 0.6667]
print("mac/mic/wtd:", round(float(macro), 4), round(float(micro), 4), round(float(weighted), 4))  # 0.8168 0.94 0.937
```

**Gotchas & Edge Cases:**

- **Macro vs micro vs weighted F1:** In single-label multiclass classification, `f1_score(average="micro")` **equals overall accuracy** (`0.94` above) because every error creates one `FP` and one `FN`. `weighted` is also dominated by the 90-sample majority class (`0.937`); only `macro` (`0.8168`) weights rare classes equally.
- **Harmonic mean ≠ arithmetic mean:** Precision `1.0` and recall `0.01` give arithmetic mean `0.505` but $F_1 = 0.0198$. The harmonic mean aggressively punishes extreme imbalance between $P$ and $R$.
- **Zero-division handling (`zero_division`):** When a model predicts zero positives ($\mathrm{TP}+\mathrm{FP}=0$) or a fold has no positives ($\mathrm{TP}+\mathrm{FN}=0$), `precision_score`/`f1_score` default to `zero_division="warn"` returning `0.0` — silently dragging down macro F1 on absent classes. Explicitly set `zero_division=np.nan` when aggregating slices.
- **F1 ignores true negatives and label costs:** Doubling $\mathrm{TN}$ leaves F1 unchanged, and F1 treats $\mathrm{FP}$ and $\mathrm{FN}$ symmetrically through $\mathrm{FP}+\mathrm{FN}$ in the denominator, rarely matching actual business error costs. Use cost matrices when $\mathrm{FN}$ costs differ sharply from $\mathrm{FP}$ costs.
- **Binary default `pos_label=1`:** With string labels (`"spam"`/`"ham"`) or `{0, 2}`-style targets (unlike `{-1, 1}`, where `1` exists), forgetting `pos_label` raises in `average="binary"`. Verify which class is positive so you do not accidentally report majority-class F1 (`0.967` vs `0.6667` above!).
- **F1 is non-additive across batches:** Averaging batch F1 scores does not equal global dataset F1 (especially for small batches with zero positives). Accumulate `TP`, `FP`, `FN` counts globally and compute F1 once.
- **Optimal F1 threshold is NOT `0.5`:** Under class imbalance, maximizing expected $F_1$ sets the probability threshold at $\tau^{\ast} = F_1^{\ast}/2$ (strictly below `0.5` whenever $F_1^{\ast} \lt 1$!). Tuning threshold on CV boosts F1 legitimately only if validated on a separate split.
- **Non-proper scoring rule:** Optimizing directly for F1 gives no incentive for calibrated probabilities — any strictly monotone transform of scores can achieve the same maximum F1.

**See:** [Confusion Matrix and Accuracy](#confusion-matrix-and-accuracy) · [PR-AUC and Average Precision](#pr-auc-and-average-precision) · [Threshold Selection and Cost Matrices](#threshold-selection-and-cost-matrices) · **Learn more:** [Precision and recall](https://en.wikipedia.org/wiki/Precision_and_recall) · [F-score](https://en.wikipedia.org/wiki/F-score)

---

### ROC-AUC

**What:** The Receiver Operating Characteristic (ROC) curve plots True Positive Rate (TPR) against False Positive Rate (FPR) across every decision threshold. ROC-AUC is the area under that curve, equivalently the probability that a randomly drawn positive receives a strictly higher score than a randomly drawn negative (with ties weighted `0.5`).

**Why/When:** Threshold-free, prevalence-invariant ranking metric for binary classifiers when both classes are meaningful and you want to compare score ordering across models before picking an operating threshold.

**Key eq:** $\mathrm{TPR} = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}}$, $\mathrm{FPR} = \frac{\mathrm{FP}}{\mathrm{TN}+\mathrm{FP}}$, and (Mann-Whitney $U$ equivalence):

$$\mathrm{ROC\text{-}AUC} = \int_0^1 \mathrm{TPR}(\mathrm{FPR})\,d\mathrm{FPR} = P(s(X^+) \gt s(X^-)) + \frac{1}{2}P(s(X^+) = s(X^-))$$

**Example:**

```python
import numpy as np
y = np.array([0, 0, 1, 1])
s = np.array([0.1, 0.4, 0.45, 0.8])
def roc_auc(yt, sc):
    d = sc[yt == 1][:, None] - sc[yt == 0][None, :]
    return float(((d > 0) + 0.5 * (d == 0)).mean())
print("prob auc:", roc_auc(y, s))  # 1.0
print("hard@0.5:", roc_auc(y, (s >= 0.5).astype(float)))  # 0.75
print("(TPR+TNR)/2:", 0.5 * (0.5 + 1.0))  # 0.75
```

**Gotchas & Edge Cases:**

- **Passing hard `0/1` labels to `roc_auc_score`:** `roc_auc_score(y_true, y_pred)` does **not** error on binary integers — it silently builds a 2-segment curve returning balanced accuracy `(TPR + TNR) / 2` (`0.75` vs true `1.0` above!). Always pass `predict_proba(X)[:, 1]` or `decision_function(X)`.
- **Prevalence invariance hides false-positive floods:** Because FPR divides by all negatives, 1,000 false positives out of 100,000 negatives yields `FPR = 0.01` (great-looking ROC!) even when there are only 100 true positives (precision `< 9.1%`). Pair ROC-AUC with PR-AUC on imbalanced data.
- **Invariant to calibration and monotonic shifts:** Multiplying probabilities by `0.01`, applying `exp`, or shifting logits leaves ROC-AUC identical. A model with `0.95` AUC can output completely miscalibrated probabilities (e.g., all in `[0.01, 0.02]`), breaking log loss and threshold `0.5`.
- **Single-class slice crashes:** `roc_auc_score` raises `ValueError` if `y_true` contains only zeros or only ones (common in small CV folds or daily monitoring slices). Guard with `len(np.unique(y)) == 2`.
- **AUC `0.0` means perfectly inverted, `0.5` means random:** An AUC of `0.05` carries strong signal — check whether `predict_proba[:, 0]` (negative class column) was accidentally passed instead of `[:, 1]`!
- **Ties and discrete scores:** Constant predictions give `0.5`; heavy quantization (rounded scores) creates diagonal segments and depresses sensitivity to ranking differences. Note the Mann-Whitney formula assigns `0.5` to ties.
- **Multiclass requires `multi_class` and full simplex:** Scikit-learn requires `multi_class="ovr"` or `"ovo"` and probability rows summing to `1.0` (unnormalized scores raise!). Note `ovr` vs `ovo` with `average="macro"` behave differently under imbalance (`ovo` is prevalence-insensitive).
- **Partial AUC matters for high-precision regimes:** Two models with identical full AUC (`0.92`) can diverge dramatically at `FPR <= 0.01` (e.g., fraud blocking or medical screening). Inspect the left edge of the ROC curve or pass `max_fpr=` to `roc_auc_score`.

**See:** [PR-AUC and Average Precision](#pr-auc-and-average-precision) · [Calibration, Brier Score, and ECE](#calibration-brier-score-and-ece) · [Class Imbalance](ml_fundamentals.md#class-imbalance) · **Learn more:** [Receiver operating characteristic](https://en.wikipedia.org/wiki/Receiver_operating_characteristic) · [scikit-learn Model Evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)

---

### PR-AUC and Average Precision

**What:** The Precision-Recall (PR) curve plots precision against recall as the decision threshold varies from high to low. Average Precision (AP) summarizes it as the recall-weighted mean of precisions at each positive's rank, avoiding the optimistic linear interpolation of trapezoidal PR-AUC.

**Why/When:** Primary ranking metric for heavily imbalanced problems (fraud, anomaly detection, retrieval, rare clinical events) because precision explicitly exposes false positives against true positives rather than diluting them by huge negative counts.

**Key eq:** Ordered by descending score $s_{(1)} \ge \cdots \ge s_{(N)}$, with cumulative precision $P_k$ and recall $R_k$ at rank $k$ (baseline random AP equals positive prevalence $\pi = P(y=1)$):

$$\mathrm{AP} = \sum_{k=1}^{N} (R_k - R_{k-1})\,P_k = \frac{1}{N^+}\sum_{k: y_{(k)}=1} P_k$$

**Example:**

```python
import numpy as np
y = np.array([1, 0, 1, 0, 0])
s = np.array([0.9, 0.8, 0.4, 0.3, 0.1])
yt = y[np.argsort(-s)]
k = np.arange(1, len(yt) + 1)
prec, rec = np.cumsum(yt) / k, np.cumsum(yt) / yt.sum()
ap = float((prec * yt).sum() / yt.sum())
trap = float(np.trapezoid(np.r_[1.0, prec], np.r_[0.0, rec]))
print("prec:", [round(float(v), 4) for v in prec])  # [1.0, 0.5, 0.6667, 0.5, 0.4]
print("AP:", round(ap, 4), "trapz:", round(trap, 4))  # 0.8333 0.7917
```

**Gotchas & Edge Cases:**

- **`average_precision_score` ≠ trapezoidal PR-AUC:** linear interpolation in PR space is not an achievable curve and can over- or under-state the area (here `0.7917` vs AP `0.8333`). `average_precision_score` uses step-function integration; prefer it over `auc(recall, precision)`.
- **Random baseline depends on prevalence:** A random classifier scores `0.5` on ROC-AUC regardless of skew, but scores $\pi$ (e.g., `0.005` at 0.5% prevalence) on AP/PR-AUC. Never compare raw AP values across datasets with different positive rates!
- **Ties distort naive `argsort`:** Using `np.argsort(-s)` without grouping tied scores gives arbitrary ordering inside ties (rewarding lucky row order). `average_precision_score` merges tied thresholds properly into a single step.
- **Sawtooth curve is not monotone:** Unlike ROC curves, precision can rise *and* fall as threshold drops (a positive following a negative pulls precision back up from `0.5` to `0.6667` above). Precision at recall `0` is undefined and conventionally anchored at `1.0`.
- **Zero positives in a batch/fold:** If `y_true.sum() == 0`, AP is undefined (`0/0`); `average_precision_score` returns `0.0` with a warning, which silently drags down macro/fold averages.
- **High sensitivity to top-ranked false positives:** One high-scoring negative at rank 1 drops precision at $k=1$ from `1.0` to `0.0` and heavily hurts AP, whereas it barely dents ROC-AUC. Good for alerting — noisy when $N^+$ is tiny!
- **Non-linear interpolation pitfall for `recall[0]`:** `precision_recall_curve` returns recall in **decreasing** order (`recall[-1] == 0`), so calling `np.trapezoid(precision, recall)` without reversing gives a negative area!
- **Ranking only — ignores calibration:** Like ROC-AUC, AP is invariant to strictly monotone score transforms. Still calibrate probabilities before computing expected value or choosing thresholds analytically.

**See:** [ROC-AUC](#roc-auc) · [Precision, Recall, and F1](#precision-recall-and-f1) · [Class Imbalance](ml_fundamentals.md#class-imbalance) · **Learn more:** [Precision and recall](https://en.wikipedia.org/wiki/Precision_and_recall) · [scikit-learn Model Evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)

---

### Calibration, Brier Score, and ECE

**What:** A classifier is calibrated if predictions of probability $p$ actually occur with empirical frequency $p$ ($P(Y=1 \mid \hat p = p) = p$). Brier score measures mean squared probability error (combining calibration and sharpness), while Expected Calibration Error (ECE) averages the absolute gap between confidence and accuracy across probability bins.

**Why/When:** Crucial whenever predicted probabilities feed downstream math — expected profit/loss decisions, medical risk scores, bidding/CTR systems, ensembling, or temperature scaling ([Temperature Scaling and Stochastic Sampling](../04_llm_training/decoding.md#temperature-scaling-and-stochastic-sampling), [Model-Level Hallucination Detection](../04_llm_training/hallucination_safety.md#model-level-hallucination-detection), and [Calibration, Perplexity, and Distribution Metrics](../09_evaluation/gen_retrieval_metrics.md#calibration-perplexity-and-distribution-metrics)).

**Key eq:** $\mathrm{BS} = \frac{1}{N}\sum_{i=1}^N (\hat p_i - y_i)^2$ (Murphy decomposition: $\mathrm{BS} = \mathrm{REL} - \mathrm{RES} + \mathrm{UNC}$), and for bins $B_1,\dots,B_M$:

$$\mathrm{ECE} = \sum_{m=1}^{M} \frac{\lvert B_m \rvert}{N}\,\left\lvert \mathrm{acc}(B_m) - \mathrm{conf}(B_m) \right\rvert$$

**Example:**

```python
import numpy as np
y = np.array([0, 0, 1, 0, 1, 1, 0, 1])
p = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
brier = float(np.mean((p - y) ** 2))
bins = np.linspace(0.0, 1.0, 3)
ece = 0.0
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
    if m.any():
        ece += m.mean() * abs(y[m].mean() - p[m].mean())
print("brier:", round(brier, 4), "ece(2-bin):", round(float(ece), 4))  # 0.2 0.0
```

**Gotchas & Edge Cases:**

- **Coarse bins mask severe miscalibration:** Above, Brier score is `0.2` (almost as bad as predicting `0.5` everywhere, which gives `0.25`!), yet 2-bin ECE is **exactly `0.0`** because under- and over-confident errors cancel inside each bin! Always inspect reliability diagrams and vary bin count / use equal-mass (`strategy="quantile"`) bins.
- **ECE is NOT a proper scoring rule:** Always predicting the constant base rate $\bar y$ achieves `ECE = 0.0` (zero reliability error) with terrible resolution/ranking. Never optimize ECE alone — pair it with Brier score or log loss (both strictly proper!).
- **ECE is biased by bin count and sample size:** Empty or sparse bins have high sampling noise; because $\lvert \cdot \rvert$ is convex, finite-sample noise biases ECE **upward** (even a perfectly calibrated model has positive expected ECE). Report debiased/adaptive ECE or plot reliability diagrams with bin counts.
- **Platt scaling vs isotonic regression:** Platt scaling (1D logistic regression on logits) is low-variance and preserves smoothness, ideal for small calibration sets ($N \lesssim 1000$) and sigmoid-shaped distortion (e.g., SVMs; Naive Bayes pushes probabilities to extremes, which sigmoid scaling handles poorly). Isotonic regression is nonparametric and flexible, but overfits severely on small $N$ and creates flat step ties that can hurt log loss.
- **Calibrator leakage:** Fitting Platt/isotonic calibration on the *same* training residuals as the base model teaches the calibrator to trust overconfident training scores. Always calibrate on held-out validation or out-of-fold predictions (`CalibratedClassifierCV`).
- **Base-rate / prior shift breaks calibration:** Even a perfectly calibrated model becomes miscalibrated when deployment prevalence drifts from training prevalence (or after `class_weight="balanced"`). Reapply Bayes log-odds adjustment or recalibrate on recent target-prior data.
- **Multiclass Brier definition ambiguity:** Some libraries sum squared error over all $C$ classes ($\in [0, 2]$; original Brier definition), while others average over $C$ classes ($\in [0, 1]$). Check whether a binary score equals `2x` scikit-learn's `brier_score_loss` (scikit-learn ≥1.7 added multiclass support with `scale_by_half`; binary default scores the positive class in `[0, 1]`).
- **Class-wise vs top-label ECE:** Standard multiclass ECE checks only $\max_c \hat p_c$, ignoring calibration on non-argmax classes. For cost-sensitive routing or top-$k$ retrieval, evaluate per-class reliability diagrams.

**See:** [Log Loss and Multi-Class Scoring](#log-loss-and-multi-class-scoring) · [Label Smoothing and Mixup](../02_deep_learning/regularization_norm.md#label-smoothing-and-mixup) · [Class Imbalance](ml_fundamentals.md#class-imbalance) · [Threshold Selection and Cost Matrices](#threshold-selection-and-cost-matrices) · **Learn more:** [Brier score](https://en.wikipedia.org/wiki/Brier_score) · [scikit-learn Calibration](https://scikit-learn.org/stable/modules/calibration.html)

---

### Log Loss and Multi-Class Scoring

**What:** Log loss (binary or categorical negative log-likelihood) scores predicted probabilities via the negative log probability assigned to the true class, penalizing confident wrong predictions severely. As a strictly proper scoring rule, its expected value is uniquely minimized by the true conditional probability distribution.

**Why/When:** Canonical training objective and validation metric for logistic/softmax regression, GBDTs, and probabilistic ensembles when calibrated probabilities matter. See [Cross-Entropy](../00_math/information_theory.md#cross-entropy) for the information-theoretic derivation and connection to KL divergence.

**Key eq:** See [Cross-Entropy](../00_math/information_theory.md#cross-entropy). With clipping $\tilde p = \mathrm{clip}(p, \varepsilon, 1 - \varepsilon)$ (and $\log$ = natural log, nats):

$$\mathcal{L}_{\mathrm{log}} = -\frac{1}{N}\sum_{i=1}^{N}\sum_{c=1}^{C} y_{ic}\,\log\tilde p_{ic}$$

**Example:**

```python
import numpy as np
def log_loss(y, p, eps=1e-15):
    pc = np.clip(p, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))
y = np.array([1, 0, 1])
print("good:", round(log_loss(y, np.array([0.9, 0.1, 0.8])), 4))  # 0.1446
print("wrong@eps15:", round(log_loss(np.array([1]), np.array([0.0])), 4))  # 34.5388
print("wrong@eps7: ", round(log_loss(np.array([1]), np.array([0.0]), eps=1e-7), 4))  # 16.1181
```

**Gotchas & Edge Cases:**

- **Silent `eps` clipping changes sklearn results dramatically:** Older scikit-learn defaulted to `eps=1e-15` (so one `p=0.0` error on `y=1` contributes `-log(1e-15) = 34.5388`!). Scikit-learn ≥1.5 removed the `eps` parameter and clips to machine precision of `y_pred.dtype` (`~2.22e-16` for float64, `~1.19e-7` for float32 — yielding `36.04` vs `15.94` for the exact same wrong prediction!). Always cast probabilities consistently before comparing log loss.
- **Passing hard `0/1` predictions explodes log loss:** One wrong hard prediction adds `~36.04` in float64 (sklearn ≥1.5) or `inf` without clipping, making log loss meaningless compared to accuracy. Always pass probabilities.
- **Unnormalized rows in multiclass:** Passing raw logits (negative or not summing to 1) or independent binary sigmoids breaks categorical log loss — older sklearn silently renormalized rows to sum to `1` while newer versions raise or distort loss. Prefer fused `log_softmax` on logits (`BCEWithLogitsLoss`/`CrossEntropyLoss` in PyTorch) to avoid `log(0)` underflow.
- **Missing class in `y_true` crashes `log_loss`:** If a fold contains only classes `[0, 2]` while `y_pred` has 3 columns, `log_loss` raises `ValueError: y_true and y_pred contain different number of classes` unless you pass `labels=[0, 1, 2]`.
- **Single extreme outlier dominates log loss:** One mislabeled training/val point where the model outputs `p=0.9999` adds `9.21` nats — outweighing hundreds of normal samples. Inspect worst-loss rows for label noise before tuning regularization or temperature!
- **Base-rate dummy baseline is entropy $H(\pi)$, not `0.693`:** `log(2) = 0.6931` is the baseline only at 50/50 balance. At 1% prevalence, predicting `0.01` everywhere gives `0.0560` nats; a model scoring `0.10` log loss is **worse than constant**!
- **Natural log (nats) vs log2 (bits):** `sklearn.metrics.log_loss`, PyTorch, and XGBoost use $\ln$ (nats); information-theory benchmarks sometimes use $\log_2$ (bits). Multiply nats by $1/\ln 2 \approx 1.4427$ to convert.
- **Label smoothing raises minimum achievable log loss:** Smoothing targets to $1 - \alpha$ intentionally prevents outputting sharp `1.0` probabilities, raising validation log loss slightly even when accuracy or calibration improves.

**See:** [Cross-Entropy](../00_math/information_theory.md#cross-entropy) · [Calibration, Brier Score, and ECE](#calibration-brier-score-and-ece) · [Log-Space Arithmetic and Log-Sum-Exp](../00_math/calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) · [Logistic Regression](linear_models.md#logistic-regression) · **Learn more:** [scikit-learn Model Evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html) · [scikit-learn Calibration](https://scikit-learn.org/stable/modules/calibration.html)

---

### Regression Metrics

**What:** Regression metrics quantify continuous residual errors $e_i = y_i - \hat y_i$. MAE measures median-optimal $L_1$ error in target units; RMSE penalizes large outliers quadratically (mean-optimal); $R^2$ compares squared error to a constant-mean baseline; percentage errors (MAPE, WAPE) express relative magnitude.

**Why/When:** Choose the metric matching your decision loss and target scale: MAE for robust median forecasts, RMSE for Gaussian/variance-sensitive costs, $R^2$ for variance explained relative to baseline, and WAPE/Pinball loss for demand forecasting or skewed revenue.

**Key eq:** $\mathrm{MAE} = \frac{1}{N}\sum \lvert e_i \rvert$, $\mathrm{RMSE} = \sqrt{\frac{1}{N}\sum e_i^2}$, $\mathrm{WAPE} = \frac{\sum \lvert e_i \rvert}{\sum \lvert y_i \rvert}$, and:

$$R^2(y, \hat y) = 1 - \frac{\sum_{i=1}^{N} (y_i - \hat y_i)^2}{\sum_{i=1}^{N} (y_i - \bar y)^2}$$

**Example:**

```python
import numpy as np
yt = np.array([10.0, 0.0, 20.0, 30.0])
yp = np.array([12.0, 1.0, 18.0, 33.0])
err = yt - yp
mae, rmse = float(np.abs(err).mean()), float(np.sqrt((err ** 2).mean()))
r2 = float(1.0 - (err ** 2).sum() / ((yt - yt.mean()) ** 2).sum())
r2_bad = float(1.0 - (err ** 2).sum() / ((yp - yp.mean()) ** 2).sum())
wape = float(np.abs(err).sum() / np.abs(yt).sum())
print("MAE/RMSE/WAPE:", round(mae, 4), round(rmse, 4), round(wape, 4))  # 2.0 2.1213 0.1333
print("R2(t,p)/R2(p,t):", round(r2, 4), round(r2_bad, 4))  # 0.964 0.9663
```

**Gotchas & Edge Cases:**

- **`r2_score` is asymmetric & can be negative:** Swapping `(y_true, y_pred)` changes the denominator from $\mathrm{Var}(y)$ to $\mathrm{Var}(\hat y)$ (`0.964` vs `0.9663` above; can diverge wildly for biased predictors!). On test sets, $R^2$ is **not** bounded below by `0` — a model worse than predicting $\bar y_{\mathrm{test}}$ gets negative $R^2$ (and equals Pearson $r^2$ *only* for unregularized OLS with intercept on the training set!).
- **`MAPE` explodes at `y = 0` and penalizes over-prediction asymmetrically:** Predicting `1.0` when true `y = 0.0` divides by `0` (scikit-learn returns `~1e15` using `eps`!). Predicting `20` for `10` gives `100%` error, while predicting `10` for `20` gives `50%` error — biasing MAPE-tuned models to **under-predict**! Use WAPE, sMAPE, or MAE on zero-inflated targets.
- **Predicting the mean vs median:** Minimizing MSE/RMSE drives predictions toward the conditional mean $\mathbb{E}[Y \mid X]$; minimizing MAE drives toward the conditional median. On right-skewed targets (revenue, latency), using MAE loss produces systematically *lower* sums than true total revenue!
- **RMSE $\ge$ MAE always (Cauchy-Schwarz):** Equality holds only when all $\lvert e_i \rvert$ are identical. A large `RMSE / MAE` ratio ($\gg \sqrt{\pi/2} \approx 1.25$ for Gaussian errors) signals heavy-tailed outliers.
- **Log-target back-transformation bias:** Fitting RMSE on $z = \log(1 + y)$ and reporting $\hat y = e^{\hat z} - 1$ gives the conditional **median**, not mean! By Jensen's inequality, $\mathbb{E}[e^Z] \approx e^{\mu_Z + \sigma_Z^2 / 2}$ (Duan smearing corrects this for homoscedastic, non-Gaussian residuals; heteroscedastic errors need a variance model).
- **Adding junk features never hurts train $R^2$:** Raw $R^2$ increases monotonically with features in OLS; use adjusted $R^2 = 1 - (1-R^2)\frac{N-1}{N-p-1}$ or CV $R^2$ instead.
- **Unit & scale sensitivity of $R^2$:** A terrible model on a huge target range (e.g., housing prices spanning `$100k–$10M`) can achieve `R^2 = 0.90` while still missing typical houses by `$200k`. Always report MAE/RMSE in original units alongside $R^2$.
- **Deprecated `squared=False` in scikit-learn:** Older code used `mean_squared_error(..., squared=False)` for RMSE; scikit-learn ≥1.4 added `root_mean_squared_error` and ≥1.6 removed `squared=`.

**See:** [Ordinary Least Squares](linear_models.md#ordinary-least-squares) · [Robust Regression](linear_models.md#robust-regression) · [Jensens Inequality and Concentration Bounds](../00_math/probability_stats.md#jensens-inequality-and-concentration-bounds) · **Learn more:** [scikit-learn Model Evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)

---

### Threshold Selection and Cost Matrices

**What:** Converting calibrated probabilities $\hat p(y=1 \mid x)$ into discrete actions requires a decision threshold $\tau$ chosen to minimize expected cost (or maximize expected utility) under a domain cost matrix specifying penalties $C_{\mathrm{FP}}$ and $C_{\mathrm{FN}}$ (and rewards $R_{\mathrm{TP}}, R_{\mathrm{TN}}$).

**Why/When:** Bridges ML modeling and real business/safety decisions (fraud blocking, alert paging, medical triage, content moderation). The default `predict()` threshold of `0.5` is optimal only when false positives and false negatives carry identical costs and probabilities are calibrated.

**Key eq:** With zero correct-decision cost ($C_{\mathrm{TP}} = C_{\mathrm{TN}} = 0$), Bayes-optimal prediction selects $y=1$ whenever $p \cdot C_{\mathrm{FN}} \ge (1 - p) \cdot C_{\mathrm{FP}}$:

$$\tau^{\ast} = \frac{C_{\mathrm{FP}}}{C_{\mathrm{FP}} + C_{\mathrm{FN}}} \quad \left(\text{general: } \tau^{\ast} = \frac{C_{\mathrm{FP}} - C_{\mathrm{TN}}}{(C_{\mathrm{FP}} - C_{\mathrm{TN}}) + (C_{\mathrm{FN}} - C_{\mathrm{TP}})}\right)$$

**Example:**

```python
import numpy as np
c_fp, c_fn = 1.0, 9.0
tau_star = c_fp / (c_fp + c_fn)
y = np.array([0, 0, 0, 0, 1, 1])
p = np.array([0.05, 0.15, 0.30, 0.55, 0.25, 0.80])
for tau in (0.5, tau_star):
    yh = (p >= tau).astype(int)
    cost = c_fp * ((yh==1)&(y==0)).sum() + c_fn * ((yh==0)&(y==1)).sum()
    f1 = 2 * ((yh==1)&(y==1)).sum() / (yh.sum() + y.sum())
    print(f"tau={tau:.2f} cost={cost:.1f} f1={round(float(f1), 4)}")  # 0.50: cost=10.0 f1=0.5; 0.10: cost=3.0 f1=0.5714
```

**Gotchas & Edge Cases:**

- **Analytical $\tau^{\ast}$ fails on uncalibrated scores:** Plugging $C_{\mathrm{FP}}/(C_{\mathrm{FP}}+C_{\mathrm{FN}})$ into raw SVM margins, Naive Bayes outputs, or `class_weight="balanced"` probabilities produces the wrong operating point. Calibrate probabilities to the **true** deployment prior first, or optimize $\tau$ empirically directly on expected validation cost.
- **Overfitting $\tau$ to validation set:** Grid-searching 1,000 thresholds to maximize F1 on a small validation set picks a noisy local spike. Report performance using nested/out-of-fold threshold tuning (pick $\tau$ on train/inner-val, evaluate on held-out test).
- **Instance-dependent costs invalidate a single $\tau$:** In fraud or credit underwriting, a `$50,000` transaction has a totally different $C_{\mathrm{FN}}$ than a `$5` transaction. Use per-row expected-value decisioning $\hat p_i \cdot \mathrm{loss}_i \gt C_{\mathrm{fric}, i}$ rather than one global threshold!
- **Capacity constraints beat fixed thresholds:** If a human review team can inspect at most 100 alerts/day, a fixed threshold drifts wildly in queue volume under score shift. Rank daily items and take top-$K$ (or adjust $\tau$ dynamically on rolling quantiles).
- **Reject option / abstention region:** When both errors are expensive and human review is cheap ($C_{\mathrm{abstain}} \lt \min(C_{\mathrm{FP}}, C_{\mathrm{FN}})$), replace a single threshold with an abstention band $[\tau_{\mathrm{low}}, \tau_{\mathrm{high}}]$ where uncertain cases route to humans.
- **Thresholding `class_weight` double-counts cost:** Changing `class_weight` during training *already* moves the effective `0.5` boundary toward minority recall. Using $\tau^{\ast} = C_{\mathrm{FP}}/(C_{\mathrm{FP}}+C_{\mathrm{FN}})$ on top of weighted probabilities double-penalizes false negatives!
- **Non-binary tie and boundary convention:** `p >= tau` vs `p > tau` matters for discrete tree leaves producing identical probabilities (e.g., `0.10` exactly). Document the inequality consistently between offline eval and serving code.
- **Multiclass Bayes decision rule:** Picking `argmax p` minimizes 0-1 error only. Under an asymmetric $C \times C$ cost matrix $\mathbf{C}$ (where $C_{a, y}$ is cost of action $a$ given truth $y$), choose $\arg\min_a \sum_y C_{a,y}\,\hat p(y \mid x)$, **not** `argmax` over probabilities.

**See:** [Calibration, Brier Score, and ECE](#calibration-brier-score-and-ece) · [Confusion Matrix and Accuracy](#confusion-matrix-and-accuracy) · [Class Imbalance](ml_fundamentals.md#class-imbalance) · [Precision, Recall, and F1](#precision-recall-and-f1) · **Learn more:** [scikit-learn Model Evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html) · [scikit-learn Calibration](https://scikit-learn.org/stable/modules/calibration.html)
