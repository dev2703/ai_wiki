# Classic Machine Learning (`01_classic_ml/`)

> Scope: Tabular and classical ML fundamentals, evaluation metrics, linear models, trees/ensembles, SVMs/kernels, instance-based & Naive Bayes methods, clustering/GMMs, and dimensionality reduction — with deep leakage, API, and numerical gotchas. · **Prereqs:** [00_math/README.md](../00_math/README.md) · **Style Guide:** [STYLE.md](../STYLE.md)

## How These Topics Connect

```mermaid
flowchart LR
    MATH["00_math/<br/>LA, Calc, Prob, Info Theory"]
    FUND["ml_fundamentals.md<br/>Splits, CV, Leakage, Scaling"]
    MET["metrics.md<br/>ROC/PR-AUC, Calibration, Cost"]
    LIN["linear_models.md<br/>OLS, Ridge/Lasso, LogReg, GLM"]
    TREE["trees_ensembles.md<br/>CART, RF, GBDT, SHAP"]
    SVM["svm_kernels.md<br/>Margins, Dual, RBF, KRR"]
    INST["instance_bayes.md<br/>kNN, Distances, NB, KDE"]
    CLST["clustering_mixtures.md<br/>k-Means, GMM/EM, DBSCAN"]
    DIM["dim_reduction.md<br/>PCA, LDA, t-SNE, UMAP, JL"]

    MATH -->|"Normal eq, SVD, convexity"| LIN
    MATH -->|"Bayes, PDF/KDE, entropy"| INST
    MATH -->|"Eigen/SVD, projections"| DIM
    MATH -->|"EM, covariance, Jensen"| CLST
    FUND -->|"Leak-free eval & scaling"| MET
    FUND -->|"L1/L2, encoding"| LIN
    FUND -->|"Imbalance, CV"| TREE
    LIN -->|"Hinge loss & kernelized ridge"| SVM
    INST -->|"Distances & curse of dim"| CLST
    INST -->|"Distances & neighborhoods"| DIM
    DIM -->|"Low-dim inputs"| INST
    DIM -->|"Preprocessing"| CLST
```

## Module Index & Locked Anchors

### [ml_fundamentals.md](ml_fundamentals.md)
[Bias-Variance and Model Complexity](ml_fundamentals.md#bias-variance-and-model-complexity) · [Overfitting, Underfitting, and Capacity](ml_fundamentals.md#overfitting-underfitting-and-capacity) · [Train, Validation, and Test Splits](ml_fundamentals.md#train-validation-and-test-splits) · [Cross-Validation Strategies](ml_fundamentals.md#cross-validation-strategies) · [Regularization and L1 vs L2](ml_fundamentals.md#regularization-and-l1-vs-l2) · [Data Leakage](ml_fundamentals.md#data-leakage) · [Feature Scaling and Encoding](ml_fundamentals.md#feature-scaling-and-encoding) · [Class Imbalance](ml_fundamentals.md#class-imbalance)

### [metrics.md](metrics.md)
[Confusion Matrix and Accuracy](metrics.md#confusion-matrix-and-accuracy) · [Precision, Recall, and F1](metrics.md#precision-recall-and-f1) · [ROC-AUC](metrics.md#roc-auc) · [PR-AUC and Average Precision](metrics.md#pr-auc-and-average-precision) · [Calibration, Brier Score, and ECE](metrics.md#calibration-brier-score-and-ece) · [Log Loss and Multi-Class Scoring](metrics.md#log-loss-and-multi-class-scoring) · [Regression Metrics](metrics.md#regression-metrics) · [Threshold Selection and Cost Matrices](metrics.md#threshold-selection-and-cost-matrices)

### [linear_models.md](linear_models.md)
[Ordinary Least Squares](linear_models.md#ordinary-least-squares) · [Ridge Regression](linear_models.md#ridge-regression) · [Lasso and Elastic Net](linear_models.md#lasso-and-elastic-net) · [Logistic Regression](linear_models.md#logistic-regression) · [Softmax Regression](linear_models.md#softmax-regression) · [Generalized Linear Models](linear_models.md#generalized-linear-models) · [Robust Regression](linear_models.md#robust-regression) · [Polynomial and Basis Expansions](linear_models.md#polynomial-and-basis-expansions)

### [trees_ensembles.md](trees_ensembles.md)
[Decision Trees and CART](trees_ensembles.md#decision-trees-and-cart) · [Split Criteria and Impurity](trees_ensembles.md#split-criteria-and-impurity) · [Bagging and Out-of-Bag Error](trees_ensembles.md#bagging-and-out-of-bag-error) · [Random Forest and Extra-Trees](trees_ensembles.md#random-forest-and-extra-trees) · [AdaBoost](trees_ensembles.md#adaboost) · [Gradient Boosting](trees_ensembles.md#gradient-boosting) · [XGBoost, LightGBM, and CatBoost](trees_ensembles.md#xgboost-lightgbm-and-catboost) · [Feature Importance and SHAP](trees_ensembles.md#feature-importance-and-shap)

### [svm_kernels.md](svm_kernels.md)
[Hard-Margin SVM](svm_kernels.md#hard-margin-svm) · [Soft-Margin SVM and Hinge Loss](svm_kernels.md#soft-margin-svm-and-hinge-loss) · [Dual Formulation and Support Vectors](svm_kernels.md#dual-formulation-and-support-vectors) · [The Kernel Trick and Mercer Condition](svm_kernels.md#the-kernel-trick-and-mercer-condition) · [Common Kernels and RBF](svm_kernels.md#common-kernels-and-rbf) · [Support Vector Regression and Kernel Ridge](svm_kernels.md#support-vector-regression-and-kernel-ridge)

### [instance_bayes.md](instance_bayes.md)
[k-Nearest Neighbors](instance_bayes.md#k-nearest-neighbors) · [Distance Metrics](instance_bayes.md#distance-metrics) · [Curse of Dimensionality](instance_bayes.md#curse-of-dimensionality) · [Naive Bayes](instance_bayes.md#naive-bayes) · [Generative vs Discriminative Classifiers](instance_bayes.md#generative-vs-discriminative-classifiers) · [Kernel Density Estimation](instance_bayes.md#kernel-density-estimation)

### [clustering_mixtures.md](clustering_mixtures.md)
[k-Means and Initialization](clustering_mixtures.md#k-means-and-initialization) · [Gaussian Mixture Models and EM](clustering_mixtures.md#gaussian-mixture-models-and-em) · [Hierarchical Clustering](clustering_mixtures.md#hierarchical-clustering) · [DBSCAN and HDBSCAN](clustering_mixtures.md#dbscan-and-hdbscan) · [Spectral Clustering](clustering_mixtures.md#spectral-clustering) · [Clustering Evaluation Metrics](clustering_mixtures.md#clustering-evaluation-metrics)

### [dim_reduction.md](dim_reduction.md)
[PCA](dim_reduction.md#pca) · [Kernel PCA and Incremental SVD](dim_reduction.md#kernel-pca-and-incremental-svd) · [Linear Discriminant Analysis](dim_reduction.md#linear-discriminant-analysis) · [t-SNE](dim_reduction.md#t-sne) · [UMAP](dim_reduction.md#umap) · [Random Projections and Johnson-Lindenstrauss](dim_reduction.md#random-projections-and-johnson-lindenstrauss)

---

## Cross-Cutting Classic ML & Tabular Gotchas

These traps silently ruin classical ML experiments long before model capacity ever matters.

### 1. Data Leakage Taxonomy (The #1 Silent Failure)
- **Preprocessing before splitting:** Fitting `StandardScaler`, PCA, imputers, `TF-IDF`, or feature selection on the full dataset leaks test mean/variance/IDF/labels into training folds. Fit **every** stateful transform inside a pipeline on train folds only.
- **Target encoding without out-of-fold regularization:** Computing category mean targets on the entire training fold lets high-cardinality IDs memorize labels (even worse if done before splitting!). Use out-of-fold + smoothed target encoding.
- **Entity / group / duplicate leakage:** Random row splits put two transactions from the same user, multiple frames from the same video, or near-duplicate records in both train and test. Use `GroupKFold` / `StratifiedGroupKFold` and deduplicate first.
- **Temporal leakage & future features:** `KFold(shuffle=True)` on time-series lets Tuesday predict Monday, and columns computed at settlement/post-outcome time (e.g., `refund_amount`, `days_to_close`, last-updated timestamps) vanish at inference time. Use chronological / rolling-origin splits and audit feature availability timestamps.
- **Resampling before splitting:** Running SMOTE / oversampling before cross-validation places synthetic copies of validation rows into the training set, inflating CV F1/AUC dramatically while failing on real test data. Always resample **only** inside each training fold.
- **Validation-set overfitting:** Tuning 200 hyperparameter combos or early-stopping repeatedly against one validation split leaks the validation score into model selection. Keep a locked test set touched once at the end (or nested CV on small $N$).

### 2. Silent scikit-learn & GBDT API Traps
- **`LogisticRegression` regularizes by default:** `C=1.0` applies L2 penalty ($\lambda_{\mathrm{wd}} = 1/C$) **not** unregularized MLE — and `C` is **inverse** regularization strength (smaller `C` = stronger penalty!), opposite to `Ridge(alpha=...)` and `Lasso(alpha=...)`!
- **`StandardScaler` + intercept penalty:** Penalizing weights without scaling puts a huge penalty on large-unit features (e.g., kilometers get larger weights and heavier penalties than millimeters); penalizing the intercept biases predictions away from the base rate (scikit-learn excludes the intercept from L2 in `Ridge`/`Lasso`/`LogisticRegression`, except `LogisticRegression(solver='liblinear')`, which penalizes it via `intercept_scaling`; manual PyTorch `weight_decay` includes biases unless filtered!).
- **`KFold(shuffle=False)` on sorted data:** Scikit-learn's `KFold` defaults to `shuffle=False`; sorted targets or class blocks create single-class folds and catastrophically pessimistic CV scores.
- **`roc_auc_score(y_true, y_pred)` with hard labels:** Passing binary `0/1` predictions instead of probabilities silently computes `(TPR + TNR)/2` (balanced accuracy), drastically understating ranking AUC. Always pass `predict_proba[:, 1]` or `decision_function`.
- **In-sample tree importance & correlated features:** Gini/MDI feature importance favors high-cardinality continuous features and splits credit arbitrarily across collinear columns; use permutation importance or SHAP on **held-out** data.
- **Missing-value divergence across tree libraries:** Classic `GradientBoostingClassifier` historically rejected `NaN`s (unlike `HistGradientBoostingClassifier`, XGBoost, LightGBM, and CatBoost, which learn native default missing-value directions). Silent mean-imputation destroys "missingness as signal" (e.g., `days_since_last_claim = NaN`).
- **One-hot vs ordinal encoding in trees vs linear models:** Integer-coding unordered categories (`city_id = 0, 1, 2`) forces fake linear order in linear/SVM/kNN models and wastes axis-aligned splits in deep trees; CatBoost/LightGBM handle native categorical splits, while linear/distance models need one-hot (dropping a column only for unregularized OLS, **not** regularized models!).
- **Early stopping leaks validation loss:** Stopping GBDT boosting rounds on the final test set inflates metrics; carve an inner eval split or use CV-selected `n_estimators`.

### 3. Imbalance, Distance & Scale Traps
- **Accuracy paradox & threshold `0.5`:** At 0.5% positive rate, predicting all zeros hits 99.5% accuracy and 0.0 recall. Use PR-AUC / log loss / cost-sensitive thresholds — and **re-calibrate** predicted probabilities if you trained with `class_weight='balanced'` or undersampling (prior shift inflates log-odds by $\log\frac{p_{\text{bal}}(1-p_{\text{true}})}{(1-p_{\text{bal}})p_{\text{true}}}$; subtract it to recover calibrated log-odds).
- **ROC-AUC hides false positives at extreme skew:** With 100 positives and 100,000 negatives, 1,000 false positives give FPR = `0.01` (looks great on ROC!) yet Precision = `≈ 9.1%` (catastrophic in alerting/fraud). Check PR-AUC alongside ROC-AUC.
- **Distance-based models collapse without scaling and in high $d$:** kNN, K-means, SVM-RBF, PCA, and Ridge/Lasso are all unit-dependent; a column in dollars (`1e5`) swallows a rate in `[0, 1]`. Beyond $d \gtrsim 20\text{--}50$ noisy features, Euclidean distances concentrate so nearest and farthest neighbors approach equal distance.
- **Linear-model extrapolation vs tree constant extrapolation:** Linear/polynomial models extrapolate aggressively (polynomials explode as $\lvert x \rvert^p$ outside training range!), while decision trees and random forests clamp predictions to the training leaf range and **cannot** extrapolate trends (e.g., growing revenue over time).
- **Tabular default rule:** On structured/tabular datasets ($N \lesssim 10^5$ to $10^6$), well-tuned GBDTs (XGBoost / LightGBM / CatBoost) with leak-free features and proper CV remain the strongest baseline to beat before reaching for deep networks.

**Learn more:** [scikit-learn Common Pitfalls](https://scikit-learn.org/stable/common_pitfalls.html) · [scikit-learn Cross-Validation](https://scikit-learn.org/stable/modules/cross_validation.html) · [scikit-learn Model Evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html) · [scikit-learn Linear Models](https://scikit-learn.org/stable/modules/linear_model.html) · [scikit-learn Ensembles](https://scikit-learn.org/stable/modules/ensemble.html) · [scikit-learn SVMs](https://scikit-learn.org/stable/modules/svm.html) · [scikit-learn Clustering](https://scikit-learn.org/stable/modules/clustering.html) · [scikit-learn Decomposition](https://scikit-learn.org/stable/modules/decomposition.html) · [How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/) · [Understanding UMAP](https://pair-code.github.io/understanding-umap/)
