# Probability and Statistics
> Scope: Distributions, Bayes, expectation/variance, softmax, MLE/MAP, Monte Carlo/IS, concentration bounds, and bias-variance for ML · **Related:** [README.md](README.md) · [linear_algebra.md](linear_algebra.md) · [calculus_autodiff.md](calculus_autodiff.md) · [information_theory.md](information_theory.md) · **Source:** HG Appendix A + broader math

---

### PMF, PDF, and CDF

**What:** A PMF assigns exact probabilities to discrete outcomes, a PDF specifies probability density per unit volume for continuous variables, and a CDF gives the cumulative probability $F_X(x) = P(X \le x)$ for both. Integrating a PDF (or summing a PMF) recovers probabilities; differentiating a smooth CDF yields the PDF.

**Why/When:** Every probabilistic model outputs either a PMF (token logits over a vocabulary, classification heads) or a PDF (diffusion noise schedules, Gaussian action heads, normalizing flows). CDFs drive quantile calibration, inverse-transform sampling, and p-values.

**Key eq:** $\sum_x p(x) = 1$, $\int_{-\infty}^{\infty} f(x)\ dx = 1$, $P(a \le X \le b) = F_X(b) - F_X(a) = \int_a^b f(x)\ dx$, and $f(x) = F_X'(x)$ where differentiable.

**Example:**
```python
import math, numpy as np
cdf_disc = np.cumsum([0.2, 0.5, 0.3])  # [0.2, 0.7, 1.0]
def norm_pdf(x, mu=0.0, s=1.0):
    return math.exp(-0.5 * ((x - mu) / s) ** 2) / (s * math.sqrt(2 * math.pi))
def norm_cdf(x, mu=0.0, s=1.0):
    return 0.5 * (1.0 + math.erf((x - mu) / (s * math.sqrt(2))))
print(round(norm_pdf(0.0, 0.0, 0.01), 4))  # 39.8942 (> 1 is valid!)
print(round(norm_cdf(0.1, 0, 0.1) - norm_cdf(-0.1, 0, 0.1), 4))  # 0.6827
print(round(norm_cdf(1.96) - norm_cdf(-1.96), 4))  # 0.95
```

**Gotchas & Edge Cases:**
- **PDF can exceed 1:** Density is probability per unit length, not probability. $\mathcal{N}(0, 0.01^2)$ peaks at `39.8942` and $\mathrm{Uniform}(0, 0.5)$ equals `2.0` everywhere on its support; only its integral must equal 1. Never interpret `log_prob(x) > 0` in a continuous model as a bug.
- **Zero point probability:** For continuous $X$, $P(X = x) = 0$ even when $f(x) = 39.8942$, so $P(a \lt X \lt b) = P(a \le X \le b)$. For discrete $X$, strict vs non-strict inequalities change the answer by $p(a)$ or $p(b)$.
- **Change-of-variables Jacobian:** Transforming $Y = g(X)$ requires multiplying by the Jacobian determinant, $f_Y(y) = f_X(g^{-1}(y)) \lvert \det J_{g^{-1}}(y) \rvert$. Forgetting the Jacobian corrupts normalizing flows, VAE reparameterizations, and log-likelihoods of rescaled targets.
- **Right-continuity of CDFs:** A discrete CDF is a step function with jumps of height $p(x)$ and is right-continuous (${F(x) = P(X \le x)}$), not left-continuous. Misplacing the strict inequality off-by-one breaks empirical CDF quantiles and inverse-CDF sampling.
- **Inverse-CDF edge cases:** The generalized inverse $F^{-1}(u) = \inf \lbrace x : F(x) \ge u \rbrace$ handles flat plateaus and jumps; sampling `u = 0` or `u = 1` in FP32 can map to $-\infty$ or $+\infty$ for unbounded distributions like Gaussians. Clamp `u` away from endpoints before calling `icdf`.
- **Log-probability product underflow:** Joint density over 1,000 independent tokens of probability `0.1` is $10^{-1000}$, which flushes to `0.0` even in FP64 (min normal $\approx 2.2 \times 10^{-308}$). Always sum `log_prob` values rather than multiplying densities.
- **Mixed discrete-continuous targets:** Zero-inflated losses, clipped actions (e.g., tanh-squashed SAC policies), and ReLU outputs have point masses plus continuous densities. A plain PDF or PMF omits the boundary atoms; apply the boundary correction term or model the atom explicitly.

**See:** [Core ML Distributions](#core-ml-distributions) · [Differential Entropy](information_theory.md#differential-entropy) · [Jacobian and Matrix Calculus](calculus_autodiff.md#jacobian-and-matrix-calculus) · [Log-Space Arithmetic and Log-Sum-Exp](calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) · **Learn more:** [Seeing Theory](https://seeing-theory.brown.edu/) · [PyTorch Distributions](https://docs.pytorch.org/docs/stable/distributions.html)

---

### Conditional Probability and Independence

**What:** Conditional probability $P(A \mid B)$ restricts the sample space to event $B$ and renormalizes. Events $A, B$ are independent ($A \perp B$) when knowing one leaves the other's probability unchanged; conditional independence ($A \perp B \mid C$) means they decouple once $C$ is observed.

**Why/When:** Autoregressive LMs factorize sequences via the chain rule of probability, Naive Bayes and graphical models rely on conditional independence assumptions, and causal inference tracks how conditioning opens or blocks paths (confounders vs colliders).

**Key eq:** $P(A \mid B) = \frac{P(A \cap B)}{P(B)}$ ($P(B) \gt 0$); chain rule $P(x_{1:T}) = \prod_{t=1}^T P(x_t \mid x_{\lt t})$; independence $P(A \cap B) = P(A)P(B)$ and $P(A \cap B \mid C) = P(A \mid C)P(B \mid C)$.

**Example:**
```python
# Pairwise independence != mutual independence: (X1, X2, X1 xor X2)
pts = [(0,0,0), (0,1,1), (1,0,1), (1,1,0)]
pA, pB, pC = [sum(p[i] for p in pts)/4 for i in range(3)]
pAB = sum(a & b for a, b, c in pts) / 4
pABC = sum(a & b & c for a, b, c in pts) / 4
print(pAB == pA*pB, pABC, pA*pB*pC)  # True, 0.0 != 0.125
# Simpson's paradox: A beats B overall, loses on both slices!
A_easy, A_hard = 80/100, 10/20   # 0.80, 0.50 -> overall 90/120 = 0.75
B_easy, B_hard = 17/20,  55/100  # 0.85, 0.55 -> overall 72/120 = 0.60
print(round((80+10)/120, 2), round((17+55)/120, 2))  # 0.75 vs 0.60
```

**Gotchas & Edge Cases:**
- **Confusion of the inverse:** $P(A \mid B) \neq P(B \mid A)$ unless $P(A) = P(B)$ (when both are nonzero). Treating `P(correct | high_confidence)` as `P(high_confidence | correct)` is a classic calibration and retrieval-eval bug.
- **Pairwise independence $\not\Rightarrow$ mutual independence:** As the XOR example shows, every pair satisfies $P(A_i \cap A_j) = P(A_i)P(A_j) = 0.25$, yet $P(A \cap B \cap C) = 0 \neq 0.125$. Checking only pairwise correlations misses higher-order interactions.
- **Independence $\not\Rightarrow$ conditional independence (explaining away):** Two independent causes $X_1, X_2$ of a collider $C = X_1 \oplus X_2$ become strongly dependent once $C$ is observed (`P(A=1|B=1) = 0.5`, while `P(A=1|B=1, C=1) = 0.0`). Conditioning on downstream outcome variables in eval filters induces spurious correlations.
- **Conditional independence $\not\Rightarrow$ marginal independence:** Two conditionally independent noisy measurements of a latent variable $Z$ are marginally correlated because both reflect $Z$. Dropping a latent confounder creates phantom edges.
- **Simpson's paradox:** Aggregating across unbalanced difficulty slices reverses which model wins (`0.75` vs `0.60` overall despite losing on both easy and hard). Always stratify benchmark comparisons by slice or task distribution.
- **Zero-probability conditioning:** $P(A \mid B)$ is undefined when $P(B) = 0$; in log-space this shows up as `0 / 0 = NaN` or `-inf - (-inf) = NaN` when a mask excludes every valid token. Guarantee at least one positive-probability entry per conditioning group.
- **I.i.d. assumption breakdown:** Autoregressive rollouts, time-series windows, and repeated prompts in RLHF are not independent. Applying i.i.d. factorization or i.i.d. error bars silently ignores temporal and prompt-level dependence.

**See:** [Bayes Theorem](#bayes-theorem) · [Joint and Conditional Entropy](information_theory.md#joint-and-conditional-entropy) · [Mutual Information and PMI](information_theory.md#mutual-information-and-pmi) · **Learn more:** [Seeing Theory](https://seeing-theory.brown.edu/)

---

### Bayes Theorem

**What:** Bayes' theorem inverts a conditional probability to update prior belief $P(\theta)$ into posterior belief $P(\theta \mid \mathcal{D})$ after observing data $\mathcal{D}$ via the likelihood $P(\mathcal{D} \mid \theta)$. The denominator $P(\mathcal{D})$ normalizes the posterior so it integrates or sums to 1.

**Why/When:** Underpins Bayesian inference, conjugate updates for bandit/exploration priors ([Epsilon-Greedy, UCB, and Thompson Sampling](../06_rl/exploration_rewards.md#epsilon-greedy-ucb-and-thompson-sampling)), uncertainty calibration, and the closed-form KL-regularized optimal policy in DPO/RLHF (${\pi^{\ast}(y \mid x) \propto \pi_{\mathrm{ref}}(y \mid x)\exp(r(x, y)/\beta_{\mathrm{KL}})}$), which has the exact prior-times-likelihood structure.

**Key eq:** $P(\theta \mid \mathcal{D}) = \frac{P(\mathcal{D} \mid \theta) P(\theta)}{P(\mathcal{D})}$, where $P(\mathcal{D}) = \int P(\mathcal{D} \mid \theta) P(\theta) d\theta$ (or $\sum_\theta$ if discrete).

**Example:**
```python
import numpy as np
# Base-rate fallacy: 0.1% prevalence, 99% sensitivity, 1% false positive
prev, sens, fpr = 0.001, 0.99, 0.01
p_pos = sens * prev + fpr * (1 - prev)        # 0.01098
print(round((sens * prev) / p_pos, 4))        # 0.0902 (NOT 0.99!)
# Conjugate Beta(2,2) + 7 successes / 10 trials
print(round((2 + 7) / (2 + 2 + 10), 4))       # 0.6429 (MLE = 0.700)
# DPO closed-form optimal policy: prior * exp(r / beta_KL)
pi_ref, r, beta_kl = np.array([0.5, 0.3, 0.2]), np.array([0., 1., 2.]), 0.5
unnorm = pi_ref * np.exp(r / beta_kl)
print(np.round(unnorm / unnorm.sum(), 4))     # [0.0367 0.1626 0.8008]
```

**Gotchas & Edge Cases:**
- **Base-rate fallacy:** Ignoring a low prior turns a 99%-accurate detector into mostly false positives (`P(disease | pos) = 0.0902` at `0.1%` prevalence). The exact same trap hits hallucination detectors, safety classifiers, and anomaly alerts on rare classes.
- **Intractable evidence $P(\mathcal{D})$:** The marginal likelihood integrates over the full parameter space, which is infeasible for neural networks. Practical approximations use variational inference (ELBO), Laplace approximation, MCMC, or cancel the partition function $Z(x)$ directly as in DPO.
- **Prior support kills data:** If $P(\theta) = 0$ on a region, no finite amount of data can ever make $P(\theta \mid \mathcal{D}) \gt 0$ (Cromwell's rule). Keep strictly positive priors (or add smoothing) unless a value is truly impossible.
- **Log-space partition function overflow:** Computing `exp(log_prior + log_lik)` directly overflows or underflows (`0.1**324 == 0.0` even in FP64). Always accumulate $\log \tilde{p}(\theta) = \log p(\theta) + \log p(\mathcal{D} \mid \theta)$ and normalize with `logsumexp`.
- **Sequential order invariance requires conditional independence:** Chaining Bayesian updates $\text{prior} \to \text{post}_1 \to \text{post}_2$ assumes observations are conditionally independent given $\theta$. Reusing the same correlated signal twice (e.g., overlapping RAG chunks or duplicated training examples) double-counts evidence and produces overconfident posteriors.
- **Prior sensitivity at small $N$, likelihood dominance at large $N$:** With $N = 10$, a $\mathrm{Beta}(2,2)$ prior shifts the mean from `0.700` to `0.6429`. Under misspecified models, Bayes' posterior still concentrates on the KL-closest $\theta$ to the true data distribution, not necessarily the calibrated truth.
- **Improper priors need posterior checks:** Flat priors over $\mathbb{R}$ (like $p(\theta) \propto 1$) do not integrate to 1; they can yield improper posteriors where $P(\mathcal{D}) = \infty$ and silently break marginal-likelihood model selection (Bayes factors).

**See:** [Conditional Probability and Independence](#conditional-probability-and-independence) · [MLE and MAP](#mle-and-map) · [Log-Space Arithmetic and Log-Sum-Exp](calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) · [KL Divergence](information_theory.md#kl-divergence) · **Learn more:** [Bayes' theorem – Wikipedia](https://en.wikipedia.org/wiki/Bayes%27_theorem)

---

### Expectation, Variance, and Covariance

**What:** Expectation $\mathbb{E}[X]$ is the probability-weighted mean, variance $\mathrm{Var}(X)$ measures squared spread around the mean, and covariance $\mathrm{Cov}(X, Y)$ measures joint linear co-variation. For vector $X \in \mathbb{R}^d$, the covariance matrix $\Sigma \in \mathbb{R}^{d \times d}$ is symmetric positive semidefinite (PSD).

**Why/When:** Loss functions and RL objectives are expectations ($\mathbb{E}_ {\tau \sim \pi_\theta}[R(\tau)]$); variance governs gradient noise, advantage normalization (GRPO), and LayerNorm/BatchNorm; covariance drives PCA, whitening, Mahalanobis distance, and multivariate Gaussian log-likelihoods.

**Key eq:** $\mathbb{E}[X] = \sum_x x p(x)$ (or $\int x f(x)\ dx$), $\mathrm{Var}(X) = \mathbb{E}[(X - \mu)^2] = \mathbb{E}[X^2] - \mu^2$, and $\Sigma = \mathbb{E}[(X - \mu)(X - \mu)^\top]$ with $\mathrm{Cov}(X, Y) = \mathbb{E}[XY] - \mathbb{E}[X]\mathbb{E}[Y]$.

**Example:**
```python
import numpy as np, torch
x = [1.0, 2.0, 3.0, 4.0]
print(np.var(x), np.var(x, ddof=1))            # 1.25 vs 1.6667 (N vs N-1)
print(round(torch.var(torch.tensor(x)).item(), 4))  # 1.6667 (default correction=1)
print(torch.var(torch.tensor([5.0])).item())   # nan (division by 0!)
# Catastrophic cancellation in naive E[X^2] - E[X]^2 (FP32):
z = np.array([10000.1, 10000.2, 10000.3], dtype=np.float32)
print(np.mean(z**2) - np.mean(z)**2, round(float(np.var(z)), 6))  # -8.0 vs 0.00668
# Uncorrelated != independent: X in {-1, 0, 1}, Y = X^2
xs = np.array([-1., 0., 1.])
print(np.mean((xs - xs.mean()) * (xs**2 - (xs**2).mean())))  # 0.0
```

**Gotchas & Edge Cases:**
- **Bessel's correction mismatch ($N$ vs $N-1$):** `np.var` / `np.std` default to `ddof=0` (population, $/N$), while `torch.var` / `torch.std` default to `correction=1` (`unbiased=True`, ${/(N-1)}$) and pandas defaults to `ddof=1`. `nn.LayerNorm` uses population variance (`/N`). Always pass the divisor explicitly.
- **`torch.var([x])` is `NaN`:** With default `correction=1`, a length-1 tensor divides by `N - 1 = 0` and returns `NaN` (with a `UserWarning`). In GRPO or per-group advantage normalization, a single sample or identical rewards produce `NaN` or division by zero unless clamped with `eps` outside the root.
- **Naive variance cancellation:** Computing `E[X**2] - E[X]**2` in FP32 on `[10000.1, 10000.2, 10000.3]` returns **`-8.0`** (vs FP32 centered `np.var`: `0.00668`, FP64 true variance: `0.006667`). Always use two-pass centered variance or Welford's online algorithm.
- **$\mathrm{Cov}(X, Y) = 0 \not\Rightarrow$ independence:** For uniform $X \in \lbrace -1, 0, 1 \rbrace$ and $Y = X^2$, $\mathrm{Cov}(X, Y) = 0$ even though $Y$ is a deterministic function of $X$. Use mutual information to detect nonlinear dependence.
- **$\mathbb{E}[f(X)] \neq f(\mathbb{E}[X])$ for nonlinear $f$:** For $X \in \lbrace 1, 4 \rbrace$, $\mathbb{E}[1/X] = 0.6250 \neq 1/\mathbb{E}[X] = 0.4000$. Averaging per-batch ratios (precision, perplexity, throughput tokens/sec) differs from the ratio of sums.
- **Linearity vs variance of sums:** $\mathbb{E}[X + Y] = \mathbb{E}[X] + \mathbb{E}[Y]$ holds **always** (even when dependent), whereas $\mathrm{Var}(X + Y) = \mathrm{Var}(X) + \mathrm{Var}(Y) + 2\mathrm{Cov}(X, Y)$. Dropping the covariance term underestimates risk/error bars for correlated features or gradient steps.
- **Law of total variance:** $\mathrm{Var}(Y) = \mathbb{E}[\mathrm{Var}(Y \mid X)] + \mathrm{Var}(\mathbb{E}[Y \mid X])$. Conditioning on a variable can reduce variance on average, never increase it in expectation (basis for Rao-Blackwellization and RL baselines).
- **PSD & rank-deficiency of sample $\Sigma$:** Empirical covariance computed from $N \lt d$ samples has rank $\le N - 1$, so it is singular (zero eigenvalues) and uninvertible for whitening or Mahalanobis distance. Add ridge jitter $\Sigma + \epsilon I$ and use `eigh` or Cholesky, never `inv`.

**See:** [Special Matrices](linear_algebra.md#special-matrices) · [Eigenvalues and Eigendecomposition](linear_algebra.md#eigenvalues-and-eigendecomposition) · [Log-Derivative Trick](calculus_autodiff.md#log-derivative-trick) · [Jensens Inequality and Concentration Bounds](#jensens-inequality-and-concentration-bounds) · [Mutual Information and PMI](information_theory.md#mutual-information-and-pmi) · **Learn more:** [Seeing Theory](https://seeing-theory.brown.edu/) · [PyTorch Numerical Accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)

---

### Core ML Distributions

**What:** A compact toolkit of parametric distributions covers nearly all ML models: Bernoulli (binary), Categorical (multi-class/tokens), Gaussian (continuous noise/latents), plus Laplace, Exponential, Beta, Dirichlet, Gamma, LogNormal, and Student-t for priors, durations, positive quantities, and heavy tails.

**Why/When:** Output heads map logits to Bernoulli/Categorical/Gaussian parameters; Bayesian models and RL exploration use Beta/Dirichlet priors; diffusion and VAEs use diagonal Gaussians; robust regression and heavy-tailed returns rely on Laplace or Student-t.

**Key eq:** Key densities/moments (remember $\mathbb{E}[X]$ and ${\mathrm{Var}(X)}$):

| Distribution | Support | Mean | Variance | Typical ML role |
| --- | --- | --- | --- | --- |
| $\mathrm{Bernoulli}(p)$ | $\lbrace 0, 1 \rbrace$ | $p$ | $p(1-p)$ | Binary labels, preference pairs |
| $\mathrm{Categorical}(\pi)$ | $\lbrace 1,\dots,K \rbrace$ | — | $\pi_k(1-\pi_k)$ | LLM next-token distribution |
| $\mathcal{N}(\mu, \sigma^2)$ | $\mathbb{R}$ | $\mu$ | $\sigma^2$ | Latent z, diffusion noise, weights |
| $\mathrm{Laplace}(\mu, b)$ | $\mathbb{R}$ | $\mu$ | $2b^2$ | L1 prior, robust residuals |
| $\mathrm{Beta}(\alpha, \beta)$ | $(0, 1)$ | $\frac{\alpha}{\alpha+\beta}$ | $\frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}$ | Conjugate prior on rates |
| $\mathrm{Dirichlet}(\alpha)$ | $\Delta^{K-1}$ | $\frac{\alpha_k}{\alpha_0}$ | $\frac{\bar\alpha_k(1-\bar\alpha_k)}{\alpha_0+1}$ | Conjugate prior on $\pi$ |
| $\mathrm{Student\text{-}t}(\nu)$ | $\mathbb{R}$ | $0$ ($\nu \gt 1$) | $\frac{\nu}{\nu-2}$ ($\nu \gt 2$) | Heavy-tailed noise / t-SNE |

**Example:**
```python
import torch
from torch.distributions import Bernoulli, Categorical, Normal, LogNormal, StudentT
cat = Categorical(logits=torch.tensor([2.0, 1.0, 0.0]))
print([round(v, 4) for v in cat.probs.tolist()])  # [0.6652, 0.2447, 0.09]
print(round(Bernoulli(probs=0.2).variance.item(), 4))  # 0.16
n = Normal(loc=0.0, scale=2.0)  # scale = STD, NOT variance!
print(n.variance.item(), round(n.log_prob(torch.tensor(0.0)).item(), 4))  # 4.0, -1.6121
ln = LogNormal(0.0, 1.0)
print(round(ln.mean.item(), 4), round(ln.variance.item(), 4))  # 1.6487, 4.6708
print(StudentT(df=2.0).variance.item(), StudentT(df=3.0).variance.item())  # inf, 3.0
```

**Gotchas & Edge Cases:**
- **std vs variance vs precision parameterization:** `torch.distributions.Normal(loc, scale)` and `np.random.normal(loc, scale)` take **standard deviation** $\sigma$, while textbooks write $\mathcal{N}(\mu, \sigma^2)$ and Gaussian processes/Bayesian linear models often use precision $\tau = 1/\sigma^2$. Passing $\sigma^2$ as `scale` silently squares or square-roots variance.
- **Gamma / Exponential rate vs scale:** `torch.distributions.Gamma(concentration, rate)` and `Exponential(rate)` use **rate** $\lambda = 1/\theta$, whereas `np.random.gamma(shape, scale)` and `np.random.exponential(scale)` use **scale** $\theta = 1/\lambda$. Mixing them inverts the mean!
- **Dirichlet concentration extremes:** Symmetric $\mathrm{Dir}(\alpha, \dots, \alpha)$ with $\alpha \lt 1$ concentrates mass on simplex **corners** (sparse distributions), $\alpha = 1$ is uniform over the simplex, and $\alpha \gg 1$ concentrates at the center (`Var = 0.1709` at $\alpha = 0.1$ vs `0.0072` at $\alpha = 10$ for $K = 3$).
- **Heavy-tail moments may not exist:** Cauchy ($\nu = 1$) has undefined mean and variance; Student-t ($\nu = 2$) has mean `0.0` but **infinite variance** (`inf`). Empirical sample means of Cauchy draws never converge (violates LLN/CLT).
- **LogNormal mean $\neq \exp(\mu)$:** For $X = e^Z$ with $Z \sim \mathcal{N}(\mu, \sigma^2)$, the median is $e^\mu$ (`1.0` for ${\mathcal{N}(0, 1)}$), the mode is $e^{\mu - \sigma^2}$ (`0.3679`), and the mean is $e^{\mu + \sigma^2/2}$ (`1.6487`).
- **Multivariate Gaussian log-det overflow:** Computing $\det(\Sigma)$ directly for $d \gt 50$ overflows or underflows to `0` (`log(0) = -inf`). Use `MultivariateNormal(loc, scale_tril=L)` with Cholesky factor $L$ or `slogdet`.
- **Out-of-range `probs` & silent `Categorical` renormalization:** `Bernoulli(probs=...)` raises `ValueError` (when `validate_args=True`, the default) on values slightly outside `[0, 1]` from FP32 rounding (`1.0000001`), while `Categorical(probs=[0.2, 0.2])` **silently renormalizes** to `[0.5, 0.5]`, masking upstream probability bugs. Prefer passing `logits=` to both.

**See:** [PMF, PDF, and CDF](#pmf-pdf-and-cdf) · [Softmax and Temperature](#softmax-and-temperature) · [Trace, Determinant, and Invertibility](linear_algebra.md#trace-determinant-and-invertibility) · [Differential Entropy](information_theory.md#differential-entropy) · **Learn more:** [PyTorch Distributions](https://docs.pytorch.org/docs/stable/distributions.html)

---

### Softmax and Temperature

**What:** Softmax maps a real logit vector $z \in \mathbb{R}^K$ onto the probability simplex $\Delta^{K-1}$ via normalized exponentials. Temperature $T \gt 0$ rescales logits as $z/T$: lowering $T$ sharpens the distribution toward argmax, while raising $T$ flattens it toward uniform.

**Why/When:** Converts transformer final-layer logits into next-token Categorical probabilities, forms attention weights ([Scaled Dot-Product Attention](../03_transformers/attention.md#scaled-dot-product-attention)), shapes soft targets in knowledge distillation ([Knowledge Distillation](../04_llm_training/compression.md#knowledge-distillation)), and controls exploration vs determinism in decoding ([Temperature Scaling and Stochastic Sampling](../04_llm_training/decoding.md#temperature-scaling-and-stochastic-sampling)).

**Key eq:** $\mathrm{softmax}(z/T)_ i = \frac{e^{(z_i - m)/T}}{\sum_{j=1}^K e^{(z_j - m)/T}}$ where $m = \max_j z_j$; Jacobian $\frac{\partial p_i}{\partial z_j} = \frac{1}{T} p_i(\delta_{ij} - p_j)$.

**Example:**
```python
import torch
z = torch.tensor([2.0, 1.0, 0.0])
for T in (0.1, 0.5, 1.0, 2.0, 10.0):
    p = torch.softmax(z / T, dim=-1)
    print(f"T={T:<4}: {[round(v, 4) for v in p.tolist()]}")
# T=0.1 : [1.0, 0.0, 0.0]     T=0.5 : [0.8668, 0.1173, 0.0159]
# T=1.0 : [0.6652, 0.2447, 0.09]
# T=2.0 : [0.5065, 0.3072, 0.1863]  T=10.0: [0.3672, 0.3322, 0.3006]
z_big = torch.tensor([1000.0, 1001.0, 1002.0])
print(torch.exp(z_big).tolist())  # [inf, inf, inf] -> NaN ratio!
print([round(v, 4) for v in torch.softmax(z_big, dim=-1).tolist()])
# [0.09, 0.2447, 0.6652]
```

**Gotchas & Edge Cases:**
- **Overflow without max-shift:** In FP32 `exp(89) = inf`, and in FP16 `exp(11.1) = inf`. A naive `exp(z) / exp(z).sum()` returns `NaN` on `[1000, 1001, 1002]`. Subtract $m = \max_j z_j$ first (built into `torch.softmax`, `F.log_softmax`, and `torch.logsumexp`).
- **Shift invariance vs scale sensitivity:** Adding a constant $c$ to every logit leaves softmax unchanged (${\mathrm{softmax}(z + c) = \mathrm{softmax}(z)}$), making raw logits unidentifiable up to an additive constant (which causes logit drift unless regularized or centered). Multiplying logits by $c$ changes entropy sharply.
- **Small $T$ in FP16 overflows naive `exp` and `z/T`:** `torch.softmax` already max-shifts, so FP16 `[20, 10, 0]` works cleanly, but a hand-written `exp(z/T)` overflows (`exp(11.1) = inf`), and `z/T` itself overflows FP16 once `|z/T| > 65504` (e.g., `z=10` at `T=1e-4` → `inf`). Upcast logits to FP32 before dividing by $T$, and special-case $T = 0$ as `argmax`.
- **All-masked row yields `NaN`:** In masked attention, filling every key in a row with `-inf` gives `softmax([-inf, -inf]) = NaN` (since `(-inf) - (-inf) = NaN` during max-shift!). Ensure at least one unmasked token per row, or use a finite negative sentinel and mask the output afterward.
- **Wrong `dim` silently trains badly:** Calling `F.softmax(logits, dim=0)` on `[B, C]` normalizes across the batch instead of classes—no shape error, just broken optimization. Always specify `dim=-1` (or the explicit class axis).
- **Vanishing gradient at saturation:** Because $\partial p_i / \partial z_i = \frac{1}{T} p_i(1 - p_i) \le \frac{1}{4T}$, once one logit dominates ($p_i \approx 1$), softmax gradients vanish to `0`. Pairing with `log_softmax` / `CrossEntropyLoss` cancels the exponential and keeps gradients linear ($p - y$).
- **`log(softmax(z))` underflows:** Tiny probabilities underflow to `0`, making `log(0) = -inf` and producing `NaN` gradients. Always use fused `F.log_softmax(z, dim=-1)`.
- **Distillation $T^2$ gradient scaling:** Softening logits by $1/T$ shrinks KL gradients by roughly $1/T^2$; multiply the distillation KL loss by $T^2$ so its gradient magnitude stays comparable to the hard-label cross-entropy term.

**See:** [Log-Space Arithmetic and Log-Sum-Exp](calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) · [Lagrange Multipliers and KKT](calculus_autodiff.md#lagrange-multipliers-and-kkt) · [Cross-Entropy](information_theory.md#cross-entropy) · [Shannon Entropy](information_theory.md#shannon-entropy) · [Softmax Regression](../01_classic_ml/linear_models.md#softmax-regression) · [Scaled Dot-Product Attention](../03_transformers/attention.md#scaled-dot-product-attention) · **Learn more:** [Softmax function – Wikipedia](https://en.wikipedia.org/wiki/Softmax_function) · [LogSumExp – Wikipedia](https://en.wikipedia.org/wiki/LogSumExp)

---

### MLE and MAP

**What:** Maximum likelihood estimation (MLE) picks $\theta$ maximizing the probability of observed data $\mathcal{D}$. Maximum a posteriori (MAP) maximizes the posterior $P(\theta \mid \mathcal{D}) \propto P(\mathcal{D} \mid \theta) P(\theta)$, adding a log-prior regularizer to the MLE objective.

**Why/When:** Pre-training next-token prediction is exact MLE (${\arg\max_\theta \sum_t \log p_\theta(x_t \mid x_{\lt t})}$), equivalent to minimizing cross-entropy / forward KL. MAP explains L2 weight decay (Gaussian prior), L1 sparsity (Laplace prior), and label/Laplace smoothing.

**Key eq:** $\hat\theta_{\mathrm{MLE}} = \arg\max_\theta \sum_{i=1}^N \log p_\theta(x_i)$; $\hat\theta_{\mathrm{MAP}} = \arg\max_\theta \left[\sum_{i=1}^N \log p_\theta(x_i) + \log p(\theta)\right]$; Gaussian prior $\mathcal{N}(0, \tau^2 I)$ adds $\frac{1}{2\tau^2}\Vert\theta\Vert_2^2$ to the NLL $\frac{1}{2\sigma^2}\Vert y - X\theta\Vert_2^2$, i.e. ridge $\lambda_{\mathrm{wd}} = \sigma^2/\tau^2$ on the unscaled SSE.

**Example:**
```python
import math, numpy as np
# Coin: 10 heads in 10 flips -> MLE collapses to 1.0!
mle_p = 10 / 10                         # 1.0 (assigns P(tail)=0!)
map_p = (10 + 2 - 1) / (10 + 2 + 2 - 2) # Beta(2,2) MAP = 0.9167
post_mean = (10 + 2) / (10 + 2 + 2)     # Beta(2,2) mean = 0.8571
# MLE variance is biased downward (divides by N, not N-1):
x = np.array([1.0, 2.0, 3.0, 4.0])
print(np.var(x, ddof=0), round(float(np.var(x, ddof=1)), 4))  # 1.25 vs 1.6667
# MAP is NOT reparameterization-invariant: LogNormal(0,1) mode vs exp(mode of Z)
print(round(math.exp(-1), 4), math.exp(0))  # 0.3679 != 1.0
```

**Gotchas & Edge Cases:**
- **Zero-count collapse in MLE:** Observing `10/10` heads makes $\hat p_{\mathrm{MLE}} = 1.0$, assigning probability `0` (and infinite NLL) to the first unseen tail. Use Beta/Dirichlet smoothing (MAP) or label smoothing when counts are sparse.
- **MAP is not reparameterization-invariant:** Changing variables $\phi = g(\theta)$ transforms the prior density by the Jacobian $\lvert \det J \rvert$, shifting the mode! For $Z \sim \mathcal{N}(0, 1)$, the mode of $Z$ is `0` ($\exp(0) = 1.0$), while the mode of $X = e^Z$ is `0.3679`. MLE *is* invariant because the likelihood has no Jacobian in $\theta$.
- **Point estimates ignore posterior uncertainty:** Both MLE and MAP return a single $\hat\theta$ and can sit on a razor-sharp, high-density spike of negligible probability mass, whereas Bayesian predictive integration averages over the full posterior volume.
- **MLE variance bias:** The Gaussian MLE for $\sigma^2$ divides by $N$ (biased downward by $\frac{N-1}{N}$). Usually harmless at large $N$, fatal in small-group statistics or tiny batches.
- **Mean-reduction breaks prior scaling:** Standard PyTorch losses average over $N$ tokens (`reduction='mean'`), so the matching MAP objective must also divide $\log p(\theta)$ by $N$; changing batch or dataset size without rescaling weight decay changes the effective prior strength.
- **Multimodal / unbounded likelihoods:** In Gaussian mixture models, shrinking one component's variance $\sigma_k \to 0$ on a single data point sends likelihood $\to +\infty$ (degenerate MLE singularity). Floor $\sigma_k$ or add an inverse-gamma/Wishart prior.
- **Misspecification yields KL-projection, not truth:** When the true distribution $P$ lies outside the model family $\lbrace P_\theta \rbrace$, MLE converges to $\arg\min_\theta D_{\mathrm{KL}}(P \Vert P_\theta)$ (mass-covering projection), which can still be poorly calibrated.

**See:** [Bayes Theorem](#bayes-theorem) · [Cross-Entropy](information_theory.md#cross-entropy) · [KL Divergence](information_theory.md#kl-divergence) · [Fisher Information](information_theory.md#fisher-information) · **Learn more:** [Maximum likelihood estimation – Wikipedia](https://en.wikipedia.org/wiki/Maximum_likelihood_estimation)

---

### Monte Carlo and Importance Sampling

**What:** Monte Carlo (MC) approximates an expectation by averaging $f(x_i)$ over $N$ i.i.d. draws from $p$. Importance sampling (IS) estimates $\mathbb{E}_p[f]$ using draws from a proposal $q$ reweighted by the likelihood ratio $w(x) = p(x)/q(x)$, which is also valid unnormalized via self-normalization.

**Why/When:** Estimates policy gradients, expectations over trajectories, and intractable partition functions. Off-policy RL (PPO ratio $r_t(\theta) = \pi_\theta / \pi_{\theta_{\mathrm{old}}}$, GRPO rollouts) relies directly on importance ratios (while speculative decoding uses a rejection-sampling acceptance ratio ${\min(1, p/q)}$); MC standard error decays as $O(1/\sqrt{N})$, driving multi-rollout sampling.

**Key eq:** $\hat\mu_{\mathrm{MC}} = \frac{1}{N}\sum_{i=1}^N f(x_i)$ ($x_i \sim p$); $\mathbb{E}_ p[f] = \mathbb{E}_ q\left[\frac{p(x)}{q(x)} f(x)\right]$; self-normalized $\hat\mu_{\mathrm{SNIS}} = \frac{\sum_i w_i f(x_i)}{\sum_i w_i}$ with $\mathrm{ESS} = \frac{(\sum_i w_i)^2}{\sum_i w_i^2}$.

**Example:**
```python
import math, numpy as np
rng = np.random.default_rng(0)
def is_var(sq, n=5000):  # target p = N(0, 1), proposal q = N(0, sq^2)
    x = rng.normal(0, sq, n)
    lw = (-0.5 * x**2) - (-0.5 * (x / sq)**2 - math.log(sq))
    w = np.exp(lw - lw.max())
    return round(float((w * x**2).sum() / w.sum()), 4), round(float(w.sum()**2 / (w**2).sum()), 1)
print("wide  q=N(0,1.5^2):", is_var(1.5))  # (1.0171, 4164.7) — true E[X^2]=1.0
rng = np.random.default_rng(0)
print("thin  q=N(0,0.5^2):", is_var(0.5))  # (0.7668, 503.7) — biased/collapsed!
print("log-ratio:", round(math.exp(-1000.0 - (-999.5)), 4))  # 0.6065 (not 0/0!)
```

**Gotchas & Edge Cases:**
- **Support violation biases IS silently:** Unbiasedness requires $\mathrm{supp}(p) \subseteq \mathrm{supp}(q)$ (wherever $p(x)f(x) \neq 0$). If $q$ assigns zero probability to a region where $p \gt 0$, IS never samples it and converges cleanly to the **wrong** answer with no warning.
- **Thin tails explode variance (infinite second moment):** For target $\mathcal{N}(0, 1)$ and proposal $\mathcal{N}(0, \sigma_q^2)$, $\mathrm{Var}_q(p/q)$ is **infinite** unless $\sigma_q \gt 1/\sqrt{2} \approx 0.7071$. Thin proposals (`q = N(0, 0.5^2)`) suffer rare gigantic weights that collapse ESS and give misleading estimates (`0.7668` vs `1.0`). Always monitor ESS!
- **Sequence-level ratio collapse:** In RL for LLMs, multiplying per-token ratios $\prod_{t=1}^T \frac{\pi_\theta(y_t)}{\pi_{\theta_{\mathrm{old}}}(y_t)}$ explodes or vanishes exponentially with $T$, which is why PPO uses per-token clipped ratios and log-space subtraction.
- **Naive `p_new / p_old` gives `0 / 0 = NaN`:** Token probabilities underflow (`exp(-1000) == 0.0`). Always compute `exp(logp_new - logp_old)` (and clamp log-ratio if backpropagating to prevent `inf` overflow).
- **Self-normalized IS is biased:** Dividing by $\sum w_i$ cancels unknown normalizing constants $Z_p / Z_q$, but introduces an $O(1/N)$ bias (it is only asymptotically consistent, unlike unnormalized IS).
- **MC $O(1/\sqrt{N})$ scaling hurts:** Cutting standard error by `10x` requires **`100x`** more samples. In high-dimensional spaces, naive proposal distributions miss almost all target mass exponentially fast (curse of dimensionality), causing ESS $\to 1$.
- **Unclipped weights destabilize SGD:** One outlier ratio in a minibatch dominates the gradient and blows up weights; PPO clips $r_t(\theta)$ to $[1-\epsilon_{\mathrm{clip}}, 1+\epsilon_{\mathrm{clip}}]$, and off-policy eval uses WIS/clipped IS.

**See:** [Expectation, Variance, and Covariance](#expectation-variance-and-covariance) · [Log-Derivative Trick](calculus_autodiff.md#log-derivative-trick) · [Log-Space Arithmetic and Log-Sum-Exp](calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) · [KL Divergence](information_theory.md#kl-divergence) · [Lossless Speculative Decoding and Rejection Sampling](../05_llm_systems/speculative_decoding.md#lossless-speculative-decoding-and-rejection-sampling) · **Learn more:** [Importance sampling – Wikipedia](https://en.wikipedia.org/wiki/Importance_sampling)

---

### LLN, CLT, and Confidence Intervals

**What:** The Law of Large Numbers (LLN) guarantees that the sample mean $\bar X_N$ converges to $\mu$ as $N \to \infty$ (given finite mean). The Central Limit Theorem (CLT) states that $\sqrt{N}(\bar X_N - \mu)/\sigma$ approaches $\mathcal{N}(0, 1)$ (given finite variance), yielding approximate confidence intervals (CIs).

**Why/When:** Sets benchmark sample sizes in LLM evaluation ([Statistical Power, Sample Sizing, and Confidence Intervals](../09_evaluation/eval_design.md#statistical-power-sample-sizing-and-confidence-intervals)), quantifies uncertainty on win-rates and pass@k, drives minibatch gradient-noise intuition, and explains why small A/B tests routinely produce false positives.

**Key eq:** $\bar X_N \xrightarrow{p} \mu$ (WLLN); $\frac{\bar X_N - \mu}{\sigma / \sqrt{N}} \xrightarrow{d} \mathcal{N}(0, 1)$ (CLT); 95% Wald CI: $\bar X_N \pm 1.96 \hat\sigma/\sqrt{N}$ (for binary $p$, $\hat\sigma = \sqrt{\hat p(1-\hat p)}$).

**Example:**
```python
import math
for N in (100, 400, 1000, 10000):  # worst-case binary p=0.5
    se = math.sqrt(0.25 / N)
    print(f"N={N:<5}: SE={se:.4f}, 95% CI +- {1.96*se*100:.2f} pp")
# N=100  : SE=0.0500, 95% CI +- 9.80 pp  | N=400  : +- 4.90 pp
# N=1000 : SE=0.0158, 95% CI +- 3.10 pp  | N=10000: +- 0.98 pp
# 10/10 passes: Wald collapses to [1.000, 1.000] vs Wilson [0.722, 1.000]
n, k, z = 10, 10, 1.96; ph = k / n; d = 1 + z**2 / n
c = (ph + z**2 / (2*n)) / d
h = z * math.sqrt(ph*(1-ph)/n + z**2 / (4*n**2)) / d
print(f"Wilson: [{c-h:.3f}, {c+h:.3f}]")  # [0.722, 1.000]
```

**Gotchas & Edge Cases:**
- **Benchmarks are noisy at small $N$:** At $p = 0.5$, a 100-item eval has a 95% CI half-width of **`±9.80 pp`**, and even 1,000 items gives `±3.10 pp`. Reporting a "+1.2% gain" on a 400-question benchmark without paired testing or CIs is pure noise.
- **Wald CI collapses at $p \in \lbrace 0, 1 \rbrace$:** On `10/10` successes (or `0/10`), $\hat p(1-\hat p) = 0$, giving the absurd interval `[1.000, 1.000]`. Use the Wilson score interval (`[0.722, 1.000]`) or Clopper-Pearson exact CI for small $N$ or extreme rates.
- **Correlated samples inflate effective $N$:** Evaluating $m = 8$ rollouts per prompt with intra-prompt correlation $\rho = 0.5$ has design effect $1 + (m-1)\rho = 4.5$, cutting effective sample size to `22.2%` of total rollouts! Always cluster/bootstrap at the **prompt** level, not the rollout level.
- **Infinite-variance tails break CLT:** Heavy-tailed losses, latency spikes, or Cauchy ratios violate finite variance; $\bar X_N$ converges slower than $1/\sqrt{N}$ or never converges at all.
- **CI interpretation trap:** A 95% CI does **not** mean "95% probability the true $\mu$ lies inside this fixed interval"; it means 95% of intervals constructed this way across repeated experiments cover $\mu$.
- **Unpaired vs paired CIs:** Comparing Model A and Model B on the *same* prompts should use the variance of per-prompt differences $d_i = s_A(x_i) - s_B(x_i)$ (McNemar / paired bootstrap), which cancels prompt-difficulty variance and gives much tighter CIs.
- **Multiple comparisons & p-hacking:** Picking the best checkpoint out of 20 at $\alpha = 0.05$ yields a probability of at least one false positive of $1 - 0.95^{20} \approx$ 64%. Apply Bonferroni/FDR correction or evaluate the chosen checkpoint on a fresh held-out split.

**See:** [Expectation, Variance, and Covariance](#expectation-variance-and-covariance) · [Jensens Inequality and Concentration Bounds](#jensens-inequality-and-concentration-bounds) · [Monte Carlo and Importance Sampling](#monte-carlo-and-importance-sampling) · [Taylor Expansion and Lipschitz Smoothness](calculus_autodiff.md#taylor-expansion-and-lipschitz-smoothness) · **Learn more:** [Central limit theorem – Wikipedia](https://en.wikipedia.org/wiki/Central_limit_theorem) · [Seeing Theory](https://seeing-theory.brown.edu/)

---

### Jensens Inequality and Concentration Bounds

**What:** Jensen's inequality relates the expectation of a convex (or concave) function to the function of the expectation. Concentration bounds (Markov, Chebyshev, Hoeffding, Bernstein) give non-asymptotic, finite-sample upper bounds on the probability that a random variable deviates from its mean.

**Why/When:** Jensen's inequality derives the ELBO in VAEs, non-negativity of KL divergence (Gibbs' inequality), and the log-sum-exp / perplexity relationship. Concentration bounds underpin PAC generalization bounds, bandit UCB bonuses ([Epsilon-Greedy, UCB, and Thompson Sampling](../06_rl/exploration_rewards.md#epsilon-greedy-ucb-and-thompson-sampling)), and distribution-free eval guarantees.

**Key eq:** Convex $\varphi$: $\varphi(\mathbb{E}[X]) \le \mathbb{E}[\varphi(X)]$ (flips for concave $\varphi$); Markov ($X \ge 0$): $P(X \ge t) \le \frac{\mathbb{E}[X]}{t}$; Chebyshev: $P(\lvert X - \mu \rvert \ge t) \le \frac{\sigma^2}{t^2}$; Hoeffding (i.i.d. $X_i \in [a_i, b_i]$): $P(\lvert \bar X_N - \mu \rvert \ge \epsilon) \le 2\exp\left(-\frac{2N^2\epsilon^2}{\sum_i (b_i - a_i)^2}\right)$.

**Example:**
```python
import math, numpy as np
x = np.array([1.0, 9.0])  # log concave, exp convex
print(round(float(np.mean(np.log(x))), 4), "<=", round(math.log(x.mean()), 4))  # 1.0986 <= 1.6094
print(round(float(np.mean(np.exp(x))), 2), ">=", round(math.exp(x.mean()), 2))  # 4052.9 >= 148.41
# Hoeffding for X_i in [0, 1], eps=0.05:
for N in (100, 738, 1000):
    print(f"N={N:<4}: bound={2*math.exp(-2*N*0.05**2):.4f}")
# N=100 : 1.2131 (vacuous > 1!) | N=738 : 0.0499 | N=1000: 0.0135
print("CLT N (p=0.5, hw=0.05):", math.ceil(1.96**2 * 0.25 / 0.05**2))  # 385
# P(X >= 5), X >= 0, mu=1, std=2: Markov 1/5 = 0.20 vs Chebyshev P(|X-1|>=4) <= 4/16 = 0.25
```

**Gotchas & Edge Cases:**
- **Convex vs concave sign flip:** Reversing the inequality direction is the #1 derivation error. Quick sanity check on $\lbrace 1, 9 \rbrace$: `exp` is convex (`4052.9 >= 148.41`), `log` is concave (`1.0986 <= 1.6094`). Because `ELBO` applies Jensen to concave $\log$, $\log p(x) \ge \mathrm{ELBO}$ is a **lower** bound; applying it to convex $-\log$ flips it to an upper bound.
- **Vacuous bounds > 1:** Probability bounds are capped at `1.0`. Hoeffding at $N = 100, \epsilon = 0.05$ returns `1.2131`, which tells you nothing; you need $N = 738$ for $\delta = 0.05$ (nearly **2x** the CLT requirement of `385`).
- **Hoeffding ignores low variance:** Hoeffding assumes worst-case variance $(b - a)^2 / 4$. When actual variance is tiny (e.g., `0.01` on `[0, 1]` at $N = 1000, \epsilon = 0.05$), Bernstein's bound drops to `< 1e-6` while Hoeffding stays at `0.0135`.
- **Two-sided vs one-sided factor of 2:** One-sided Hoeffding $P(\bar X - \mu \ge \epsilon) \le e^{-2N\epsilon^2/(b-a)^2}$ has no leading `2`; two-sided adds it (via union bound). Losing or duplicating it breaks bandit confidence widths and $\log(2/\delta)$ sizing.
- **Forgetting range $(b - a)^2$:** Hoeffding scales quadratically with the range! Plugging rewards in `[-1, 1]` ($b - a = 2$) into the `[0, 1]` formula overstates confidence by a factor of `4` in the exponent. Unbounded Gaussians need sub-Gaussian norms instead.
- **Independence is required for Hoeffding:** Dependent samples (token-level losses in a document, RL trajectory steps) violate the i.i.d. assumption; use martingale bounds (Azuma-Hoeffding) or effective sample size.
- **Jensen gap in log-expected loss:** $\mathbb{E}[\log \hat p]$ (negative cross-entropy) $\le \log \mathbb{E}[\hat p]$, and $\exp(\mathbb{E}[\mathrm{NLL}]) \le \mathbb{E}[\exp(\mathrm{NLL})]$. Minimizing expected perplexity is **not** equivalent to minimizing cross-entropy.

**See:** [Convexity and Global Optima](calculus_autodiff.md#convexity-and-global-optima) · [KL Divergence](information_theory.md#kl-divergence) · [LLN, CLT, and Confidence Intervals](#lln-clt-and-confidence-intervals) · [Perplexity](information_theory.md#perplexity) · **Learn more:** [Jensen's inequality – Wikipedia](https://en.wikipedia.org/wiki/Jensen%27s_inequality) · [Hoeffding's inequality – Wikipedia](https://en.wikipedia.org/wiki/Hoeffding%27s_inequality)

---

### Bias-Variance Tradeoff

**What:** Expected squared test error decomposes into three additive parts: squared **bias** (systematic mismatch between the average predictor and truth), **variance** (sensitivity of the predictor to finite training-set fluctuations), and **irreducible noise** $\sigma^2$.

**Why/When:** Explains why regularization (ridge, weight decay, dropout, ensembling) lowers test error by trading small bias for larger variance reduction—and guides diagnosis of underfitting vs overfitting ([Bias-Variance and Model Complexity](../01_classic_ml/ml_fundamentals.md#bias-variance-and-model-complexity), [Double Descent and Interpolation](../02_deep_learning/training_dynamics.md#double-descent-and-interpolation)).

**Key eq:**

$$
\mathbb{E}_{\mathcal{D}, y}\left[(y - \hat f_{\mathcal{D}}(x))^2\right] = \underbrace{\left(\mathbb{E}_{\mathcal{D}}[\hat f_{\mathcal{D}}(x)] - f^{\ast}(x)\right)^2}_{\text{Bias}^2} + \underbrace{\mathbb{E}_{\mathcal{D}}\left[(\hat f_{\mathcal{D}}(x) - \mathbb{E}_{\mathcal{D}}[\hat f_{\mathcal{D}}(x)])^2\right]}_{\text{Variance}} + \sigma^2
$$

**Example:**
```python
# 1D ridge shrinkage: y ~ N(theta, sigma^2), theta=2.0, sigma^2=1.0, n=1
# w_hat = y / (1 + lam) -> bias = -lam*theta/(1+lam), var = sigma^2/(1+lam)^2
theta, sigma2 = 2.0, 1.0
for lam in (0.0, 0.25, 0.5, 1.0):
    bias = -lam * theta / (1 + lam)
    var = sigma2 / (1 + lam) ** 2
    print(f"lam={lam:<4}: bias^2={bias**2:.4f}, var={var:.4f}, MSE={bias**2+var:.4f}")
# lam=0.0 : bias^2=0.0000, var=1.0000, MSE=1.0000
# lam=0.25: bias^2=0.1600, var=0.6400, MSE=0.8000  <- optimal (sigma^2/theta^2)!
# lam=0.5 : bias^2=0.4444, var=0.4444, MSE=0.8889
# lam=1.0 : bias^2=1.0000, var=0.2500, MSE=1.2500
```

**Gotchas & Edge Cases:**
- **Holds strictly for squared error, not 0-1 / CE loss:** For 0-1 classification error, variance can actually *help* when the mean prediction is on the wrong side of the decision boundary (e.g., making an incorrect decision sometimes flips to right). Generalized decompositions exist for Bregman divergences (KL/CE), not the plain MSE formula.
- **Double descent breaks the naive U-curve:** Overparameterized neural networks near the interpolation threshold ($p \approx N$) spike in variance, then **drop** again as $p \gg N$ due to implicit minimum-norm bias of SGD. Parameter count alone does not measure effective complexity.
- **Ensembling cuts variance, not bias:** Averaging $M$ independent models multiplies variance by $1/M$ while leaving bias unchanged; averaging $M$ strongly correlated models (correlation $\rho$) only reduces variance to $\rho\sigma^2 + \frac{1-\rho}{M}\sigma^2$. Boosting targets bias instead.
- **No model beats irreducible noise $\sigma^2$:** On stochastic targets or noisy labels, training loss below $\sigma^2$ means the model is memorizing label noise (pure variance blowup). Estimate the Bayes floor first before chasing model capacity.
- **Train error cannot separate bias from noise:** High train and test error can be high bias (underfitting) *or* high $\sigma^2$; low train error and high test error signals high variance (or data/distribution shift!). Always compare against a human/Bayes baseline and a learning curve over $N$.
- **Regularization tuning shifts with $N$:** Optimal ridge penalty $\lambda^{\ast} \propto \sigma^2 / \Vert \theta \Vert^2$ decreases relative to data loss as $N$ grows, so hyperparameters tuned on a 10% subset over-regularize at full scale.
- **Distribution shift is neither classical bias nor variance:** The decomposition assumes train and test come from the **same** $P(x, y)$. Out-of-distribution degradation cannot be fixed solely by more in-distribution data.

**See:** [Expectation, Variance, and Covariance](#expectation-variance-and-covariance) · [MLE and MAP](#mle-and-map) · [Linear Systems, Least Squares, and Pseudoinverse](linear_algebra.md#linear-systems-least-squares-and-pseudoinverse) · [Orthogonal Projections](linear_algebra.md#orthogonal-projections) · **Learn more:** [Bias–variance tradeoff – Wikipedia](https://en.wikipedia.org/wiki/Bias%E2%80%93variance_tradeoff)
