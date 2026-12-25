# Information Theory
> Scope: Surprisal, entropy, cross-entropy, KL/JS/TV/Wasserstein, MI/PMI, DPI/Pinsker, perplexity, and Fisher information · **Related:** [README.md](README.md) · [linear_algebra.md](linear_algebra.md) · [calculus_autodiff.md](calculus_autodiff.md) · [probability_stats.md](probability_stats.md) · **Source:** HG Appendix A + broader math

---

### Surprisal and Bits vs Nats

**What:** Surprisal (self-information) $I(x) = -\log p(x)$ quantifies how unexpected outcome $x$ is—zero for a certain event ($p = 1$) and infinite for an impossible one ($p = 0$). Using $\log_2$ yields **bits**; using $\ln$ yields **nats** (the ML library default).

**Why/When:** Next-token cross-entropy loss is literally the average surprisal of ground-truth tokens, bits-per-byte (BPB) compares tokenizers fairly, and surprise signals anomaly detection, compression bounds, and exploration bonuses.

**Key eq:** $I(x) = -\log p(x)$; $I_{\mathrm{bits}}(x) = -\log_2 p(x) = \frac{I_{\mathrm{nats}}(x)}{\ln 2}$; $1\text{ nat} = \log_2 e \approx 1.4427\text{ bits}$, $1\text{ bit} = \ln 2 \approx 0.6931\text{ nats}$.

**Example:**
```python
import math
for p in (1.0, 0.5, 0.1, 0.01, 1 / 32000):
    print(f"p={p:<9.6g}: {math.log(1 / p):6.4f} nats | {math.log2(1 / p):6.4f} bits")
# p=1        : 0.0000 nats | 0.0000 bits
# p=0.5      : 0.6931 nats | 1.0000 bits
# p=0.1      : 2.3026 nats | 3.3219 bits
# p=0.01     : 4.6052 nats | 6.6439 bits
# p=3.125e-05: 10.3735 nats | 14.9658 bits
print(round(1 / math.log(2), 4), round(math.log(2), 4))  # 1.4427 0.6931
```

**Gotchas & Edge Cases:**
- **Silent bits vs nats mismatch:** `torch.log`, `np.log`, and `F.cross_entropy` return **nats**, while information-theory textbooks and BPB papers report **bits**. Mixing bases shifts losses, entropies, KL penalties, and Pinsker constants by a factor of `1.4427` or `0.6931`.
- **Additivity requires independence:** $I(x, y) = I(x) + I(y)$ holds only when $x \perp y$. Adding token surprisals in a language model gives the true sequence surprisal only because you use the *conditional* factors $p(x_t \mid x_{\lt t})$, not marginals.
- **Unbounded spike at $p \to 0$:** A single mispredicted token with $p = 0$ gives `I(x) = +inf`, destroying the entire batch loss; clamping probabilities at `1e-12` caps surprisal at `27.63` nats (`39.86` bits) while breaking exact gradient linearity at tiny $p$.
- **Bits-per-byte vs nats-per-token:** Never confuse per-token loss with per-character or per-byte compression rate—divide total sequence loss (in bits) by exact UTF-8 byte length for BPB.
- **Base-10 hartleys appear in decibels/telecom:** `log10` produces hartleys/bans (`1 ban = 3.3219 bits`); check library names (`log`, `log2`, `log10`) before comparing numbers across repos.
- **Surprisal of a continuous density can be negative:** Because a PDF can exceed `1.0`, $-\log f(x)$ can be negative and depends on coordinate units. Only discrete surprisal satisfies $I(x) \ge 0$.

**See:** [Shannon Entropy](#shannon-entropy) · [Perplexity](#perplexity) · [Log-Space Arithmetic and Log-Sum-Exp](calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) · **Learn more:** [Visual Information Theory – Chris Olah](https://colah.github.io/posts/2015-09-Visual-Information/)

---

### Shannon Entropy

**What:** Shannon entropy $H(P)$ is the expected surprisal of a discrete random variable—the average uncertainty (or minimum average code length) of draws from $P$. It equals $0$ for a deterministic point mass and peaks at $\log V$ for a uniform distribution over $V$ outcomes.

**Why/When:** Entropy bonuses (${\alpha_{\mathrm{ent}} H(\pi_\theta)}$) prevent premature policy collapse in RL (PPO, SAC), monitor LLM decoding diversity/temperature, measure label ambiguity, and bound lossless compression limits ([Quantization Fundamentals](../04_llm_training/compression.md#quantization-fundamentals)).

**Key eq:** $H(P) = -\sum_{x \in \mathcal{X}} p(x) \log p(x) = \mathbb{E}_{X \sim P}[-\log p(X)]$; bounds $0 \le H(P) \le \log \lvert \mathcal{X} \rvert$; convention $0 \log 0 = 0$.

**Example:**
```python
import math, numpy as np, torch
def H_nats(p):
    p = np.asarray(p, float); nz = p[p > 0]
    return float(-np.sum(nz * np.log(nz)))
print(round(H_nats([0.5, 0.5]) / math.log(2), 4), "bits")  # 1.0 bits
print(round(H_nats([0.9, 0.1]) / math.log(2), 4), "bits")  # 0.469 bits
print(H_nats([1.0, 0.0]), round(math.log(32000), 4))       # -0.0, 10.3735 nats
print(0.0 * float("-inf"))                                 # nan!
p = torch.tensor([0.0, 1.0], requires_grad=True)
torch.special.entr(p).sum().backward()
print(torch.special.entr(torch.tensor([1.0, 0.0])).tolist(), p.grad.tolist())
# [-0.0, 0.0] [inf, -1.0]  <- finite forward, inf grad at p=0!
```

**Gotchas & Edge Cases:**
- **`0 * log(0) = NaN` in IEEE-754:** Mathematically $\lim_{p\to 0^+} p \log p = 0$, but floating-point computes `0.0 * (-inf) = NaN`, poisoning the entire batch loss on any one-hot or masked distribution.
- **`xlogy` and `special.entr` fix forward, NOT backward at `p = 0`:** Verified in PyTorch 2.10: `torch.special.entr([0., 1.])` returns `[0., 0.]` but its gradient is `[inf, -1.0]`, and `torch.xlogy(p, p)` has gradient `[nan, 1.0]`! Always compute entropy from **logits** (`log_p = F.log_softmax(z, -1); -(log_p.exp() * log_p).sum(-1)`) or clamp/mask the **input**.
- **`torch.where` still propagates `NaN` gradients:** `torch.where(p > 0, p * torch.log(p), 0)` yields `NaN` grads because autograd differentiates the unselected `log(0)` branch (`grad = [nan, 1.0]` for `[0.0, 1.0]`). Clamp inside `log` or use `log_softmax`.
- **Discrete entropy is NOT invariant to merging outcomes:** Grouping two categories strictly decreases (or preserves) $H(P)$, while splitting one increases it; it *is* invariant to bijective relabeling of outcomes.
- **Unnormalized probabilities give garbage:** Passing logits or truncated top-k probabilities without renormalizing can yield negative "entropies" or values above $\log V$. Renormalize after top-k/top-p truncation.
- **Finite-sample entropy estimators are biased downward:** Plugging empirical histogram frequencies $\hat p$ into $-\sum \hat p \log \hat p$ systematically underestimates true entropy $H(P)$ (Miller-Madow bias $\approx \frac{V-1}{2N}$ nats), especially when $V$ is large relative to $N$.
- **Entropy regularization sign:** In maximization objectives (RL return), **add** $+\alpha_{\mathrm{ent}} H(\pi)$; in minimization losses, **add** $-\alpha_{\mathrm{ent}} H(\pi)$ (i.e., subtract ${\alpha_{\mathrm{ent}} H(\pi)}$). Flipping the sign actively collapses the policy to deterministic actions!

**See:** [Surprisal and Bits vs Nats](#surprisal-and-bits-vs-nats) · [Differential Entropy](#differential-entropy) · [Softmax and Temperature](probability_stats.md#softmax-and-temperature) · [Lagrange Multipliers and KKT](calculus_autodiff.md#lagrange-multipliers-and-kkt) · [Cross-Entropy](#cross-entropy) · **Learn more:** [Entropy (information theory) – Wikipedia](https://en.wikipedia.org/wiki/Entropy_(information_theory)) · [Visual Information Theory – Chris Olah](https://colah.github.io/posts/2015-09-Visual-Information/)

---

### Differential Entropy

**What:** Differential entropy $h(X)$ extends Shannon entropy to continuous variables by replacing the sum with an integral over a PDF $f(x)$. Unlike discrete entropy, $h(X)$ can be **negative**, shifts under coordinate rescaling, and is not a direct measure of absolute uncertainty without a reference scale.

**Why/When:** Sets the entropy term of continuous RL policies (squashed Gaussian SAC), bounds VAE latent information, and identifies maximum-entropy priors (Gaussian for fixed variance, Exponential for fixed positive mean, Uniform for bounded intervals).

**Key eq:** $h(X) = -\int f(x) \log f(x)\ dx$; Gaussian $h(\mathcal{N}(\mu, \sigma^2)) = \frac{1}{2}\log(2\pi e \sigma^2)$; scaling $h(aX + b) = h(X) + \log \lvert a \rvert$; multivariate $h(AX) = h(X) + \log \lvert \det A \rvert$.

**Example:**
```python
import math, torch
for s in (0.01, 0.1, 1.0, 10.0):
    h = torch.distributions.Normal(0.0, s).entropy().item()
    print(f"N(0, {s:<4}): h = {h:7.4f} nats")
# N(0, 0.01): h = -3.1862 nats  (negative!)
# N(0, 0.1 ): h = -0.8836 nats  (diff from s=1 is ln(0.1) = -2.3026)
# N(0, 1.0 ): h =  1.4189 nats
# N(0, 10.0): h =  3.7215 nats
for a in (0.25, 1.0, 4.0):  # Uniform(0, a): h = ln(a)
    print(f"Uniform(0, {a:<4}): h = {math.log(a):7.4f} nats")
# Uniform(0, 0.25): -1.3863 | Uniform(0, 1.0): 0.0000 | Uniform(0, 4.0): 1.3863
```

**Gotchas & Edge Cases:**
- **Can be negative and unbounded below:** Whenever $f(x) \gt 1$ over most of its support, $h(X) \lt 0$ (`-3.1862` nats for $\mathcal{N}(0, 0.01^2)$, `-1.3863` for ${\mathrm{Uniform}(0, 0.25)}$). In SAC, subtracting a fixed target entropy $\bar H = -\dim(\mathcal{A})$ accounts for this, whereas clamping entropy to `>= 0` breaks continuous RL.
- **Unit/scale dependence:** Measuring meters instead of millimeters shifts $h(X)$ by $\ln(0.001) = -6.9078$ nats with zero change in actual information. Never compare raw $h(X)$ across differently scaled targets or features!
- **Diverges to $-\infty$ as $\sigma \to 0$:** Because $h \to -\infty$ as $\sigma \to 0$, the entropy term has no floor: a collapsing policy makes $\alpha_{\mathrm{ent}} h(\pi)$ arbitrarily negative and $\log\sigma$ heads to `-inf`/`NaN`. Clamp $\log\sigma$ (SAC implementations typically use $[-20, 2]$).
- **Nonlinear transforms need the Jacobian term:** For $Y = g(X)$ (like `tanh`-squashed actions in SAC), $h(Y) = h(X) + \mathbb{E}[\log \lvert \det J_g(X) \rvert]$. Omitting the `log(1 - tanh(u)^2)` correction silently mis-weights exploration.
- **Discretization gap:** Quantizing a continuous $X$ to bin width $\Delta$ gives discrete entropy $H(X^\Delta) \approx h(X) + \log(1/\Delta)$, which blows up as $\Delta \to 0$ even though $h(X)$ stays finite.
- **KL and MI survive, $h(X)$ doesn't:** Unlike $h(X)$, both $D_{\mathrm{KL}}(P \Vert Q)$ and $I(X; Y)$ are invariant to smooth invertible reparameterizations because the Jacobian factors cancel!

**See:** [Shannon Entropy](#shannon-entropy) · [PMF, PDF, and CDF](probability_stats.md#pmf-pdf-and-cdf) · [Core ML Distributions](probability_stats.md#core-ml-distributions) · [Trace, Determinant, and Invertibility](linear_algebra.md#trace-determinant-and-invertibility) · [KL Divergence](#kl-divergence) · **Learn more:** [Differential entropy – Wikipedia](https://en.wikipedia.org/wiki/Differential_entropy)

---

### Cross-Entropy

**What:** Cross-entropy $H(P, Q)$ is the expected surprisal of samples drawn from true distribution $P$ when scored under model distribution $Q$. It equals the true data entropy plus the forward KL divergence, so minimizing $H(P, Q)$ with respect to $Q$ is identical to minimizing $D_{\mathrm{KL}}(P \Vert Q)$.

**Why/When:** The universal supervised and pre-training loss: next-token prediction in LLMs (one-hot target reduces to ${-\log q_\theta(x^{\ast})}$), multi-class classification, binary classification (`BCEWithLogitsLoss`), and distillation against soft teacher targets.

**Key eq:** $H(P, Q) = -\sum_x p(x)\log q(x) = H(P) + D_{\mathrm{KL}}(P \Vert Q)$; one-hot target $y$: $H(y, q) = -\log q_y$; gradient w.r.t. logits $z$: $\nabla_z H(p, \mathrm{softmax}(z)) = \mathrm{softmax}(z) - p$.

**Example:**
```python
import math, numpy as np, torch, torch.nn.functional as F
p, q = np.array([0.7, 0.2, 0.1]), np.array([0.4, 0.4, 0.2])
Hp = -np.sum(p * np.log(p)); kl = np.sum(p * np.log(p / q))
print(round(Hp + kl, 4), round(-np.sum(p * np.log(q)), 4))  # 0.9856 == 0.9856
# Double-softmax trap: F.cross_entropy expects LOGITS, not probs!
z, y = torch.tensor([[5.0, 0.0, 0.0]]), torch.tensor([0])
print(round(F.cross_entropy(z, y).item(), 4))                      # 0.0134 (good)
print(round(F.cross_entropy(torch.softmax(z, -1), y).item(), 4))   # 0.5599 (bad!)
print(round(F.cross_entropy(torch.tensor([[1.,0.,0.]]), y).item(), 4))  # 0.5514 floor!
# Label smoothing eps=0.1, K=3 raises irreducible minimum to H(p_ls):
pls = np.array([0.9 + 0.1/3, 0.1/3, 0.1/3])
print("LS min CE:", round(-np.sum(pls * np.log(pls)), 4))  # 0.2911 nats
```

**Gotchas & Edge Cases:**
- **`CrossEntropyLoss` double-softmax bug:** `nn.CrossEntropyLoss` / `F.cross_entropy` fuse `log_softmax` + `NLLLoss` on **raw logits**. Passing probabilities silently double-softmaxes: even a *perfect* one-hot prediction `[1, 0, 0]` gets stuck at loss **`0.5514`** (never `0`!) and crushes gradient norms (`0.01033` vs `0.01629` at logits `[5, 0, 0]`).
- **PyTorch loss family confusion:** `CrossEntropyLoss` = logits + class idx (or soft probs); `NLLLoss` = **log-probs**; `BCEWithLogitsLoss` = raw logits; `BCELoss` = **probs**. Mixing any pair silently trains badly or produces `NaN`.
- **Class axis in 3D tensors:** For `[B, C, T]` PyTorch expects class dimension at **`dim=1`**, NOT the last dim `[B, T, C]`! LLM code must flatten to `[B*T, V]` (or permute) before calling `F.cross_entropy`.
- **Label smoothing raises the loss floor:** With $\epsilon_{\mathrm{ls}} = 0.1$ and $K = 3$, the minimum achievable CE is `H(p_ls) = 0.2911` nats (not `0`). Comparing raw smoothed train loss directly against unsmoothed val loss confuses the floor shift with overfitting.
- **`ignore_index=-100` & empty-batch `NaN`:** If every token in a microbatch is masked to `-100` (common in padded SFT or assistant-only masking), `F.cross_entropy(..., reduction='mean')` divides `0 / 0` and returns **`NaN`**. Guard against zero valid tokens or divide manually by global valid token count in gradient accumulation!
- **Gradient-accumulation dilution bug:** Averaging microbatch `mean` losses when microbatches have unequal valid-token counts over-weights short sequences. Sum losses (`reduction='sum'`) and divide once by total valid tokens across the global step.
- **Label noise & asymmetric penalty:** Because $H(P, Q)$ contains $D_{\mathrm{KL}}(P \Vert Q)$, predicting $q = 0$ on a single mislabeled example incurs infinite loss (and maximum gradient $\Vert p - q \Vert$). Label smoothing or focal loss mitigates gradient dominance by outliers.
- **Base mismatch & target dtype:** Integer class targets must be `torch.long` (`int64`); soft targets must be float matching logits and sum to `1`. Note `H(P, Q)` is in **nats** in PyTorch/NumPy.

**See:** [KL Divergence](#kl-divergence) · [Perplexity](#perplexity) · [Log Loss and Multi-Class Scoring](../01_classic_ml/metrics.md#log-loss-and-multi-class-scoring) · [Loss Functions in Deep Learning](../02_deep_learning/nn_basics.md#loss-functions-in-deep-learning) · [Language Modeling Head](../03_transformers/prediction_heads.md#language-modeling-head) · [Softmax and Temperature](probability_stats.md#softmax-and-temperature) · [Jacobian and Matrix Calculus](calculus_autodiff.md#jacobian-and-matrix-calculus) · [Log-Space Arithmetic and Log-Sum-Exp](calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) · [MLE and MAP](probability_stats.md#mle-and-map) · **Learn more:** [Cross-entropy – Wikipedia](https://en.wikipedia.org/wiki/Cross-entropy) · [Visual Information Theory – Chris Olah](https://colah.github.io/posts/2015-09-Visual-Information/)

---

### KL Divergence

**What:** Kullback–Leibler (KL) divergence $D_{\mathrm{KL}}(P \Vert Q)$ measures the expected excess surprisal when encoding draws from $P$ using code $Q$ instead of $P$. It is non-negative and zero iff $P = Q$ almost everywhere, **but asymmetric** and fails the triangle inequality, so it is not a metric.

**Why/When:** Forward KL $D_{\mathrm{KL}}(P_{\mathrm{data}} \Vert Q_\theta)$ is MLE / SFT / distillation; reverse KL $D_{\mathrm{KL}}(\pi_\theta \Vert \pi_{\mathrm{ref}})$ is the standard RLHF/PPO/DPO anchor keeping the policy near the reference model, and the VAE regularization term against $\mathcal{N}(0, I)$.

**Key eq:** $D_{\mathrm{KL}}(P \Vert Q) = \mathbb{E}_ {x \sim P}\left[\log \frac{p(x)}{q(x)}\right] = H(P, Q) - H(P) \ge 0$; Gaussian $D_{\mathrm{KL}}(\mathcal{N}(\mu_1, \sigma_1^2) \Vert \mathcal{N}(\mu_2, \sigma_2^2)) = \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac{1}{2}$.

**Example:**
```python
import math, numpy as np, torch, torch.nn.functional as F
p, q = np.array([0.7, 0.2, 0.1]), np.array([0.4, 0.4, 0.2])
print(round(np.sum(p * np.log(p / q)), 4), round(np.sum(q * np.log(q / p)), 4))  # 0.1838 vs 0.1920
# F.kl_div(input=log_Q, target=P) computes D_KL(P || Q)!
pt, qt = torch.tensor(p).unsqueeze(0), torch.tensor(q).unsqueeze(0)  # 2D [B, C]!
print(round(F.kl_div(qt.log(), pt, reduction="batchmean").item(), 4))  # 0.1838
print(round(F.kl_div(qt.log()[0], pt[0], reduction="batchmean").item(), 4))  # 0.0613 WRONG!
# Schulman KL estimators for D_KL(q||p) = 0.125 (x~q=N(0,1), p=N(0.5,1)):
rng = np.random.default_rng(0); x = rng.normal(0, 1, 50000)
lr = -0.5 * (x - 0.5)**2 + 0.5 * x**2; r = np.exp(lr)
for name, e in [("k1", -lr), ("k2", 0.5 * lr**2), ("k3", (r - 1) - lr)]:
    print(f"{name}: mean={e.mean():.4f} var={e.var():.3f}")  # k3 unbiased & low var!
```

**Gotchas & Edge Cases:**
- **Forward vs reverse KL behavior (swap destroys training):** Forward $D_{\mathrm{KL}}(P \Vert Q)$ (expectation under data $P$) is **mass-covering / mean-seeking**—it pays $+\infty$ if $Q(x) = 0$ where $P(x) \gt 0$, forcing $Q$ to spread across all modes. Reverse $D_{\mathrm{KL}}(Q \Vert P)$ (expectation under model $Q$) is **mode-seeking / zero-forcing**—it ignores modes of $P$ where $Q(x) = 0$ and locks sharply onto one mode.
- **PyTorch `F.kl_div` argument order & `log` trap:** `F.kl_div(input, target)` computes $D_{\mathrm{KL}}(\text{target} \Vert \text{input})$—**reversed** from the math notation! Moreover, `input` must be **log-probs**, and `target` is probs unless `log_target=True`.
- **`reduction='mean'` vs `'batchmean'` AND 1D trap:** `reduction='mean'` divides by `B * C` instead of `B` (emitting a warning). Worse, verified in PyTorch 2.10: `reduction='batchmean'` on a **1D** tensor `[C]` divides by `C` (`0.0613` instead of `0.1838`!)—always pass 2D `[B, C]` or use `reduction='sum'`.
- **Infinite penalty on disjoint support:** If $p(x) \gt 0$ and $q(x) = 0$, $D_{\mathrm{KL}}(P \Vert Q) = +\infty$. For example, $D_{\mathrm{KL}}(\mathcal{N}(0, 1) \Vert \mathcal{N}(0, 2^2)) = 0.3181$ vs reverse `0.8069`—already huge asymmetry even with full support!
- **Negative single-sample KL estimators in RLHF:** The naive unbiased estimator $k_1 = \log q(x) - \log p(x) = -\log r$ can be **negative** for individual samples and has high variance (`0.251` vs `0.035` in our check). Schulman's $k_3 = (r - 1) - \log r$ is **both unbiased and guaranteed $\ge 0$** (use `torch.expm1(lr) - lr` for precision near `0`).
- **Sampled-token vs full-vocab KL:** Estimating $D_{\mathrm{KL}}(\pi_\theta \Vert \pi_{\mathrm{ref}})$ only over *sampled* tokens from $\pi_\theta$ misses unsampled vocabulary tails (high variance); when logits fit in memory, compute exact per-position sum $\sum_v \pi_\theta(v)(\log\pi_\theta(v) - \log\pi_{\mathrm{ref}}(v))$ in FP32.
- **Not a distance metric:** Fails symmetry (${D_{\mathrm{KL}}(P \Vert Q) \neq D_{\mathrm{KL}}(Q \Vert P)}$) and the triangle inequality; never plug raw KL into metric-space clustering or k-NN.

**See:** [Cross-Entropy](#cross-entropy) · [JS Divergence, TV, and Wasserstein](#js-divergence-tv-and-wasserstein) · [Data Processing and Pinskers Inequalities](#data-processing-and-pinskers-inequalities) · [MLE and MAP](probability_stats.md#mle-and-map) · [Lagrange Multipliers and KKT](calculus_autodiff.md#lagrange-multipliers-and-kkt) · [Taylor Expansion and Lipschitz Smoothness](calculus_autodiff.md#taylor-expansion-and-lipschitz-smoothness) · [Jensens Inequality and Concentration Bounds](probability_stats.md#jensens-inequality-and-concentration-bounds) · **Learn more:** [Kullback–Leibler divergence – Wikipedia](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence)

---

### JS Divergence, TV, and Wasserstein

**What:** Alternative ways to compare distributions when KL breaks on disjoint supports: **Jensen–Shannon (JS)** symmetrizes and bounds KL via the mixture $M = \frac{1}{2}(P+Q)$; **Total Variation (TV)** measures the maximum probability gap across any event; **Wasserstein-1 ($W_1$ / Earth Mover's)** measures minimum transport cost across the ground metric.

**Why/When:** JS underlies the original GAN objective ([GAN Minimax Objective and JS Divergence](../11_generative_models/gans.md#gan-minimax-objective-and-js-divergence)); TV bounds distribution shift and RL advantage error ([TRPO and Proximal Policy Optimization](../06_rl/policy_gradients.md#trpo-and-proximal-policy-optimization)); Wasserstein fixes vanishing gradients on non-overlapping manifolds (WGAN, optimal transport, generative evaluation).

**Key eq:** $D_{\mathrm{JS}}(P \Vert Q) = \frac{1}{2}D_{\mathrm{KL}}(P \Vert M) + \frac{1}{2}D_{\mathrm{KL}}(Q \Vert M)$ ($M = \frac{P+Q}{2}$); $\mathrm{TV}(P, Q) = \frac{1}{2}\sum_x \lvert p(x) - q(x) \rvert$; $W_1(P, Q) = \sup_{\Vert f \Vert_L \le 1} \lvert \mathbb{E}_P[f] - \mathbb{E}_Q[f] \rvert$ (1D: $\int \lvert F_P(x) - F_Q(x) \rvert\ dx$).

**Example:**
```python
import math, numpy as np
p, q = np.array([0.8, 0.2]), np.array([0.2, 0.8])
m = 0.5 * (p + q)
js_nats = 0.5 * (np.sum(p * np.log(p / m)) + np.sum(q * np.log(q / m)))
tv = 0.5 * np.sum(np.abs(p - q))
print(f"JS={js_nats:.4f} nats ({js_nats/math.log(2):.4f} bits), TV={tv:.4f}")
# JS=0.1927 nats (0.2781 bits), TV=0.6000
# 1D W1 depends on ground metric!
print("W1 on {0,1}:", round(float(np.sum(np.abs(np.cumsum(p) - np.cumsum(q)))), 4))    # 0.6
print("W1 on {0,10}:", round(float(10 * np.sum(np.abs(np.cumsum(p) - np.cumsum(q)))), 4)) # 6.0
# Disjoint deltas delta_0 vs delta_5:
# KL = inf | JS = 0.6931 nats (1.0 bit) | TV = 1.0 | W1 = 5.0
```

**Gotchas & Edge Cases:**
- **JS and TV saturate with zero gradient on disjoint supports:** For point masses $\delta_0$ and $\delta_\theta$ ($\theta \neq 0$), $D_{\mathrm{JS}} \equiv \ln 2$ (`0.6931` nats / `1` bit) and $\mathrm{TV} \equiv 1$ regardless of whether $\theta = 0.001$ or $\theta = 1000$! Their derivative w.r.t. $\theta$ is **identically zero**, which breaks GAN training when real/fake manifolds don't overlap; $W_1 = \lvert \theta \rvert$ keeps unit gradient everywhere.
- **JS is bounded differently in bits vs nats:** $0 \le D_{\mathrm{JS}} \le \ln 2 \approx 0.6931$ in nats, vs `[0, 1]` in bits. $\sqrt{D_{\mathrm{JS}}}$ (Jensen–Shannon *distance*) is a true metric, whereas $D_{\mathrm{JS}}$ itself fails the triangle inequality.
- **TV factor of $\frac{1}{2}$ collision:** Some papers define TV as $\Vert P - Q \Vert_1$ (range `[0, 2]`), while probability theory uses $\frac{1}{2}\Vert P - Q \Vert_1$ (range `[0, 1]`). Check the factor before plugging into Pinsker's inequality!
- **$W_1$ depends on the ground metric (not reparameterization-invariant):** Scaling feature coordinates by `10x` multiplies $W_1$ by `10x` (`0.6` vs `6.0`), whereas KL, JS, and TV are unchanged. Unnormalized embedding scales distort Wasserstein losses and FID-style distances.
- **Kantorovich–Rubinstein duality requires 1-Lipschitz critic:** Estimating $W_1$ via a neural critic fails completely if the Lipschitz constraint is violated (loss diverges to $-\infty$). Weight clipping kills capacity; spectral norm or gradient penalty approximates $\Vert \nabla f \Vert_2 \le 1$.
- **Exact $W_1$ is expensive beyond 1D:** Closed-form CDF integration works only in 1D; in $d$ dimensions exact OT scales poorly ($O(N^3)$ for discrete Earth Mover's), so practice uses Sinkhorn (entropic OT, biased by $\epsilon$ unless debiased) or sliced Wasserstein.
- **Sample complexity of Wasserstein vs TV:** Estimating $W_1$ in $d$ dimensions from empirical samples suffers an $O(N^{-1/d})$ bias rate; mini-batch $W_1$ estimates systematically overestimate distance between identical distributions!

**See:** [KL Divergence](#kl-divergence) · [Data Processing and Pinskers Inequalities](#data-processing-and-pinskers-inequalities) · [Vectors and Norms](linear_algebra.md#vectors-and-norms) · **Learn more:** [Jensen–Shannon divergence – Wikipedia](https://en.wikipedia.org/wiki/Jensen%E2%80%93Shannon_divergence) · [Total variation distance – Wikipedia](https://en.wikipedia.org/wiki/Total_variation_distance_of_probability_measures) · [Wasserstein metric – Wikipedia](https://en.wikipedia.org/wiki/Wasserstein_metric)

---

### Joint and Conditional Entropy

**What:** Joint entropy $H(X, Y)$ measures total uncertainty in a pair $(X, Y)$, while conditional entropy $H(Y \mid X)$ measures the remaining uncertainty in $Y$ after observing $X$. The chain rule decomposes any joint entropy into sequential conditional terms.

**Why/When:** Decomposes sequence entropy in autoregressive models (${H(X_{1:T}) = \sum_t H(X_t \mid X_{\lt t})}$), quantifies label ambiguity $H(Y \mid X)$ (the Bayes-optimal floor of cross-entropy), and separates aleatoric vs epistemic uncertainty in model ensembles.

**Key eq:** $H(X, Y) = H(X) + H(Y \mid X) = H(Y) + H(X \mid Y)$; subadditivity $H(X, Y) \le H(X) + H(Y)$; conditioning reduces entropy $H(Y \mid X) \le H(Y)$ (with $0 \le H(Y \mid X)$ discrete only!).

**Example:**
```python
import math, numpy as np
def H(p):
    p = np.asarray(p, float); nz = p[p > 0]; return float(-np.sum(nz * np.log(nz)))
Pxy = np.array([[0.4, 0.1], [0.1, 0.4]])  # binary symmetric channel (err=0.2)
Px, Py = Pxy.sum(axis=1), Pxy.sum(axis=0)
Hxy, Hx, Hy = H(Pxy.ravel()), H(Px), H(Py)
Hy_x = Hxy - Hx
print(f"H(X)={Hx:.4f}, H(X,Y)={Hxy:.4f}, H(Y|X)={Hy_x:.4f} nats")
# H(X)=0.6931, H(X,Y)=1.1935, H(Y|X)=0.5004 nats (0.7219 bits)
print(f"I(X;Y)={Hx + Hy - Hxy:.4f} nats ({(Hx+Hy-Hxy)/math.log(2):.4f} bits)")
# I(X;Y)=0.1927 nats (0.2781 bits)
```

**Gotchas & Edge Cases:**
- **Conditioning reduces entropy *in expectation*, NOT pointwise:** It is always true that $H(Y \mid X) = \mathbb{E}_x[H(Y \mid X = x)] \le H(Y)$, yet for a **specific** observation $x$, $H(Y \mid X = x)$ can be **higher** than $H(Y)$! (Example: a rare ambiguous prompt reveals that two outcomes are 50/50 when the prior was 99/1.)
- **Conditional entropy is asymmetric:** $H(Y \mid X) \neq H(X \mid Y)$ unless $H(X) = H(Y)$ (Bayes symmetry: ${H(Y \mid X) - H(X \mid Y) = H(Y) - H(X)}$). Predicting a deterministic hash from text gives $H(\text{hash} \mid \text{text}) = 0$, while $H(\text{text} \mid \text{hash}) \gt 0$.
- **Differential $h(Y \mid X)$ can be negative:** Unlike discrete $H(Y \mid X) \ge 0$, continuous conditional entropy can be negative (or $-\infty$), though $h(Y \mid X) \le h(Y)$ still holds!
- **Computing $H(Y \mid X)$ from marginal minus joint fails in FP32:** For nearly deterministic relationships where $H(Y \mid X) \ll H(X)$, subtracting nearly equal numbers $H(X, Y) - H(X)$ loses significant digits in FP32; prefer averaging the per-conditional entropy $\sum_x p(x) H(Y \mid X = x)$ directly.
- **Chain rule breaks if conditioning changes the sample:** Autoregressive training with teacher forcing computes true $H(X_t \mid X_{\lt t})$, whereas evaluating on model-generated rollouts evaluates cross-entropy under the wrong distribution (exposure bias).
- **Exact equality iff independence:** $H(X, Y) = H(X) + H(Y) \iff X \perp Y$; strict inequality signals shared information measured by $I(X; Y)$.

**See:** [Shannon Entropy](#shannon-entropy) · [Mutual Information and PMI](#mutual-information-and-pmi) · [Conditional Probability and Independence](probability_stats.md#conditional-probability-and-independence) · **Learn more:** [Entropy (information theory) – Wikipedia](https://en.wikipedia.org/wiki/Entropy_(information_theory))

---

### Mutual Information and PMI

**What:** Mutual information (MI) $I(X; Y)$ measures how much knowing one variable reduces uncertainty about the other—equivalently, the KL divergence between the joint and the product of marginals. Pointwise mutual information (PMI) evaluates that log-ratio for a single pair $(x, y)$.

**Why/When:** Drives contrastive representation learning (**InfoNCE** maximizes a lower bound on $I(X; Y)$; see [Contrastive Learning and InfoNCE Loss](../12_computer_vision/self_supervised.md#contrastive-learning-and-infonce-loss) and [CLIP Dual-Encoder Contrastive Pretraining](../14_multimodal_vlm/contrastive_vl.md#clip-dual-encoder-contrastive-pretraining)), feature selection, word co-occurrence analysis (PMI / word2vec), and the Information Bottleneck.

**Key eq:** $I(X; Y) = D_{\mathrm{KL}}(P_{XY} \Vert P_X P_Y) = H(X) - H(X \mid Y) = \mathbb{E}_ {P_{XY}}[\mathrm{PMI}(x, y)]$; $\mathrm{PMI}(x, y) = \log\frac{p(x, y)}{p(x)p(y)}$; InfoNCE bound $I(X; Y) \ge \log K - \mathcal{L}_ {\mathrm{InfoNCE}}$.

**Example:**
```python
import math, numpy as np
# Binary symmetric channel P(X,Y) = [[0.4, 0.1], [0.1, 0.4]]:
pmi_same = math.log(0.4 / (0.5 * 0.5))   #  0.4700 nats
pmi_diff = math.log(0.1 / (0.5 * 0.5))   # -0.9163 nats
print(round(0.8 * pmi_same + 0.2 * pmi_diff, 4))  # 0.1927 == I(X;Y)
# Nonlinear dependence: X in {-1, 0, 1}, Y = X^2 -> Pearson r=0, MI > 0!
def H(p):
    p = np.asarray(p, float); nz = p[p > 0]; return float(-np.sum(nz * np.log(nz)))
Pxy = np.array([[0, 1/3], [1/3, 0], [0, 1/3]])
print("I(X;X^2):", round(H(Pxy.sum(1)) + H(Pxy.sum(0)) - H(Pxy.ravel()), 4), "nats")  # 0.6365
# InfoNCE max bound ln(K): K=256 -> 5.5452 nats; K=65536 -> 11.0904 nats
print([round(math.log(k), 4) for k in (16, 256, 4096, 65536)])
```

**Gotchas & Edge Cases:**
- **PMI can be negative; MI cannot:** While $I(X; Y) \ge 0$ always, $\mathrm{PMI}(x, y)$ is negative whenever two events co-occur *less* often than chance (`-0.9163` above) and $-\infty$ when $p(x, y) = 0$. PPMI clamps $\max(0, \mathrm{PMI})$ to avoid `-inf` and rare-pair noise.
- **PMI explodes on rare co-occurrences:** If two ultra-rare tokens appear together once, $p(x, y) \approx p(x) \approx p(y) = 1/N$, making $\mathrm{PMI} \approx \log N$. Smooth counts or threshold minimum frequency before ranking collocations by PMI.
- **Zero Pearson correlation $\neq$ zero MI:** For $X \in \lbrace -1, 0, 1 \rbrace$, $Y = X^2$ has Pearson `r = 0.0` yet $I(X; Y) = 0.6365$ nats (`0.9183` bits). MI captures *arbitrary* nonlinear dependencies and equals 0 iff $X \perp Y$.
- **InfoNCE bound saturates at $\log K$:** With batch size $K$ (1 positive + $K-1$ negatives), $\mathcal{L}_{\mathrm{InfoNCE}} \ge 0$ caps the lower bound at $\log K$ (`5.55` nats / `8` bits for $K = 256$; `11.09` nats / `16` bits for $K = 65536$). Small batches silently bottleneck contrastive representation quality!
- **MI estimation suffers a hard sample-complexity ceiling:** High-confidence distribution-free lower bounds on $I(X; Y)$ require $N = \Omega(e^{I(X;Y)})$ samples—no neural estimator (MINE, NWJ, InfoNCE) can reliably measure large MI from tiny batches.
- **Continuous MI is infinite for deterministic maps:** If $Y = f(X)$ is an invertible continuous function (like a normalizing flow or deterministic neural layer!), $I(X; Y) = +\infty$ mathematically; finite estimates in practice reflect added noise, finite bins, or estimator bounds.
- **Symmetry vs chain rule:** $I(X; Y) = I(Y; X)$ is symmetric, but conditional MI $I(X; Y \mid Z)$ can be **larger** than $I(X; Y)$ (synergy, e.g., XOR where $I(X_1; X_2) = 0$ but $I(X_1; X_2 \mid X_1 \oplus X_2) = 1$ bit!).

**See:** [Joint and Conditional Entropy](#joint-and-conditional-entropy) · [KL Divergence](#kl-divergence) · [Data Processing and Pinskers Inequalities](#data-processing-and-pinskers-inequalities) · [WordPiece](../03_transformers/tokenization.md#wordpiece) · [Expectation, Variance, and Covariance](probability_stats.md#expectation-variance-and-covariance) · **Learn more:** [Mutual information – Wikipedia](https://en.wikipedia.org/wiki/Mutual_information)

---

### Data Processing and Pinskers Inequalities

**What:** The **Data Processing Inequality (DPI)** states that no deterministic or randomized post-processing $Z = g(Y)$ of $Y$ can increase information about $X$ (nor increase KL between two distributions). **Pinsker's inequality** upper-bounds Total Variation distance by the square root of half the KL divergence (in nats).

**Why/When:** DPI proves why feature engineering, pooling, quantization, or decoding steps can only preserve or lose information (and guarantees $f$-divergences contract under Markov kernels). Pinsker's converts tractable KL training penalties (RLHF, PAC-Bayes, variational inference) into concrete bounds on TV and bounded-reward gaps $\lvert \mathbb{E}_P[r] - \mathbb{E}_Q[r] \rvert$.

**Key eq:** DPI (Markov chain $X \to Y \to Z$): $I(X; Z) \le I(X; Y)$ and $D_{\mathrm{KL}}(P_Z \Vert Q_Z) \le D_{\mathrm{KL}}(P_Y \Vert Q_Y)$; Pinsker (nats!): $\mathrm{TV}(P, Q) \le \sqrt{\frac{1}{2} D_{\mathrm{KL}}(P \Vert Q)}$.

**Example:**
```python
import math, numpy as np
p, q = np.array([0.7, 0.2, 0.1]), np.array([0.4, 0.4, 0.2])
kl_nats = float(np.sum(p * np.log(p / q)))   # 0.1838 nats
tv = float(0.5 * np.sum(np.abs(p - q)))      # 0.3000
print(f"TV={tv:.4f} <= Pinsker={math.sqrt(0.5 * kl_nats):.4f}")  # 0.3000 <= 0.3031
# In bits multiply by ln(2): sqrt(0.5*ln(2)*kl_bits) = 0.3031
print(round(math.sqrt(0.5 * math.log(2) * kl_nats / math.log(2)), 4))  # 0.3031
# At KL=10 nats: Pinsker vacuous (>1), Bretagnolle-Huber stays <=1!
print(round(math.sqrt(5), 4), round(math.sqrt(1 - math.exp(-10)), 5))  # 2.2361, 0.99998
# DPI: BSC(0.1) then BSC(0.2) -> eff. err=0.26
hb = lambda e: -e*math.log2(e) - (1-e)*math.log2(1-e)
print(round(1 - hb(0.1), 4), ">=", round(1 - hb(0.26), 4))  # 0.531 >= 0.1733 bits
```

**Gotchas & Edge Cases:**
- **Pinsker requires KL in *nats*:** Using bits without multiplying by $\ln 2$ silently changes the constant (`0.3641` vs `0.3031` in the example above). Formula in bits is $\mathrm{TV} \le \sqrt{\frac{\ln 2}{2} D_{\mathrm{KL}}^{\mathrm{bits}}}$.
- **Vacuous whenever $D_{\mathrm{KL}} \gt 2$ nats:** Because $\mathrm{TV} \le 1$, Pinsker's $\sqrt{0.5 \times 10} = 2.2361$ is useless for large policy shifts in RLHF. Switch to the **Bretagnolle–Huber** bound $\mathrm{TV} \le \sqrt{1 - e^{-D_{\mathrm{KL}}(P \Vert Q)}}$ (`0.99998` at KL=10), which is always $\le 1$ and tighter for large KL!
- **Reverse direction fails (small TV $\not\Rightarrow$ small KL):** You cannot bound KL from TV in general; moving a mass of $\epsilon$ onto a point where $Q(x) = 0$ gives $\mathrm{TV} = \epsilon$ while $D_{\mathrm{KL}}(P \Vert Q) = +\infty$.
- **DPI needs a Markov chain ($X \perp Z \mid Y$):** If post-processing $Z = g(Y, \text{side info})$ peeks at extra data correlated with $X$, $I(X; Z)$ *can* exceed $I(X; Y)$ (this is why RAG, tool calls, or test-time search break single-model limits!).
- **DPI does NOT mean representation learning is useless:** Computing a lower-dimensional $Z = g(X)$ cannot create information about $Y$, but it *makes relevant information linearly accessible* to simple heads and discards nuisance noise (generalization!).
- **Direction of TV-to-reward bound:** For bounded reward $r(x) \in [0, R]$, $\lvert \mathbb{E}_ P[r] - \mathbb{E}_ Q[r] \rvert \le R \cdot \mathrm{TV}(P, Q)$ (for $r \in [-R, R]$, the constant is $2R$: $2R \mathrm{TV} \le R\sqrt{2 D_{\mathrm{KL}}}$ with $\mathrm{TV} = \frac{1}{2}\Vert P - Q \Vert_1$). Check the reward range!

**See:** [KL Divergence](#kl-divergence) · [JS Divergence, TV, and Wasserstein](#js-divergence-tv-and-wasserstein) · [Mutual Information and PMI](#mutual-information-and-pmi) · **Learn more:** [Pinsker's inequality – Wikipedia](https://en.wikipedia.org/wiki/Pinsker%27s_inequality) · [Data processing inequality – Wikipedia](https://en.wikipedia.org/wiki/Data_processing_inequality)

---

### Perplexity

**What:** Perplexity (PPL) is the exponentiated average negative log-likelihood per token—intuitively, the effective vocabulary size (branching factor) the model is choosing uniformly among at each step. Lower is better; a uniform model over vocab size $V$ has $\mathrm{PPL} = V$.

**Why/When:** Primary sanity check and scaling-law metric for language model pre-training ([Neural Scaling Laws and Chinchilla](../04_llm_training/pretraining_scaling.md#neural-scaling-laws-and-chinchilla), [Calibration, Perplexity, and Distribution Metrics](../09_evaluation/gen_retrieval_metrics.md#calibration-perplexity-and-distribution-metrics)): detects broken loss masks, data leaks, or tokenizer bugs immediately, and tracks validation progress across checkpoints sharing a tokenizer.

**Key eq:** $\mathrm{PPL} = \exp\left(-\frac{1}{N}\sum_{t=1}^N \ln p_\theta(x_t \mid x_{\lt t})\right) = \exp\left(H_{\mathrm{nats}}(P, Q_\theta)\right) = 2^{H_{\mathrm{bits}}(P, Q_\theta)}$.

**Example:**
```python
import math
nll_nats = 2.5; nll_bits = nll_nats / math.log(2)  # 3.6067 bits
print(round(math.exp(nll_nats), 4), round(2 ** nll_bits, 4))  # 12.1825 == 12.1825
print(round(2 ** nll_nats, 4))  # 5.6569 <- WRONG base mismatch!
# Cross-tokenizer trap on the SAME 100-byte text:
# TokA: 25 toks @ 3.2 nats/tok -> PPL=24.53, BPB=1.1542 (BETTER!)
# TokB: 40 toks @ 2.2 nats/tok -> PPL= 9.03, BPB=1.2696 (WORSE!)
print("BPB A:", round(25 * 3.2 / (100 * math.log(2)), 4), "PPL A:", round(math.exp(3.2), 2))
print("BPB B:", round(40 * 2.2 / (100 * math.log(2)), 4), "PPL B:", round(math.exp(2.2), 2))
# Single outlier p=1e-6 in 100 toks (rest p=0.5): PPL jumps 2.0 -> 2.2804
nll_out = (99 * (-math.log(0.5)) + (-math.log(1e-6))) / 100
print("Outlier PPL:", round(math.exp(nll_out), 4))  # 2.2804
```

**Gotchas & Edge Cases:**
- **Cross-tokenizer PPL is INVALID:** Finer tokenization splits rare words into easy predictable subwords, slashing per-token PPL even when total sequence loss is **worse** (above: TokB looks `9.03` vs TokA's `24.53`, yet actually encodes the same 100 bytes at `1.2696` vs `1.1542` BPB!). Always compare **bits-per-byte (BPB)** across different tokenizers.
- **Exponentiation base mismatch:** Always match base to NLL units: `exp(nll_nats) == 2 ** nll_bits`. Computing `2 ** 2.5 = 5.6569` instead of `exp(2.5) = 12.1825` silently understates perplexity by more than `2x`!
- **Perplexity of `exp(mean_NLL)` $\neq$ mean of per-document perplexities:** By Jensen's inequality, `mean(exp(nll_doc)) >= exp(mean(nll_doc))`! Compute corpus PPL by summing token NLLs across **all** tokens, dividing by total valid tokens, then calling `exp` **once**.
- **Single zero-probability token sends PPL to `inf`:** Because PPL is a geometric mean of $1/p_t$, one token with $p = 10^{-6}$ shifts 100 tokens from `2.0` to `2.2804`, and $p = 0$ sends PPL to $+\infty$. Always clamp logits/log-probs stably and verify mask handling.
- **Sliding-window context trap:** Evaluating long documents in non-overlapping chunks unfairly spikes PPL on the first tokens of each chunk (no left context). Use overlapping strided windows so every scored token has full context (except the very start of the doc).
- **Padding / prompt leakage skews PPL:** Including padded tokens (`-100`) or repetitive boilerplate inflates/deflates PPL dramatically. In instruction-tuning eval, report completion-only PPL separately from full-sequence PPL.
- **Hugging Face causal LMs shift `labels` internally:** Passing `labels` already shifted by 1 token causes an off-by-one loss (predicting $x_{t+2}$ from $x_{\le t}$); pass `labels=input_ids.clone()` and let the model shift internally.
- **Low PPL does NOT guarantee factuality or reasoning:** Memorized training data gives artificially tiny PPL (contamination check!), and slight probability sharpness shifts move downstream accuracy unpredictably. Treat PPL as a likelihood/compression sanity check, not a capability benchmark.

**See:** [Cross-Entropy](#cross-entropy) · [Surprisal and Bits vs Nats](#surprisal-and-bits-vs-nats) · [Subword Tokenization Tradeoffs](../03_transformers/tokenization.md#subword-tokenization-tradeoffs) · [Jensens Inequality and Concentration Bounds](probability_stats.md#jensens-inequality-and-concentration-bounds) · **Learn more:** [Perplexity – Wikipedia](https://en.wikipedia.org/wiki/Perplexity)

---

### Fisher Information

**What:** The Fisher Information Matrix (FIM) $F(\theta)$ is the covariance of the score function $\nabla_\theta \log p_\theta(x)$—under smoothness, it equals the **expected** Hessian of the negative log-likelihood and defines the local curvature (metric tensor) of KL divergence in parameter space.

**Why/When:** Sets the Cramér–Rao variance lower bound for any unbiased estimator, powers **natural gradient descent** ($F^{-1}\nabla L$) and **K-FAC** / **TRPO** trust regions ([TRPO and Proximal Policy Optimization](../06_rl/policy_gradients.md#trpo-and-proximal-policy-optimization)), and underlies diagonal curvature approximations (EWC continual learning, Adam/AdaGrad intuition).

**Key eq:** $F(\theta) = \mathbb{E}_ {x \sim p_\theta}\left[g g^\top\right] = -\mathbb{E}_ {x \sim p_\theta}\left[\nabla_\theta^2 \log p_\theta(x)\right]$ (${g = \nabla_\theta \log p_\theta(x)}$); KL expansion $D_{\mathrm{KL}}(p_\theta \Vert p_{\theta + \delta}) \approx \frac{1}{2}\delta^\top F(\theta)\delta$; Cramér–Rao $\mathrm{Cov}(\hat\theta) \succeq F(\theta)^{-1}$.

**Example:**
```python
import torch
# Bernoulli(q) with true data p=0.5, model q=0.8 (probability param):
q = torch.tensor(0.8, requires_grad=True)
g1 = torch.autograd.grad(torch.log(q), q)[0].item()      #  1.25
g0 = torch.autograd.grad(torch.log(1 - q), q)[0].item()  # -5.00
print("True F (E_q):", round(0.8 * g1**2 + 0.2 * g0**2, 4))  #  6.2500 (= 1/(q*(1-q)))
print("Emp  F (E_p):", round(0.5 * g1**2 + 0.5 * g0**2, 4))  # 13.2813 (MISMATCH!)
# Logit param z=logit(0.8): True F=H=q(1-q)=0.16 vs Emp F=0.34!
print("Logit True F:", round(0.8 * 0.2, 4), "Emp F:", round(0.5 * (0.8-1)**2 + 0.5 * 0.8**2, 4))
# Cramér-Rao for Bernoulli(0.5): I=4.0, var(p_hat) >= 0.25/n
```

**Gotchas & Edge Cases:**
- **Empirical Fisher $\neq$ True Fisher:** The **true** FIM takes expectation over **model samples** $y \sim p_\theta(y \mid x)$, whereas the **empirical** Fisher averages squared gradients over **data labels** $y_i$! As verified above (`6.25` vs `13.2813` in prob space; `0.16` vs `0.34` in logit space), they match only when the model matches the true data distribution ($p_\theta = p_{\mathrm{data}}$). Empirical Fisher does **not** generally approximate the Hessian or KL curvature away from the optimum!
- **Not the Hessian of a single batch NLL:** $F(\theta) = \mathbb{E}_ {p_\theta}[H_{\mathrm{NLL}}]$ is guaranteed PSD even when an individual data-point Hessian $H_{\mathrm{NLL}}(x_i)$ is indefinite (negative eigenvalues at saddles!). For exponential-family GLMs (e.g., logistic/softmax regression with canonical logits), $H_{\mathrm{NLL}}$ is independent of $y$, so expected and observed Hessians coincide.
- **Scale mismatch with reduction (`mean` vs `sum`):** For $N$ i.i.d. observations, $F_{\mathrm{sum}}(\theta) = N \cdot F_{\mathrm{one}}(\theta)$, while computing $\nabla(\frac{1}{N}\sum \ell_i)$ and squaring gives $F / N$ instead of $F$! Compute per-sample scores (`vmap` / `grad_sample`) or use the Gauss-Newton identity carefully.
- **Singular FIM and damping:** Overparameterized neural networks have massive null spaces in $F(\theta)$ (rank $\ll$ parameter count), so $F^{-1}$ does not exist. Always add Levenberg–Marquardt damping $(F + \lambda_{\mathrm{damp}} I)^{-1} g$ (and cap the KL step size in TRPO).
- **Cramér–Rao requires unbiasedness & regularity:** Regularity conditions fail when support depends on $\theta$ (e.g., $\mathrm{Uniform}(0, \theta)$, where MLE achieves $O(1/N^2)$ variance!). Also note biased estimators (like ridge/MAP) can strictly beat the unbiased Cramér–Rao lower bound.
- **Diagonal Fisher ignores parameter correlations:** Keeping only $\mathrm{diag}(F)$ (as in vanilla EWC or Adagrad) misses strong cross-layer/cross-head curvature; K-FAC captures block-wise Kronecker structure at a fraction of full $O(P^2)$ memory.
- **Score-function variance trap:** Estimating true $F(\theta)$ from 1 Monte Carlo sample $y \sim p_\theta$ produces a rank-1 matrix; accumulate over multiple samples or use the exact categorical sum over logits when tractable.

**See:** [Hessian, Curvature, and Saddle Points](calculus_autodiff.md#hessian-curvature-and-saddle-points) · [Log-Derivative Trick](calculus_autodiff.md#log-derivative-trick) · [KL Divergence](#kl-divergence) · [MLE and MAP](probability_stats.md#mle-and-map) · [Special Matrices](linear_algebra.md#special-matrices) · **Learn more:** [Fisher information – Wikipedia](https://en.wikipedia.org/wiki/Fisher_information)
