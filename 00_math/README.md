# Mathematical Foundations (`00_math/`)

> Scope: Linear algebra, calculus/autodiff, probability/statistics, and information theory essentials for AI/ML, with deep numerical and modeling gotchas. · **Style Guide:** [STYLE.md](../STYLE.md) · **Source:** HG Appendix A + broader math

## How These Topics Connect

```mermaid
flowchart LR
    LA["linear_algebra.md<br/>Vectors, SVD, Projections"]
    CA["calculus_autodiff.md<br/>Jacobian, Autodiff, KKT, LSE"]
    PR["probability_stats.md<br/>Bayes, Softmax, MLE, MC/IS"]
    IT["information_theory.md<br/>Entropy, CE, KL, MI, Fisher"]

    LA -->|"Hessian, quadratic forms,<br/>normal equations"| CA
    LA -->|"Covariance, whitening,<br/>Mahalanobis"| PR
    CA -->|"Log-sum-exp, log-derivative,<br/>Jensen / convexity"| PR
    PR -->|"Expectations, densities,<br/>MLE = min KL"| IT
    CA -->|"Fisher = Hessian of NLL;<br/>KKT for max-entropy"| IT
    LA -->|"Attention QK^T, LoRA SVD"| DOWN["Transformers, LLMs,<br/>RL, Generative & World Models"]
    CA -->|"Backprop, REINFORCE,<br/>BF16/FP16 stability"| DOWN
    PR -->|"Sampling, PPO/GRPO IS,<br/>Bias-Variance"| DOWN
    IT -->|"CE loss, DPO/RLHF KL,<br/>Perplexity, InfoNCE"| DOWN
```

## Module Index & Locked Anchors

### [linear_algebra.md](linear_algebra.md)
[Vectors and Norms](linear_algebra.md#vectors-and-norms) · [Dot Product and Cosine Similarity](linear_algebra.md#dot-product-and-cosine-similarity) · [Matrix Multiplication and Transpose](linear_algebra.md#matrix-multiplication-and-transpose) · [Special Matrices](linear_algebra.md#special-matrices) · [Rank, Span, and Null Space](linear_algebra.md#rank-span-and-null-space) · [Trace, Determinant, and Invertibility](linear_algebra.md#trace-determinant-and-invertibility) · [Eigenvalues and Eigendecomposition](linear_algebra.md#eigenvalues-and-eigendecomposition) · [SVD and Low-Rank Approximation](linear_algebra.md#svd-and-low-rank-approximation) · [Linear Systems, Least Squares, and Pseudoinverse](linear_algebra.md#linear-systems-least-squares-and-pseudoinverse) · [Orthogonal Projections](linear_algebra.md#orthogonal-projections) · [Tensors, Broadcasting, and Einsum](linear_algebra.md#tensors-broadcasting-and-einsum)

### [calculus_autodiff.md](calculus_autodiff.md)
[Derivatives and Gradients](calculus_autodiff.md#derivatives-and-gradients) · [Directional Derivatives](calculus_autodiff.md#directional-derivatives) · [Jacobian and Matrix Calculus](calculus_autodiff.md#jacobian-and-matrix-calculus) · [Chain Rule and Computation Graphs](calculus_autodiff.md#chain-rule-and-computation-graphs) · [Forward vs Reverse-Mode Autodiff](calculus_autodiff.md#forward-vs-reverse-mode-autodiff) · [Hessian, Curvature, and Saddle Points](calculus_autodiff.md#hessian-curvature-and-saddle-points) · [Convexity and Global Optima](calculus_autodiff.md#convexity-and-global-optima) · [Taylor Expansion and Lipschitz Smoothness](calculus_autodiff.md#taylor-expansion-and-lipschitz-smoothness) · [Lagrange Multipliers and KKT](calculus_autodiff.md#lagrange-multipliers-and-kkt) · [Log-Space Arithmetic and Log-Sum-Exp](calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) · [Log-Derivative Trick](calculus_autodiff.md#log-derivative-trick)

### [probability_stats.md](probability_stats.md)
[PMF, PDF, and CDF](probability_stats.md#pmf-pdf-and-cdf) · [Conditional Probability and Independence](probability_stats.md#conditional-probability-and-independence) · [Bayes Theorem](probability_stats.md#bayes-theorem) · [Expectation, Variance, and Covariance](probability_stats.md#expectation-variance-and-covariance) · [Core ML Distributions](probability_stats.md#core-ml-distributions) · [Softmax and Temperature](probability_stats.md#softmax-and-temperature) · [MLE and MAP](probability_stats.md#mle-and-map) · [Monte Carlo and Importance Sampling](probability_stats.md#monte-carlo-and-importance-sampling) · [LLN, CLT, and Confidence Intervals](probability_stats.md#lln-clt-and-confidence-intervals) · [Jensens Inequality and Concentration Bounds](probability_stats.md#jensens-inequality-and-concentration-bounds) · [Bias-Variance Tradeoff](probability_stats.md#bias-variance-tradeoff)

### [information_theory.md](information_theory.md)
[Surprisal and Bits vs Nats](information_theory.md#surprisal-and-bits-vs-nats) · [Shannon Entropy](information_theory.md#shannon-entropy) · [Differential Entropy](information_theory.md#differential-entropy) · [Cross-Entropy](information_theory.md#cross-entropy) · [KL Divergence](information_theory.md#kl-divergence) · [JS Divergence, TV, and Wasserstein](information_theory.md#js-divergence-tv-and-wasserstein) · [Joint and Conditional Entropy](information_theory.md#joint-and-conditional-entropy) · [Mutual Information and PMI](information_theory.md#mutual-information-and-pmi) · [Data Processing and Pinskers Inequalities](information_theory.md#data-processing-and-pinskers-inequalities) · [Perplexity](information_theory.md#perplexity) · [Fisher Information](information_theory.md#fisher-information)

---

## Cross-Cutting Math & Numerical Computing Gotchas

These traps cut across all four math files and break real ML training, inference, and eval pipelines silently.

### 1. Floating-Point Precision & Overflow/Underflow Table

| Format | Bits (S / E / M) | Max Finite | Min Positive Normal | Min Subnormal | Machine $\varepsilon$ ($2^{-M}$) | Exact Integers Up To | Typical Trap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FP32 | 1 / 8 / 23 | $3.40 \times 10^{38}$ | $1.18 \times 10^{-38}$ | $1.40 \times 10^{-45}$ | $1.19 \times 10^{-7}$ | $2^{24} = 16{,}777{,}216$ | `exp(88.8)` overflows to `inf`; summing $10^7$ small grads loses tails |
| FP16 | 1 / 5 / 10 | $65{,}504$ | $6.10 \times 10^{-5}$ | $5.96 \times 10^{-8}$ | $9.77 \times 10^{-4}$ | $2^{11} = 2{,}048$ | `exp(11.1)` overflows; small gradients underflow to `0` without loss scaling |
| BF16 | 1 / 8 / 7 | $3.39 \times 10^{38}$ | $1.18 \times 10^{-38}$ | $9.18 \times 10^{-41}$ | $7.81 \times 10^{-3}$ | $2^{8} = 256$ | Rarely overflows, but `256.0 + 1.0 == 256.0` (huge rounding error in optimizer states / residuals!) |
| FP8 E4M3FN | 1 / 4 / 3 | $448$ | $1.56 \times 10^{-2}$ | $1.95 \times 10^{-3}$ | $0.125$ | $2^{4} = 16$ | No `Inf` encoding (all-1s exp+mant = `NaN`); saturates or becomes `NaN` fast without per-tensor/block scaling |
| FP8 E5M2 | 1 / 5 / 2 | $57{,}344$ | $6.10 \times 10^{-5}$ | $1.53 \times 10^{-5}$ | $0.25$ | $2^{3} = 8$ | Wider range (used for gradients), only 2 mantissa bits (~1 decimal digit) |

- **Non-associativity:** `(a + b) + c != a + (b + c)` in floating point — changing tensor reduction order, GPU kernel tiling, or TP shards changes results and can cause subtle train/eval drift.
- **Subnormal slowdown & FTZ:** Flush-to-zero modes replace tiny subnormals with `0`; on some hardware, subnormals trigger slow microcode paths.
- **BF16 master weights:** Updating BF16 weights directly with `lr = 1e-4` can silently freeze them: `w + lr * g == w` whenever `|lr * g|` is below half an ulp of `w` (between `|w| * 2^-9` and `|w| * 2^-8`). Always keep FP32 master weights (and Adam moments) in mixed-precision training.

### 2. Catastrophic Cancellation & Unstable Identities
- **Naive variance:** Computing $\mathbb{E}[X^2] - (\mathbb{E}[X])^2$ on `[1e4+1, 1e4+2, 1e4+3]` in FP32 gives `0.0` instead of `0.6667`. Always use two-pass centered variance or Welford's online algorithm.
- **Subtracting nearly equal values:** `1 - cos(1e-8)` evaluates to `0.0` in FP64 (true value via $2\sin^2(\theta/2)$ is $5 \times 10^{-17}$). Similarly use `log1p(x)` for $\ln(1+x)$, `expm1(x)` for $e^x - 1$, and `hypot(x, y)` for $\sqrt{x^2+y^2}$.
- **Log of probabilities & products:** Multiplying 1,000 token probabilities of `0.1` yields $10^{-1000}$, which underflows to `0.0` even in FP64 (min normal $\approx 2.2 \times 10^{-308}$). Always sum log-probabilities.
- **`log(0)` and `0 * log(0)`:** Mathematically $\lim_{p\to 0^+} p \log p = 0$, but IEEE-754 returns `0.0 * (-inf) = NaN`, silently poisoning an entire batch loss. Always mask zero entries or use fused `cross_entropy` / `kl_div` / `xlogy`.
- **Softmax & log-sigmoid:** Never compute `torch.log(torch.softmax(z, dim=-1))` or `torch.log(torch.sigmoid(z))`. Large negative logits make `exp(z) == 0`, producing `log(0) == -inf` and `NaN` gradients. Use `log_softmax` / `logsigmoid` / `BCEWithLogitsLoss`.
- **Never invert a matrix to solve $Ax = b$:** `inv(A) @ b` is slower, less accurate, and fails catastrophically when the condition number $\kappa(A) = \sigma_{\max}/\sigma_{\min}$ is large (FP32 loses roughly $\log_{10}(\kappa)$ digits of accuracy, so $\kappa \gtrsim 10^7$ leaves zero reliable digits). Use `solve(A, b)` (LU/Cholesky) or `lstsq(A, b)` (QR/SVD).

### 3. Silent Shape, Broadcasting, and Convention Traps
- **Silent rank-2 outer blowup:** Adding `[N]` and `[N, 1]` broadcasts to `[N, N]` with no error — a classic silent OOM or wrong MSE loss in PyTorch/NumPy (e.g., `pred[B, 1] - target[B]` computes all-pairs differences `[B, B]`, averaging away the diagonal signal!).
- **Row vs column vector mismatch:** Linear algebra textbooks write $y = Wx$ ($x \in \mathbb{R}^{d_{\text{in}} \times 1}$, $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$). PyTorch/transformers write `Y = X @ W.T` ($X \in \mathbb{R}^{B \times T \times d_{\text{in}}}$). Always track trailing dimensions explicitly.
- **Jacobian layout collisions:** Numerator layout puts $\partial y_i / \partial x_j$ in row $i$, col $j$ (`[m, n]`, matches `torch.autograd.functional.jacobian`). Denominator layout transposes it (`[n, m]`, common in ML optimization notes so $\nabla_x f$ is a column vector). Check layout before writing chain rule matrix products!
- **Variance divisor ($N$ vs $N-1$):** `np.var(x)` / `np.std(x)` default to `ddof=0` (population, $/N$). `torch.var(x)` / `torch.std(x)` and `pandas.Series.std()` default to `correction=1` / `ddof=1` (sample, $/(N-1)$), returning `NaN` for length-1 tensors! Note `LayerNorm` uses population variance (`unbiased=False`).
- **Base-$e$ vs base-$2$ information units:** Papers mix nats ($\ln$) and bits ($\log_2$); $1\text{ nat} = \log_2(e) \approx 1.4427\text{ bits}$, $1\text{ bit} = \ln(2) \approx 0.6931\text{ nats}$. Perplexity must exponentiate with the **same base** used to compute cross-entropy (`2**H_bits == exp(H_nats)`).
- **KL directionality:** $D_{\mathrm{KL}}(P \Vert Q)$ (forward, expectation under true data $P$) is **mass-covering / mean-seeking** — penalizes $Q(x)=0$ where $P(x)>0$ with $+\infty$. $D_{\mathrm{KL}}(Q \Vert P)$ (reverse, expectation under learned $Q$) is **mode-seeking** — lets $Q$ ignore modes of $P$. Swapping them changes MLE/RLHF behavior completely.
- **Probability vs density confusion:** A PDF $p(x)$ can exceed `1.0` (e.g., $\mathcal{N}(0, 0.01^2)$ peaks near `39.9`), so differential entropy $h(X) = -\int p(x)\log p(x)\,dx$ can be **negative** and changes under coordinate rescaling ($h(cX) = h(X) + \log\lvert c\rvert$). Discrete Shannon entropy is always $\ge 0$ and invariant to relabeling.

### 4. Statistical & Optimization Traps
- **Ill-conditioned Hessians & normal equations:** Forming $A^\top A$ squares the condition number: $\kappa(A^\top A) = \kappa(A)^2$. If $\kappa(A) = 10^4$, forming normal equations gives $\kappa = 10^8$, destroying FP32 precision. Solve least squares via QR or SVD instead.
- **Monte Carlo variance explosion:** Importance sampling $\mathbb{E}_p[f] = \mathbb{E}_q[(p/q)f]$ is unbiased only when $\mathrm{supp}(p) \subseteq \mathrm{supp}(q)$ — if $q$ has thinner tails than $p$, weights $p/q$ explode and finite-sample estimates look deceptively converged yet are wildly wrong.
- **Expectation of non-linear functions:** $\mathbb{E}[f(X)] \neq f(\mathbb{E}[X])$ unless $f$ is affine. For example, $\mathbb{E}[1/X] \neq 1/\mathbb{E}[X]$ and $\mathbb{E}[\log X] \le \log \mathbb{E}[X]$ (Jensen's inequality) — the sign flips depending on convexity vs concavity!
- **Perplexity across tokenizers:** Never compare raw token-level perplexity between models with different tokenizers or vocabularies — finer tokenization lowers per-token surprisal while increasing token count. Compare bits-per-byte (BPB) or bits-per-character instead.
- **Passing probabilities to `F.cross_entropy`:** `F.cross_entropy` expects **unnormalized logits**; passing softmax probabilities silently double-softmaxes and crushes gradients so the loss can never go below $\ln(1+(K-1)/e)$ (`0.5514` for $K=3$, about $\ln K - 1$ for large $K$) instead of `0`.

**Learn more:** [Goldberg: Floating-Point Arithmetic](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html) · [PyTorch Numerical Accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html) · [NumPy Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) · [IEEE 754](https://en.wikipedia.org/wiki/IEEE_754) · [bfloat16](https://en.wikipedia.org/wiki/Bfloat16_floating-point_format) · [Catastrophic Cancellation](https://en.wikipedia.org/wiki/Catastrophic_cancellation) · [Condition Number](https://en.wikipedia.org/wiki/Condition_number)
