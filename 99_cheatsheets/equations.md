# Core Equations Cheatsheet
> Scope: fast-recall formulas for math, training, sequence backbones, RL, alignment, generative models, vision, world models, robotics, physical foundations and evaluation, each linked to its canonical card · **Related:** [README.md](README.md) · [notation_glossary.md](notation_glossary.md) · [memory_parallelism_formulas.md](memory_parallelism_formulas.md) · [decoding_table.md](decoding_table.md) · [failure_modes_fixes.md](failure_modes_fixes.md) · [decision_trees.md](decision_trees.md) · **Source:** compiled from the canonical cards in `00_math/` through `18_physical_foundations/` (as of 2026-12)

### Math, Probability, and Information Theory Equations

**What:** The shared toolkit under every loss and gradient in the wiki: softmax, matrix gradients, least squares, sampling estimators and entropy-family divergences. Here $\log$ is the natural log, Jacobians use numerator layout `[m, n]`, and each row links to the card that derives it.

**Why/When:** Check it before hand-coding a loss, deriving a gradient or converting a metric between units. Most objectives in the later cards are one of these rows with new letters.

**Key eq:** For discrete data with empirical distribution $\hat p$ over $N$ samples, maximum likelihood, cross-entropy, forward KL and perplexity share one optimum, because $H(\hat p)$ does not depend on $\theta$:

$$
\arg\max_\theta \frac{1}{N} \sum_{n=1}^{N} \log p_\theta(x_n) = \arg\min_\theta H(\hat p, p_\theta) = \arg\min_\theta D_{\mathrm{KL}}(\hat p \Vert p_\theta) = \arg\min_\theta e^{H(\hat p, p_\theta)}
$$

**Quick Reference:**

| Concept | Formula | Canonical Home |
| --- | --- | --- |
| Softmax of logits $z$ at temperature $T$ | $p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}, \quad \frac{\partial p_i}{\partial z_j} = \frac{1}{T} p_i (\delta_{ij} - p_j)$ | [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) |
| Log-sum-exp over $n$ terms, $m = \max_i z_i$ | $\mathrm{LSE}(z) = m + \log \sum_i e^{z_i - m}, \quad \nabla \mathrm{LSE}(z) = \mathrm{softmax}(z), \quad m \le \mathrm{LSE}(z) \le m + \log n$ | [Log-Space Arithmetic and Log-Sum-Exp](../00_math/calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) |
| Jacobian of $f$; gradients of $x^\top A x$ and of a loss through $y = W x$, with $\delta = \partial L / \partial y$ | $J_{ij} = \frac{\partial f_i}{\partial x_j}, \quad \nabla_x (x^\top A x) = (A + A^\top) x, \quad \frac{\partial L}{\partial W} = \delta x^\top$ | [Jacobian and Matrix Calculus](../00_math/calculus_autodiff.md#jacobian-and-matrix-calculus) |
| Gradient descent with step $\eta$ on an $L$-smooth $f$ | $f(x - \eta \nabla f) \le f(x) - \eta \left(1 - \frac{L \eta}{2}\right) \Vert \nabla f(x) \Vert^2$ | [Taylor Expansion and Lipschitz Smoothness](../00_math/calculus_autodiff.md#taylor-expansion-and-lipschitz-smoothness) |
| Best approximation $A_k$ of rank $k$, singular values $\sigma_i$ | $A_k = \sum_{i \le k} \sigma_i u_i v_i^\top, \quad \Vert A - A_k \Vert_2 = \sigma_{k+1}, \quad \Vert A - A_k \Vert_F = \sqrt{\sum_{i \gt k} \sigma_i^2}$ | [SVD and Low-Rank Approximation](../00_math/linear_algebra.md#svd-and-low-rank-approximation) |
| Least squares, pseudoinverse and ridge | $A^\top A x = A^\top b, \quad x = A^{+} b = V \Sigma^{+} U^\top b, \quad x_{\mathrm{ridge}} = (A^\top A + \lambda_{\mathrm{ridge}} I)^{-1} A^\top b$ | [Linear Systems, Least Squares, and Pseudoinverse](../00_math/linear_algebra.md#linear-systems-least-squares-and-pseudoinverse) |
| Bayes rule; MAP with prior $\mathcal{N}(0, \tau^2 I)$ and noise variance $\sigma^2$, on the summed squared error | $P(\theta \mid \mathcal{D}) = \frac{P(\mathcal{D} \mid \theta) P(\theta)}{P(\mathcal{D})}, \quad \lambda_{\mathrm{ridge}} = \frac{\sigma^2}{\tau^2}$ | [Bayes Theorem](../00_math/probability_stats.md#bayes-theorem) · [MLE and MAP](../00_math/probability_stats.md#mle-and-map) |
| Log-derivative (score-function) trick | $\nabla_\theta \mathbb E_{p_\theta}[f(x)] = \mathbb E_{p_\theta}[f(x) \nabla_\theta \log p_\theta(x)]$ | [Log-Derivative Trick](../00_math/calculus_autodiff.md#log-derivative-trick) |
| Importance sampling from $q$, weights $w_i = p(x_i) / q(x_i)$ | $\mathbb E_p[f] = \mathbb E_q\left[\frac{p(x)}{q(x)} f(x)\right], \quad \mathrm{ESS} = \frac{(\sum_i w_i)^2}{\sum_i w_i^2}$ | [Monte Carlo and Importance Sampling](../00_math/probability_stats.md#monte-carlo-and-importance-sampling) |
| Mean of $N$ i.i.d. samples: 95% Wald interval, and Hoeffding for values in $[a, b]$ | $\bar X_N \pm 1.96 \frac{\hat\sigma}{\sqrt{N}}, \quad P(\lvert \bar X_N - \mu \rvert \ge \epsilon) \le 2 \exp\left(-\frac{2 N \epsilon^2}{(b - a)^2}\right)$ | [LLN, CLT, and Confidence Intervals](../00_math/probability_stats.md#lln-clt-and-confidence-intervals) · [Jensens Inequality and Concentration Bounds](../00_math/probability_stats.md#jensens-inequality-and-concentration-bounds) |
| Expected squared error at a fixed $x$, noise variance $\sigma^2$ | $\mathbb E_{\mathcal{D}, y}\left[(y - \hat f_{\mathcal{D}}(x))^2\right] = \mathrm{Bias}^2 + \mathrm{Variance} + \sigma^2$ | [Bias-Variance Tradeoff](../00_math/probability_stats.md#bias-variance-tradeoff) |
| Cross-entropy of target $p$ against $q = \mathrm{softmax}(z)$ | $H(P, Q) = -\sum_x p(x) \log q(x) = H(P) + D_{\mathrm{KL}}(P \Vert Q), \quad \nabla_z H(P, Q) = q - p$ | [Cross-Entropy](../00_math/information_theory.md#cross-entropy) |
| KL divergence, in general and between $\mathcal{N}(\mu_1, \sigma_1^2)$ and $\mathcal{N}(\mu_2, \sigma_2^2)$ | $\mathbb E_{x \sim P}\left[\log \frac{p(x)}{q(x)}\right] \ge 0, \quad \log \frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2 \sigma_2^2} - \frac{1}{2}$ | [KL Divergence](../00_math/information_theory.md#kl-divergence) |
| Jensen–Shannon with $M = \frac{P + Q}{2}$; total variation and Pinsker's bound in nats | $D_{\mathrm{JS}} = \frac{1}{2} D_{\mathrm{KL}}(P \Vert M) + \frac{1}{2} D_{\mathrm{KL}}(Q \Vert M), \quad \mathrm{TV} = \frac{1}{2} \sum_x \lvert p(x) - q(x) \rvert \le \sqrt{\frac{1}{2} D_{\mathrm{KL}}(P \Vert Q)}$ | [JS Divergence, TV, and Wasserstein](../00_math/information_theory.md#js-divergence-tv-and-wasserstein) · [Data Processing and Pinskers Inequalities](../00_math/information_theory.md#data-processing-and-pinskers-inequalities) |
| Mutual information and its InfoNCE bound with $K$ candidates | $I(X; Y) = D_{\mathrm{KL}}(P_{XY} \Vert P_X P_Y) = H(X) - H(X \mid Y) \ge \log K - \mathcal L_{\mathrm{InfoNCE}}$ | [Mutual Information and PMI](../00_math/information_theory.md#mutual-information-and-pmi) |
| Fisher information, $g = \nabla_\theta \log p_\theta(x)$ with $x \sim p_\theta$ | $F = \mathbb{E}[g g^\top] = -\mathbb{E}[\nabla_\theta^2 \log p_\theta(x)], \quad D_{\mathrm{KL}}(p_\theta \Vert p_{\theta + \delta}) \approx \frac{1}{2} \delta^\top F \delta$ | [Fisher Information](../00_math/information_theory.md#fisher-information) |

**Example:**

```python
import torch, torch.nn.functional as F
f = lambda *t: [round(float(v), 4) for v in torch.stack(t).flatten()]
kl = lambda a, b: (a * (a / b).log()).sum()
z, y = torch.tensor([2.0, 1.0, 0.0], requires_grad=True), torch.tensor([1]); p = z.detach().softmax(-1)
F.cross_entropy(z[None], y).backward()
print(f(z.grad), f(p - F.one_hot(y, 3)[0]))            # [0.6652, -0.7553, 0.09] [0.6652, -0.7553, 0.09]
P, Q = torch.tensor([0.7, 0.2, 0.1]), torch.tensor([0.4, 0.4, 0.2])
H, CE = -(P * P.log()).sum(), -(P * Q.log()).sum()
print(f(CE, H + kl(P, Q)), f(CE.exp(), 2 ** (CE / 0.6931472)))  # [0.9856, 0.9856] [2.6794, 2.6794]
print(f(0.5 * (P - Q).abs().sum(), (kl(P, Q) / 2).sqrt()))      # [0.3, 0.3031]
d = torch.tensor([0.1, -0.05, 0.02]); fisher = torch.diag(p) - torch.outer(p, p)  # Fisher of the logits
print(f(1e3 * kl(p, (z.detach() + d).softmax(-1)), 1e3 * 0.5 * d @ fisher @ d))   # [2.0365, 2.0772]
```

**Gotchas & Edge Cases:**

- **Units leak through the exponent:** `F.cross_entropy` returns nats, so perplexity is $e^H$. Reading a loss of 2.0 nats as bits reports 4.0 instead of 7.389. Pinsker's constant and the $\log K$ bound also need one base on both sides.
- **Exponentiate last:** corpus perplexity is the exponential of the token-weighted mean loss. Two equally long documents at 1 and 3 nats give 7.389, while averaging their perplexities gives 11.402. The same Jensen gap separates per-task from pooled reliability in [Pass@k vs Pass^k Reliability Metrics](../09_evaluation/agentic_metrics.md#passk-vs-passk-reliability-metrics).
- **Each training stage fixes its own KL order:** maximum likelihood minimizes $D_{\mathrm{KL}}(\hat p \Vert p_\theta)$, distillation puts the teacher first, the RLHF penalty is $D_{\mathrm{KL}}(\pi_\theta \Vert \pi_{\mathrm{ref}})$, and TRPO bounds $D_{\mathrm{KL}}(\pi_{\theta_{\mathrm{old}}} \Vert \pi_\theta)$. Copying a KL helper between them flips mass-covering into mode-seeking; see [Sign, Base, Direction, and Divisor Conventions](notation_glossary.md#sign-base-direction-and-divisor-conventions).
- **Ridge strength depends on the loss scale:** $\sigma^2 / \tau^2$ belongs to the summed squared error. For a mean over $N$ rows use $\sigma^2 / (N \tau^2)$. The decoupled decay in [AdamW and Decoupled Weight Decay](../02_deep_learning/optimizers.md#adamw-and-decoupled-weight-decay) is not this prior, because it bypasses the adaptive denominator.
- **Temperature appears twice in a gradient:** the softmax row gives one factor $1/T$, and softened distributions also differ by roughly $1/T$. That is why [Knowledge Distillation](../04_llm_training/compression.md#knowledge-distillation) multiplies its soft term by $T^2$; without it, raising $T$ quietly hands the loss to the hard labels.
- **InfoNCE saturates:** with $K = 256$ candidates the bound cannot exceed $\log 256 = 5.545$ nats, however informative the pair is. A loss near zero means "add negatives", not "all information captured".
- **Importance weights hide a tiny sample:** four samples with weights 1, 1, 1 and 9 have an effective sample size of 1.71. Check it wherever weights appear, including stale [PPO ratios](../06_rl/policy_gradients.md#trpo-and-proximal-policy-optimization) and [MPPI plans](../16_world_models/world_models_for_robotics.md#model-predictive-planning-in-learned-world-models).
- **The descent row is a full-batch guarantee:** it needs $\eta \lt 2 / L$ and says nothing about minibatch noise or adaptive optimizers. Real training often sits right at the limit, with sharpness near $2 / \eta$; see [Grokking and Loss Landscape Geometry](../02_deep_learning/training_dynamics.md#grokking-and-loss-landscape-geometry).
- **Fisher needs samples from the model:** averaging squared gradients over dataset labels gives the empirical Fisher, a different matrix. The quadratic KL approximation holds for the first one only, and only for small $\delta$.

**See:** [Surprisal and Bits vs Nats](../00_math/information_theory.md#surprisal-and-bits-vs-nats) · [Perplexity](../00_math/information_theory.md#perplexity) · [Hessian, Curvature, and Saddle Points](../00_math/calculus_autodiff.md#hessian-curvature-and-saddle-points) · [Forward vs Reverse-Mode Autodiff](../00_math/calculus_autodiff.md#forward-vs-reverse-mode-autodiff) · [RL, Alignment, and Preference Optimization Equations](#rl-alignment-and-preference-optimization-equations) · [Greek Letter Collisions Across AI and ML Subfields](notation_glossary.md#greek-letter-collisions-across-ai-and-ml-subfields) · **Learn more:** [The Matrix Cookbook](https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf) · [Visual Information Theory](https://colah.github.io/posts/2015-09-Visual-Information/) · [CS229 lecture notes](https://cs229.stanford.edu/notes2022fall/main_notes.pdf)

---

### Optimization, Normalization, and Sequence Backbone Equations

**What:** One-line update rules and layer equations for training and running sequence models: optimizers, schedules, normalization, attention, positions, caches, experts, adapters, scaling laws and recurrences. The model width is $d$, the width of one head is $d_h$ (written $d_k$ in the attention scale), and $\odot$ is elementwise.

**Why/When:** Use it when re-implementing a layer, porting hyperparameters between frameworks, or sizing a model on paper.

**Key eq:** Heavy-ball momentum, Adam's first moment, diagonal state space layers and (run backward in time) GAE are one recursion, with $(a, b) = (\mu, 1)$, $(\beta_1, 1 - \beta_1)$, $(\bar A, \bar B)$ and $(\gamma \lambda_{\mathrm{GAE}}, 1)$:

$$
s_t = a s_{t-1} + b u_t = b \sum_{k=0}^{t-1} a^k u_{t-k} \quad (s_0 = 0), \qquad \mathrm{gain} = \frac{b}{1 - a}, \qquad \mathrm{memory} \approx \frac{1}{1 - a} \ \mathrm{steps}
$$

**Quick Reference:**

| Concept | Formula | Canonical Home |
| --- | --- | --- |
| SGD with momentum $\mu$, no dampening | $b_t = \mu b_{t-1} + g_t, \quad \theta_{t+1} = \theta_t - \eta b_t$ | [SGD and Momentum](../02_deep_learning/optimizers.md#sgd-and-momentum) |
| Adam and AdamW: $m_t$, $v_t$ are running averages of $g_t$, $g_t^2$ with rates $\beta_1$, $\beta_2$; Adam has $\lambda_{\mathrm{wd}} = 0$ | $\hat m_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat v_t = \frac{v_t}{1 - \beta_2^t}, \quad \theta_{t+1} = \theta_t - \eta \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} - \eta \lambda_{\mathrm{wd}} \theta_t$ | [Adam](../02_deep_learning/optimizers.md#adam) · [AdamW and Decoupled Weight Decay](../02_deep_learning/optimizers.md#adamw-and-decoupled-weight-decay) |
| Muon: five iterations on the Nesterov momentum matrix $\tilde M_t$, then a step along $X_5$ | $X_0 = \frac{\tilde M_t}{\Vert \tilde M_t \Vert_F}, \quad X_{k+1} = a X_k + b (X_k X_k^\top) X_k + c (X_k X_k^\top)^2 X_k, \quad (a, b, c) = (3.4445, -4.7750, 2.0315)$ | [Muon](../02_deep_learning/optimizers.md#muon) |
| Linear warmup for $T_w$ steps, then cosine until step $T$ | $\eta_t = \eta_{\max} \frac{t + 1}{T_w}, \quad \eta_t = \eta_{\min} + \frac{1}{2} (\eta_{\max} - \eta_{\min}) \left(1 + \cos \frac{\pi (t - T_w)}{T - T_w}\right)$ | [Learning Rate Warmup and Schedules](../02_deep_learning/optimizers.md#learning-rate-warmup-and-schedules) |
| Global-norm gradient clipping at threshold $c$ | $g \leftarrow g \cdot \min\left(1, \frac{c}{\Vert g \Vert_2}\right)$ | [Gradient Clipping and Mixed Precision](../02_deep_learning/optimizers.md#gradient-clipping-and-mixed-precision) |
| Xavier uniform range and He normal variance | $w \sim \mathcal{U}(-a, a), \ a = \sqrt{\frac{6}{n_{\mathrm{in}} + n_{\mathrm{out}}}}, \quad w \sim \mathcal{N}\left(0, \frac{2}{n_{\mathrm{in}}}\right)$ | [Xavier and He Initialization](../02_deep_learning/training_dynamics.md#xavier-and-he-initialization) |
| LayerNorm (gain $g$, bias $\beta$) and RMSNorm (gain only) | $g \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta, \quad g \odot \frac{x}{\sqrt{\frac{1}{d} \sum_i x_i^2 + \epsilon}}$ | [Layer Normalization](../02_deep_learning/regularization_norm.md#layer-normalization) · [RMSNorm](../02_deep_learning/regularization_norm.md#rmsnorm) |
| Pre-norm residual block; SwiGLU with $d_{\mathrm{ff}} \approx \frac{8}{3} d$ | $h_{\ell+1} = h_\ell + F_\ell(\mathrm{Norm}(h_\ell)), \quad W_{\mathrm{down}}\left(\mathrm{SiLU}(W_{\mathrm{gate}} x) \odot (W_{\mathrm{up}} x)\right)$ | [Pre-Norm vs Post-Norm](../03_transformers/transformer_block.md#pre-norm-vs-post-norm) · [Feed-Forward Networks and SwiGLU](../03_transformers/transformer_block.md#feed-forward-networks-and-swiglu) |
| Attention with additive mask $M$ (0 keeps, $-\infty$ hides) | $\mathrm{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$ | [Scaled Dot-Product Attention](../03_transformers/attention.md#scaled-dot-product-attention) |
| RoPE, base $b$, rotated width $d$ of one head | $\theta_i = b^{-2i/d}, \quad (R_m q)^\top (R_n k) = q^\top R_{n - m} k$ | [Rotary Position Embedding](../03_transformers/embeddings_positional.md#rotary-position-embedding) |
| KV cache bytes for $L$ layers, $n_{\mathrm{kv}}$ KV heads, $b$ bytes per element, length $T$, batch $B$; then MLA | $M_{\mathrm{KV}} = 2 L n_{\mathrm{kv}} d_h b T B, \quad M_{\mathrm{KV,MLA}} = L (d_c + d_{\mathrm{rope}}) b T B$ | [KV Cache Mechanics and Memory Sizing](../05_llm_systems/inference_serving.md#kv-cache-mechanics-and-memory-sizing) |
| Sparse MoE output from experts $\mathrm{FFN}^{(i)}$ with gates $g_i$; balance loss with weight $\alpha$ over $E$ experts, token share $f_i$, mean probability $P_i$ | $y = \sum_{i \in \mathrm{TopK}(p)} g_i \mathrm{FFN}^{(i)}(x), \quad \mathcal L_{\mathrm{aux}} = \alpha E \sum_{i=1}^{E} f_i P_i$ | [Sparse Mixture of Experts](../03_transformers/moe.md#sparse-mixture-of-experts) · [Load Balancing and Routing Collapse](../03_transformers/moe.md#load-balancing-and-routing-collapse) |
| LoRA with rank $r$ and $B = 0$ at the start | $W' = W + \frac{\alpha}{r} B A, \quad B \in \mathbb{R}^{d_{\mathrm{out}} \times r}, \quad A \in \mathbb{R}^{r \times d_{\mathrm{in}}}$ | [LoRA Formulation and Scaling](../04_llm_training/peft.md#lora-formulation-and-scaling) |
| Chinchilla fit for $N$ parameters and $D$ training tokens | $L(N, D) = E + \frac{A}{N^{\alpha_N}} + \frac{B}{D^{\beta_D}}, \quad C \approx 6 N D$ | [Neural Scaling Laws and Chinchilla](../04_llm_training/pretraining_scaling.md#neural-scaling-laws-and-chinchilla) |
| State space layer, zero-order hold with step $\Delta$ | $h_t = \bar A h_{t-1} + \bar B x_t, \quad \bar A = e^{\Delta A}, \quad \bar B = A^{-1} (e^{\Delta A} - I) B$ | [Discretization with Zero-Order Hold and Bilinear Transform](../13_state_space_models/ssm_foundations.md#discretization-with-zero-order-hold-and-bilinear-transform) |
| Causal linear attention with feature map $\phi$ | $S_t = S_{t-1} + v_t \phi(k_t)^\top, \quad z_t = z_{t-1} + \phi(k_t), \quad y_t = \frac{S_t \phi(q_t)}{z_t^\top \phi(q_t)}$ | [Linear Attention and Kernel Feature Maps](../13_state_space_models/linear_rnns_hybrids.md#linear-attention-and-kernel-feature-maps) |

**Example:**

```python
import math
def run(a, b, n=3000, s=0.0):                    # s_t = a s_{t-1} + b u_t with constant input u = 1
    for _ in range(n): s = a * s + b
    return round(s, 3)
print(run(0.9, 1.0), run(0.9, 0.1), run(0.99 * 0.95, 1.0))      # 10.0 1.0 16.807
A, B, dt = -0.5, 2.0, 0.1; a = math.exp(dt * A)  # continuous steady state is -B / A = 4
print(run(a, (a - 1) / A * B), run(a, dt * B))   # 4.0 4.101
s = [0.05, 0.3, 1.0]                             # singular values going through five Muon iterations
for _ in range(5): s = [3.4445 * x - 4.7750 * x**3 + 2.0315 * x**5 for x in s]
print([round(x, 2) for x in s])                  # [0.76, 1.08, 0.7]
print(2 * 32 * 8 * 128 * 2 * 8192 / 2**30, "GiB of KV cache")   # 1.0 GiB of KV cache
print(16 * (4096 + 4096) / 4096**2)              # 0.0078125
```

**Gotchas & Edge Cases:**

- **Two momentum conventions, one factor of ten:** at 0.9 the PyTorch SGD form has gain 10 and Adam's averaged form has gain 1. A learning rate moved between them needs the factor $1 - \mu$ in the right direction, or one run diverges and the other crawls.
- **ε inside is not ε outside:** normalization layers add it under the root, Adam after the root. When the signal is zero, `eps=1e-5` under the root acts like 0.0032 outside it, about 316 times stronger.
- **Which width goes where:** the attention scale, RoPE frequencies and cache size use one head's width, SwiGLU uses the model width, and LoRA factors use the full width of the layer they wrap. Dividing scores by $\sqrt{d}$ raises no error and just flattens attention.
- **Decay follows the schedule:** AdamW shrinks weights by $\eta_t \lambda_{\mathrm{wd}}$, so warmup and cosine scale the decay too. On LoRA factors it pulls $BA$ toward zero, which means back to the frozen base model, not toward small weights.
- **The factor 2 is not universal:** it counts keys and values. MLA stores one shared latent instead, and state space or linear-attention layers store a fixed state with no $T$. Sum a hybrid model layer type by layer type.
- **Rank changes the update size:** raising $r$ from 8 to 64 at a fixed $\alpha$ divides the LoRA scale by 8. With the $\alpha / \sqrt{r}$ rule in [rsLoRA](../04_llm_training/peft.md#rslora-lora-dora-and-adalora) it falls only 2.83 times.
- **$6ND$ is a training count:** it is $2ND$ forward plus $4ND$ backward, without the attention term that grows with context. Using it for serving overstates forward compute three times, and in the Chinchilla row $A$, $B$ and $E$ are fitted constants, not matrices or experts.
- **Zero-order hold divides by $A$:** as $A \to 0$ the formula is 0/0 and its limit is $\Delta B$, so use `expm1`. Mamba's reference code (as of 2026-12) always uses $\Delta B$, which moves the steady state in the example from 4.0 to 4.101.
- **Step counters start in different places:** warmup uses $t + 1$ so the first step is not zero, while Adam's bias correction needs $t \ge 1$ or it divides by zero. Resuming with a reset optimizer step but a kept schedule step mixes the two.

**See:** [Generalized Advantage Estimation](../06_rl/policy_gradients.md#generalized-advantage-estimation) · [Multi-Head Latent Attention](../03_transformers/attention.md#multi-head-latent-attention) · [Parameter and FLOP Accounting](../03_transformers/transformer_block.md#parameter-and-flop-accounting) · [Mamba Training Stability, Initialization, and Discretization Tricks](../13_state_space_models/mamba.md#mamba-training-stability-initialization-and-discretization-tricks) · [Next-Generation Optimizers, Scaling Laws, and Disaggregated Inference Systems](../17_frontier/architectures_efficiency.md#next-generation-optimizers-scaling-laws-and-disaggregated-inference-systems) (as of 2026-12) · [Transformer Parameter, FLOP, and MFU Accounting](memory_parallelism_formulas.md#transformer-parameter-flop-and-mfu-accounting) · [KV Cache Sizing, Roofline Intensity, and Serving Throughput](memory_parallelism_formulas.md#kv-cache-sizing-roofline-intensity-and-serving-throughput) · **Learn more:** [torch.optim.AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) · [Muon](https://kellerjordan.github.io/posts/muon/) · [Rotary embeddings (EleutherAI)](https://blog.eleuther.ai/rotary-embeddings/) · [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)

---

### RL, Alignment, and Preference Optimization Equations

**What:** Returns, targets, advantages and losses from tabular RL to RLHF and preference optimization. Reward $r_t$ follows action $a_t$, $\mathrm{term}$ marks true termination, $\pi_{\theta_{\mathrm{old}}}$ collected the data, and $\pi_{\mathrm{ref}}$ is the frozen KL anchor. PPO is written as an objective to maximize; $\mathcal{L}$ with a leading minus is minimized.

**Why/When:** Check signs, masks and divisors here when implementing one of these losses or comparing two of them. Small convention changes alter the training problem without raising an error.

**Key eq:** The KL-regularized optimum is the reference tilted by exponentiated reward. The same tilt gives SAC's policy ($r = Q$, uniform reference, $\alpha_{\mathrm{ent}}$), MPPI weights ($r = -S$, $\lambda_{\mathrm{MPPI}}$) and energy-based models (uniform reference, $E = -r / \beta_{\mathrm{KL}}$):

$$
\max_\pi \ \mathbb E_{y \sim \pi}[r(x, y)] - \beta_{\mathrm{KL}} D_{\mathrm{KL}}(\pi \Vert \pi_{\mathrm{ref}}) = \beta_{\mathrm{KL}} \log Z(x), \qquad Z(x) = \mathbb E_{y \sim \pi_{\mathrm{ref}}}\left[e^{r(x, y) / \beta_{\mathrm{KL}}}\right]
$$

$$
\pi^\ast(y \mid x) = \frac{1}{Z(x)} \pi_{\mathrm{ref}}(y \mid x) e^{r(x, y) / \beta_{\mathrm{KL}}}
$$

**Quick Reference:**

| Concept | Formula | Canonical Home |
| --- | --- | --- |
| Return and advantage | $G_t = r_t + \gamma G_{t+1}, \quad A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s), \quad \sum_a \pi(a \mid s) A^\pi(s, a) = 0$ | [Markov Decision Processes and Returns](../06_rl/mdp_foundations.md#markov-decision-processes-and-returns) · [Policies, Value Functions, and Advantage](../06_rl/mdp_foundations.md#policies-value-functions-and-advantage) |
| Bellman optimality | $Q^\ast(s, a) = R(s, a) + \gamma \sum_{s'} P(s' \mid s, a) \max_{a'} Q^\ast(s', a')$ | [Bellman Expectation and Optimality Equations](../06_rl/mdp_foundations.md#bellman-expectation-and-optimality-equations) |
| TD error and GAE, with done = term or trunc at step $t$ | $\delta_t = r_t + \gamma (1 - \mathrm{term}) V(s_{t+1}) - V(s_t), \quad \hat A_t = \delta_t + \gamma \lambda_{\mathrm{GAE}} (1 - \mathrm{done}) \hat A_{t+1}$ | [Generalized Advantage Estimation](../06_rl/policy_gradients.md#generalized-advantage-estimation) |
| Policy gradient, and the loss that code minimizes ($\mathrm{sg}$ = stop-gradient) | $\nabla_\theta J = \mathbb{E}\left[\sum_t \gamma^t \nabla_\theta \log \pi_\theta(a_t \mid s_t) G_t\right], \quad \mathcal{L} = -\mathrm{mean}\left(\log \pi_\theta(a_t \mid s_t) \ \mathrm{sg}[G_t]\right)$ | [Policy Gradient Theorem and REINFORCE](../06_rl/policy_gradients.md#policy-gradient-theorem-and-reinforce) |
| PPO clipped objective (maximize), $\rho_t = \pi_\theta / \pi_{\theta_{\mathrm{old}}}$ | $\mathbb E_t\left[\min\left(\rho_t \hat A_t, \ \mathrm{clip}(\rho_t, 1 - \epsilon_{\mathrm{clip}}, 1 + \epsilon_{\mathrm{clip}}) \hat A_t\right)\right]$ | [TRPO and Proximal Policy Optimization](../06_rl/policy_gradients.md#trpo-and-proximal-policy-optimization) |
| Double DQN target, target network $\bar\theta$ | $y = r + \gamma (1 - \mathrm{term}) Q_{\bar\theta}\left(s', \arg\max_{a'} Q_\theta(s', a')\right)$ | [Double DQN and Overestimation Bias](../06_rl/value_based.md#double-dqn-and-overestimation-bias) |
| SAC target with $a' \sim \pi_\theta$, and the Polyak update | $y = r + \gamma (1 - \mathrm{term}) \left(\min_i Q_{\bar\phi_i}(s', a') - \alpha_{\mathrm{ent}} \log \pi_\theta(a' \mid s')\right), \quad \bar\phi \leftarrow \tau_{\mathrm{tgt}} \phi + (1 - \tau_{\mathrm{tgt}}) \bar\phi$ | [Continuous Control with DDPG, TD3, and SAC](../06_rl/policy_gradients.md#continuous-control-with-ddpg-td3-and-sac) |
| Potential-based shaping with potential $\Phi$ | $F = \gamma \Phi(s') - \Phi(s), \quad Q'^\ast(s, a) = Q^\ast(s, a) - \Phi(s)$ | [Potential-Based Reward Shaping](../06_rl/exploration_rewards.md#potential-based-reward-shaping) |
| Token reward in LLM PPO, reward-model score on the last token $T$ | $\tilde r_t = \mathbf{1}[t = T] R_{\mathrm{RM}} - \beta_{\mathrm{KL}} \log \frac{\pi_\theta(y_t \mid s_t)}{\pi_{\mathrm{ref}}(y_t \mid s_t)}$ | [Token-Level LLM PPO and KL Penalty Variants](../07_rl_for_llms/policy_optimization.md#token-level-llm-ppo-and-kl-penalty-variants) |
| Estimators of $D_{\mathrm{KL}}(\pi_\theta \Vert \pi_{\mathrm{ref}})$ from tokens of $\pi_\theta$, with $r = \pi_{\mathrm{ref}} / \pi_\theta$ | $k_1 = -\log r, \quad k_2 = \frac{1}{2} (\log r)^2, \quad k_3 = r - \log r - 1 \ge 0$ | [Token-Level LLM PPO and KL Penalty Variants](../07_rl_for_llms/policy_optimization.md#token-level-llm-ppo-and-kl-penalty-variants) |
| Bradley–Terry reward model, chosen $y_w$, rejected $y_l$ | $P(y_w \succ y_l) = \sigma(r_w - r_l), \quad \mathcal L_{\mathrm{BT}} = -\log \sigma(r_w - r_l)$ | [Bradley-Terry Pairwise Preference Modeling](../07_rl_for_llms/reward_models.md#bradley-terry-pairwise-preference-modeling) |
| GRPO with $G$ rollouts per prompt, group std $s$ with divisor $G - c$ for $c \in \lbrace 0, 1 \rbrace$, clipped term $L_{i,t}^{\mathrm{clip}}$ | $A_i = \frac{R_i - \bar R}{s + \epsilon_{\mathrm{std}}}, \quad \mathcal{L} = -\frac{1}{G} \sum_{i=1}^{G} \frac{1}{\lvert y_i \rvert} \sum_t \left[L_{i,t}^{\mathrm{clip}} - \beta_{\mathrm{KL}} k_{3,i,t}\right]$ | [Group Relative Policy Optimization](../07_rl_for_llms/policy_optimization.md#group-relative-policy-optimization) |
| RLOO leave-one-out baseline | $A_i = R_i - \frac{1}{G - 1} \sum_{j \ne i} R_j = \frac{G}{G - 1} (R_i - \bar R)$ | [RLOO and REINFORCE++ Baselines](../07_rl_for_llms/policy_optimization.md#rloo-and-reinforce-baselines) |
| DPO with implicit reward $\hat r = \beta_{\mathrm{KL}} \log (\pi_\theta / \pi_{\mathrm{ref}})$, and its gradient weight | $\mathcal L_{\mathrm{DPO}} = -\log \sigma(\hat r_w - \hat r_l), \quad \mathrm{weight} = \beta_{\mathrm{KL}} \sigma(\hat r_l - \hat r_w)$ | [Direct Preference Optimization](../07_rl_for_llms/preference_optimization.md#direct-preference-optimization) · [DPO Gradient Mechanics and Implicit Reward](../07_rl_for_llms/preference_optimization.md#dpo-gradient-mechanics-and-implicit-reward) |
| IPO on the log-ratio gap $h$; SimPO without a reference model | $\left(h - \frac{1}{2 \beta_{\mathrm{KL}}}\right)^2, \quad -\log \sigma\left(\frac{\beta_{\mathrm{SimPO}}}{\lvert y_w \rvert} \log \pi_\theta(y_w \mid x) - \frac{\beta_{\mathrm{SimPO}}}{\lvert y_l \rvert} \log \pi_\theta(y_l \mid x) - \gamma_{\mathrm{margin}}\right)$ | [IPO and SimPO Objectives](../07_rl_for_llms/preference_optimization.md#ipo-and-simpo-objectives) |
| KTO for desirable and undesirable responses, $u = \log (\pi_\theta / \pi_{\mathrm{ref}})$, detached $z_{\mathrm{ref}}$ | $\lambda_D \left(1 - \sigma(\beta_{\mathrm{KL}} (u - z_{\mathrm{ref}}))\right), \quad \lambda_U \left(1 - \sigma(\beta_{\mathrm{KL}} (z_{\mathrm{ref}} - u))\right)$ | [KTO and Unpaired Preference Learning](../07_rl_for_llms/preference_optimization.md#kto-and-unpaired-preference-learning) |
| ORPO with length-normalized response probabilities $\bar P_\theta$ and odds $O_\theta(y \mid x) = \bar P_\theta(y \mid x) / (1 - \bar P_\theta(y \mid x))$ | $\mathcal L_{\mathrm{ORPO}} = \mathbb E[\mathcal L_{\mathrm{SFT}}(x, y_w) - \lambda_{\mathrm{ORPO}} \log \sigma(\log(O_\theta(y_w \mid x) / O_\theta(y_l \mid x)))]$ | [ORPO and DPO Failure Modes](../07_rl_for_llms/preference_optimization.md#orpo-and-dpo-failure-modes) |

**Example:**

```python
import torch
f = lambda t: [round(v, 3) + 0.0 for v in t.tolist()]
ref, r, beta = torch.tensor([0.5, 0.3, 0.2]), torch.tensor([0.0, 1.0, 2.0]), 0.5
Z = (ref * (r / beta).exp()).sum(); pi = ref * (r / beta).exp() / Z
value = (pi * r).sum() - beta * (pi * (pi / ref).log()).sum()   # reward minus KL penalty at the optimum
print(f(pi), round(value.item(), 4), round((beta * Z.log()).item(), 4))  # [0.037, 0.163, 0.801] 1.3064 1.3064
rhat = beta * (pi / ref).log(); print(f(rhat - rhat[0]))        # [0.0, 1.0, 2.0]
R = torch.tensor([1., 1., 0., 0.]); c = R - R.mean()            # two of four rollouts are correct
print([f(v)[0] for v in (c, c * 4 / 3, c / R.std(correction=0), c / R.std(correction=1))])  # [0.5, 0.667, 1.0, 0.866]
rho, A = torch.tensor([1.5, 1.5]), torch.tensor([1.0, -1.0]); clip = rho.clamp(0.8, 1.2)
print(f(torch.min(rho * A, clip * A)), f(-torch.max(-rho * A, -clip * A)))  # [1.2, -1.5] [1.2, -1.5]
print(f(-torch.min(-rho * A, -clip * A)))                       # [1.5, -1.2]
```

**Gotchas & Edge Cases:**

- **Two ratios point in opposite directions:** PPO's $\rho_t$ has $\pi_\theta$ on top and $\pi_{\theta_{\mathrm{old}}}$ below. The KL estimators use $r = \pi_{\mathrm{ref}} / \pi_\theta$, with another model and $\pi_\theta$ below. Feeding $\rho_t$ into $k_3$ measures neither penalty.
- **A frozen anchor and a moving one:** $\pi_{\mathrm{ref}}$ stays at the SFT checkpoint, while $\pi_{\theta_{\mathrm{old}}}$ refreshes every rollout. Swapping them removes either the KL anchor or the trust region, and nothing crashes.
- **Negating PPO turns min into max:** as a loss it is `max(-ratio * A, -clipped * A)`. Keeping `min` leaves the full 1.5 in place for a good action already past the clip range, which is exactly the push that clipping should remove.
- **Same group, four advantage scales:** rewards `[1, 1, 0, 0]` give 0.5 when centered, 0.667 with RLOO, 1.0 with GRPO's population std and 0.866 with Bessel's correction. Re-tune the learning rate, clip threshold and $\beta_{\mathrm{KL}}$ whenever the estimator or library changes.
- **Only $r / \beta_{\mathrm{KL}}$ matters:** multiplying reward-model scores by 10 equals dividing $\beta_{\mathrm{KL}}$ by 10. The same holds for SAC's $\alpha_{\mathrm{ent}}$ and MPPI's $\lambda_{\mathrm{MPPI}}$, so normalizing rewards silently changes how sharp the optimal policy is.
- **Several betas, several scales:** $\beta_{\mathrm{KL}}$ near 0.1 is a KL weight in DPO, sets the target gap $1 / (2 \beta_{\mathrm{KL}}) = 5$ in IPO, and is replaced in SimPO by a reward scale of 2.0 to 2.5. Sharing one config key across these losses breaks at least one of them.
- **Sum or mean log-probs:** DPO, KTO and RLOO need the summed response log-prob, while SimPO divides by length and [GSPO](../07_rl_for_llms/policy_optimization.md#sequence-level-and-clipped-importance-ratios) averages the token log-ratio. Mixing them rescales $\beta_{\mathrm{KL}}$ by response length.
- **Mask with term, not done:** every bootstrapped row (GAE's $\delta_t$, Double DQN, SAC) keeps the next value when an episode is only cut by a time limit. Only the GAE recursion also stops on truncation.
- **The $\gamma^t$ in the exact gradient is usually dropped:** common code weights every step by $G_t$ or $\hat A_t$ alone. That keeps late steps learning, but it is no longer the gradient of the discounted objective.

**See:** [KL-Regularized Objective and Optimal Policy](../07_rl_for_llms/rlhf_pipeline.md#kl-regularized-objective-and-optimal-policy) · [DAPO and Dr GRPO Fixes](../07_rl_for_llms/policy_optimization.md#dapo-and-dr-grpo-fixes) · [ORPO and DPO Failure Modes](../07_rl_for_llms/preference_optimization.md#orpo-and-dpo-failure-modes) · [Model-Predictive Planning in Learned World Models](../16_world_models/world_models_for_robotics.md#model-predictive-planning-in-learned-world-models) · [Energy-Based Models and Partition Functions](../11_generative_models/flows_ebms.md#energy-based-models-and-partition-functions) · [Sign, Base, Direction, and Divisor Conventions](notation_glossary.md#sign-base-direction-and-divisor-conventions) · [RL, Alignment, and Reasoning Failure Modes](failure_modes_fixes.md#rl-alignment-and-reasoning-failure-modes) · **Learn more:** [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html) · [Policy Gradient Algorithms (Lil'Log)](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/) · [Approximating KL Divergence](http://joschu.net/blog/kl-approx.html) · [Direct Preference Optimization](https://arxiv.org/abs/2305.18290)

---

### Generative Modeling, Vision, and World Model Equations

**What:** Training objectives and sampling rules for generative models, the standard overlap and camera formulas from vision, and latent world-model losses. Each time-dependent row names its own direction, because $x_0$ is clean data in diffusion but pure noise in this wiki's flow matching.

**Why/When:** Use it to convert between noise, data, velocity and score predictions, to check a camera or box formula, or to read a Dreamer-style loss.

**Key eq:** Every Gaussian path mixes data and noise as below. DDPM uses $(a, \sigma) = (\sqrt{\bar\alpha_t}, \sqrt{1 - \bar\alpha_t})$ and this wiki's flow matching uses $(t, 1 - t)$. The score, the mean noise and the mean clean sample are then linear in each other:

$$
x = a x_{\mathrm{data}} + \sigma \epsilon, \qquad \nabla_x \log p(x) = -\frac{\mathbb{E}[\epsilon \mid x]}{\sigma}, \qquad \mathbb{E}[x_{\mathrm{data}} \mid x] = \frac{x - \sigma \mathbb{E}[\epsilon \mid x]}{a} = \frac{x + \sigma^2 \nabla_x \log p(x)}{a}
$$

**Quick Reference:**

| Concept | Formula | Canonical Home |
| --- | --- | --- |
| VAE evidence lower bound, encoder $\mathcal{N}(\mu, \mathrm{diag}(\sigma^2))$, prior $\mathcal{N}(0, I)$ | $\log p_\theta(x) \ge \mathbb E_{q_\phi(z \mid x)}[\log p_\theta(x \mid z)] - \frac{1}{2} \sum_j (\mu_j^2 + \sigma_j^2 - 1 - \log \sigma_j^2)$ | [Variational Autoencoders and the ELBO](../11_generative_models/autoencoders_vae.md#variational-autoencoders-and-the-elbo) |
| GAN at the optimal discriminator | $D^\ast(x) = \frac{p_d(x)}{p_d(x) + p_g(x)}, \quad V(D^\ast, G) = -\log 4 + 2 D_{\mathrm{JS}}(p_d \Vert p_g)$ | [GAN Minimax Objective and JS Divergence](../11_generative_models/gans.md#gan-minimax-objective-and-js-divergence) |
| WGAN-GP critic loss, real $x$, fake $\tilde x$, mixed $\hat x$ | $\mathbb{E}[f(\tilde x)] - \mathbb{E}[f(x)] + \lambda_{\mathrm{GP}} \mathbb{E}\left[(\Vert \nabla_{\hat x} f(\hat x) \Vert_2 - 1)^2\right]$ | [Wasserstein GAN and Gradient Penalty](../11_generative_models/gans.md#wasserstein-gan-and-gradient-penalty) |
| Normalizing flow with density direction $z = f(x)$; continuous flow with velocity $v_\theta$, base at $t = 0$ | $\log p_X(x) = \log p_Z(f(x)) + \log \left\lvert \det \frac{\partial f(x)}{\partial x} \right\rvert, \quad \log p_1(z(1)) = \log p_0(z(0)) - \int_0^1 \mathrm{Tr}\left(\frac{\partial v_\theta}{\partial z}\right) dt$ | [Change of Variables and Normalizing Flows](../11_generative_models/flows_ebms.md#change-of-variables-and-normalizing-flows) · [Continuous Normalizing Flows and Hutchinson Trace](../11_generative_models/flows_ebms.md#continuous-normalizing-flows-and-hutchinson-trace) |
| Energy-based model and its score | $p_\theta(x) = \frac{e^{-E_\theta(x)}}{Z_\theta}, \quad \nabla_x \log p_\theta(x) = -\nabla_x E_\theta(x)$ | [Energy-Based Models and Partition Functions](../11_generative_models/flows_ebms.md#energy-based-models-and-partition-functions) |
| DDPM: $x_0$ is **data** at $t = 0$, noise at $t = T$ | $x_t = \sqrt{\bar\alpha_t} x_0 + \sqrt{1 - \bar\alpha_t} \epsilon, \quad L_{\mathrm{simple}} = \mathbb{E} \Vert \epsilon - \epsilon_\theta(x_t, t) \Vert^2$ | [Forward Noising and DDPM Reverse Process](../11_generative_models/diffusion.md#forward-noising-and-ddpm-reverse-process) |
| Diffusion v-prediction ($x_0$ is data), $a_t = \sqrt{\bar\alpha_t}$, $\sigma_t = \sqrt{1 - \bar\alpha_t}$ | $v_t = a_t \epsilon - \sigma_t x_0, \quad \hat x_0 = a_t x_t - \sigma_t \hat v, \quad \hat\epsilon = \sigma_t x_t + a_t \hat v$ | [Epsilon, x0, and v-Prediction Parameterizations](../11_generative_models/diffusion.md#epsilon-x0-and-v-prediction-parameterizations) |
| Classifier-free guidance, $s = 1$ means no guidance | $\tilde\epsilon = \epsilon_\theta(x_t, \varnothing) + s \left[\epsilon_\theta(x_t, c) - \epsilon_\theta(x_t, \varnothing)\right]$ | [Classifier-Free Guidance and Guidance Schedules](../11_generative_models/diffusion.md#classifier-free-guidance-and-guidance-schedules) |
| Flow matching: $x_0$ is **noise** at $t = 0$, $x_1$ is data at $t = 1$ | $x_t = (1 - t) x_0 + t x_1, \quad L_{\mathrm{CFM}} = \mathbb{E} \Vert u_\theta(x_t, t) - (x_1 - x_0) \Vert^2, \quad x_{t+h} = x_t + h u_\theta(x_t, t)$ | [Conditional Flow Matching Objective](../11_generative_models/flow_matching.md#conditional-flow-matching-objective) |
| InfoNCE over $K$ candidates, unit-norm embeddings, temperature $T$ | $\mathcal{L} = -\mathbb{E}\left[\log \frac{\exp(q^\top k_{+} / T)}{\sum_{j=1}^{K} \exp(q^\top k_j / T)}\right]$ | [Contrastive Learning and InfoNCE Loss](../12_computer_vision/self_supervised.md#contrastive-learning-and-infonce-loss) |
| Convolution output size: kernel $k$, padding $p$, stride $s$, dilation $d$ | $H_{\mathrm{out}} = \left\lfloor \frac{H + 2p - d(k - 1) - 1}{s} \right\rfloor + 1$ | [2D Convolutions, Stride, Padding, and Receptive Field](../12_computer_vision/cnns.md#2d-convolutions-stride-padding-and-receptive-field) |
| Box and mask overlap, enclosing box $C$ | $\mathrm{GIoU} = \mathrm{IoU} - \frac{\lvert C \rvert - \lvert A \cup B \rvert}{\lvert C \rvert}, \quad \mathrm{Dice} = \frac{2 \cdot \mathrm{IoU}}{1 + \mathrm{IoU}}$ | [Bounding Boxes, IoU, GIoU, and CIoU Losses](../12_computer_vision/detection.md#bounding-boxes-iou-giou-and-ciou-losses) · [Segmentation Losses and Class Imbalance](../12_computer_vision/segmentation.md#segmentation-losses-and-class-imbalance) |
| Pinhole projection with world-to-camera $(R, t)$; epipolar constraint for $X_2 = R X_1 + t$ | $z_c [u, v, 1]^\top = K (R X_w + t), \quad x_2^\top F x_1 = 0, \quad F = K_2^{-\top} E K_1^{-1}, \quad E = [t]_{\times} R$ | [Pinhole Camera Model, Intrinsics, and Extrinsics](../12_computer_vision/geometry_3d.md#pinhole-camera-model-intrinsics-and-extrinsics) · [Epipolar Geometry, Triangulation, and PnP](../12_computer_vision/geometry_3d.md#epipolar-geometry-triangulation-and-pnp) |
| NeRF rendering, density $\sigma_i$, sample spacing $\delta_i$ | $C = \sum_i T_i \alpha_i c_i, \quad \alpha_i = 1 - e^{-\sigma_i \delta_i}, \quad T_i = \prod_{j \lt i} (1 - \alpha_j)$ | [Neural Radiance Fields and Volume Rendering](../12_computer_vision/geometry_3d.md#neural-radiance-fields-and-volume-rendering) |
| RSSM loss (DreamerV3 form), posterior $q$, prior $p$, $\beta_{\mathrm{dyn}} = 1$, $\beta_{\mathrm{rep}} = 0.1$ | $-\log p(x_t, r_t, c_t \mid h_t, z_t) + \beta_{\mathrm{dyn}} \max\left(1, D_{\mathrm{KL}}(\mathrm{sg}(q) \Vert p)\right) + \beta_{\mathrm{rep}} \max\left(1, D_{\mathrm{KL}}(q \Vert \mathrm{sg}(p))\right)$ | [Recurrent State-Space Models and Stochastic Latents](../16_world_models/latent_world_models.md#recurrent-state-space-models-and-stochastic-latents) |
| Dreamer return in imagination, continue probability $c_t$, critic $v_t$, horizon $H$ | $R_t^\lambda = r_t + \gamma c_t \left[(1 - \lambda) v_{t+1} + \lambda R_{t+1}^\lambda\right], \quad R_H^\lambda = v_H$ | [Dreamer Imagination Rollouts and Actor-Critic Learning](../16_world_models/latent_world_models.md#dreamer-imagination-rollouts-and-actor-critic-learning) |

**Example:**

```python
import numpy as np
m, v, x = 2.0, 0.25, 1.3                               # 1D data N(m, v) and one noisy observation x
def posterior(a, s):                                   # path x = a * data + s * eps, solved exactly
    var = a * a * v + s * s; eps, score = s * (x - a * m) / var, -(x - a * m) / var
    return [round(q, 4) for q in (eps, -s * score, (x - s * eps) / a, (x + s * s * score) / a)]
print(posterior(0.6, 0.8))                             # [0.1096, 0.1096, 2.0205, 2.0205]
t = 0.7; eps, _, data, _ = posterior(t, 1 - t); u = data - eps            # flow time: 0 is noise, 1 is data
print(round(x + (1 - t) * u, 4) == data, round(x - t * u, 4) == eps)      # True True
giou = 0 / 8 - (10 - 8) / 10                           # disjoint 2x2 boxes one unit apart, enclosing area 10
al = 1 - np.exp(-np.array([0.5, 2.0, 4.0]) * 0.5); w = np.cumprod(np.r_[1, 1 - al[:-1]]) * al
print(giou, w.round(3).tolist(), round(float(w.sum()), 3))                # -0.2 [0.221, 0.492, 0.248] 0.961
```

**Gotchas & Edge Cases:**

- **`x0` changes sides between rows:** it is data in DDPM, DDIM, v-prediction and SD3, and noise in this wiki's flow matching. Name tensors `data` and `noise` at every library boundary; the shapes never warn you.
- **Three velocities share one letter:** diffusion uses $a_t \epsilon - \sigma_t x_0$, this wiki's flow uses data minus noise, and SD3 uses noise minus data. Feeding one to another's sampler integrates away from the data.
- **DDPM and flow states differ in scale:** converting divides the state by $a + \sigma$, which reaches 1.414 at $\bar\alpha_t = 0.5$. Changing only the time feeds the network inputs up to 41% too large; see [Flow Matching vs Diffusion Equivalence](../11_generative_models/flow_matching.md#flow-matching-vs-diffusion-equivalence).
- **Guidance scales are off by one:** this wiki's $s$ equals the original paper's $w + 1$. Entering $w = 0$ for "no guidance" as $s = 0$ samples the unconditional model.
- **$\sigma$ means three things in one table:** a VAE posterior standard deviation (networks usually output $\log \sigma^2$), a diffusion noise level, and NeRF density per unit length. Multiplying NeRF density by the wrong spacing is a units error, not a tuning problem.
- **Reductions rescale the KL:** the ELBO sums over latents and over pixels. Averaging a 64 by 64 RGB reconstruction loss while summing the KL makes the KL 12,288 times stronger, and the encoder stops using the image.
- **Temperature and log-scale are inverse:** InfoNCE divides by $T$, while [CLIP](../14_multimodal_vlm/contrastive_vl.md#clip-dual-encoder-contrastive-pretraining) multiplies by $e^t$ with a learned $t$. The usual $T = 0.07$ is $t = 2.659$, so writing 0.07 into the $t$ slot gives a logit scale of 1.07 instead of 14.3.
- **World-to-camera is not a camera pose:** the pinhole row's $t$ is not the camera position, which is $-R^\top t$. The robotics card uses camera-to-world poses such as $T_{WC}$, so invert before mixing the two.
- **Continue flags already hold termination:** Dreamer's $c_t$ is a learned probability that replaces $1 - \mathrm{term}$. Some code also folds $\gamma$ into the training target of $c_t$, and multiplying by $\gamma$ again then discounts twice.

**See:** [DDIM and High-Order Diffusion Samplers](../11_generative_models/diffusion.md#ddim-and-high-order-diffusion-samplers) · [Score-Based SDEs and Probability Flow ODE](../11_generative_models/diffusion.md#score-based-sdes-and-probability-flow-ode) · [Joint-Embedding Predictive Architecture Foundations](../16_world_models/jepa_predictive.md#joint-embedding-predictive-architecture-foundations) · [3D Gaussian Splatting and Differentiable Rasterization](../12_computer_vision/geometry_3d.md#3d-gaussian-splatting-and-differentiable-rasterization) · [World Action Models and Unified Video-Policy Foundation Models](../17_frontier/world_models.md#world-action-models-and-unified-video-policy-foundation-models) (as of 2026-12) · [Choosing Generative, Vision, and World-Model Paradigms](decision_trees.md#choosing-generative-vision-and-world-model-paradigms) · **Learn more:** [What are Diffusion Models? (Lil'Log)](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) · [Score-based generative modeling](https://yang-song.net/blog/2021/score/) · [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) · [DreamerV3](https://arxiv.org/abs/2301.04104)

---

### Robotics Kinematics, Control, and Evaluation Statistics Equations

**What:** Formulas that turn a policy output into motion, and motion into a defensible success rate: poses, Jacobians, controllers, filters, sampling planners, action chunks, rank metrics, intervals, paired tests and ratings. Letters such as $K$, $R$ and $\lambda$ change meaning between rows, so each row defines its own.

**Why/When:** Use it when wiring a policy to a controller, sizing a robot or agent evaluation, or checking whether a reported gain is real.

**Key eq:** Damped inverse kinematics, ridge regression and the Kalman gain are one regularized inverse. Setting $P^- = I$, $H = J$ and $R = \lambda^2 I$ in the last formula gives the first, with $\lambda_{\mathrm{ridge}} = \lambda^2$:

$$
J^\top (J J^\top + \lambda^2 I)^{-1} = (J^\top J + \lambda^2 I)^{-1} J^\top, \qquad K = P^- H^\top (H P^- H^\top + R)^{-1}
$$

**Quick Reference:**

| Concept | Formula | Canonical Home |
| --- | --- | --- |
| Pose $T_{WE}$ of hand frame $E$ in world $W$, camera frame $C$ | $x_W = R_{WE} x_E + p_{WE}, \quad T_{WC} = T_{WE} T_{EC}, \quad T_{WE}^{-1} = \left(R_{WE}^\top, \ -R_{WE}^\top p_{WE}\right)$ | [Coordinate Frames, SE3 Transforms, and Rotations](../15_robotics_embodied/robotics_basics.md#coordinate-frames-se3-transforms-and-rotations) |
| Rotation distance; rotation delta in body axes, then in world axes | $\arccos \frac{\mathrm{tr}(R_1^\top R_2) - 1}{2}, \quad R_t^\top R_{t+1}, \quad R_{t+1} R_t^\top$ | [Coordinate Frames, SE3 Transforms, and Rotations](../15_robotics_embodied/robotics_basics.md#coordinate-frames-se3-transforms-and-rotations) · [Action Spaces, Proprioception, and State Representations](../15_robotics_embodied/robotics_basics.md#action-spaces-proprioception-and-state-representations) |
| Jacobian $J(q)$: joint to hand velocity, applied hand force $F$ to joint torque | $\dot x = J(q) \dot q, \quad \tau = J^\top F$ | [Forward and Inverse Kinematics and Jacobians](../15_robotics_embodied/robotics_basics.md#forward-and-inverse-kinematics-and-jacobians) |
| Damped least-squares step, damping $\lambda$, singular values $\sigma_i$ of $J$ | $\Delta q = J^\top (J J^\top + \lambda^2 I)^{-1} \Delta x, \quad \mathrm{gain}_i = \frac{\sigma_i}{\sigma_i^2 + \lambda^2} \le \frac{1}{2 \lambda}$ | [Forward and Inverse Kinematics and Jacobians](../15_robotics_embodied/robotics_basics.md#forward-and-inverse-kinematics-and-jacobians) |
| PID with error $e = x_d - x$; impedance with stiffness $K$, damping $D$, damping ratio $\zeta$ | $u = K_p e + K_i \int e \ dt + K_d \dot e, \quad \tau = J^\top \left(K (x_d - x) - D \dot x\right) + g(q), \quad D = 2 \zeta \sqrt{K m}$ | [Control Loops, PID, Impedance, and Whole-Body Control](../15_robotics_embodied/robotics_basics.md#control-loops-pid-impedance-and-whole-body-control) |
| Kalman filter: dynamics $F$, sensor matrix $H$, noise covariances $Q$ and $R$, gain $K$, reading $y$ | $P^- = F P F^\top + Q, \quad K = P^- H^\top (H P^- H^\top + R)^{-1}, \quad \hat x = \hat x^- + K (y - H \hat x^-)$ | [State Estimation, Contact Dynamics, and Safety Limits](../15_robotics_embodied/robotics_basics.md#state-estimation-contact-dynamics-and-safety-limits) |
| Friction cone; two-finger grip on mass $m$ accelerating upward at $a$ | $\Vert f_t \Vert \le \mu f_n, \quad f_{\mathrm{grip}} \ge \frac{m (g + a)}{2 \mu}$ | [State Estimation, Contact Dynamics, and Safety Limits](../15_robotics_embodied/robotics_basics.md#state-estimation-contact-dynamics-and-safety-limits) |
| MPPI over candidates $A^{(i)}$ with predicted **costs** $S_i$ | $w_i = \frac{e^{-(S_i - S_{\min}) / \lambda_{\mathrm{MPPI}}}}{\sum_j e^{-(S_j - S_{\min}) / \lambda_{\mathrm{MPPI}}}}, \quad A \leftarrow \sum_i w_i A^{(i)}$ | [Model-Predictive Planning in Learned World Models](../16_world_models/world_models_for_robotics.md#model-predictive-planning-in-learned-world-models) |
| Temporal ensembling of overlapping chunks, $i = 0$ is the **oldest** prediction | $a_t = \frac{\sum_i w_i A_t[i]}{\sum_i w_i}, \quad w_i = e^{-m i}$ | [Action Chunking and Temporal Ensembling](../15_robotics_embodied/robot_learning.md#action-chunking-and-temporal-ensembling) |
| Quantile action scaling with 1% and 99% quantiles | $\tilde a = \mathrm{clip}\left(\frac{2 (a - q_{01})}{q_{99} - q_{01} + \varepsilon} - 1, -1, 1\right)$ | [Data Quality, Action Normalization, and Leakage in Robot Learning](../15_robotics_embodied/sim2real_data.md#data-quality-action-normalization-and-leakage-in-robot-learning) |
| MMRV over $N$ policies, real success $R_i$, simulated success $S_i$ | $\frac{1}{N} \sum_{i=1}^{N} \max_j \ \lvert R_i - R_j \rvert \cdot \mathbf{1}\left[(S_i \lt S_j) \ne (R_i \lt R_j)\right]$ | [Simulation Benchmarks and SIMPLER Evaluation](../15_robotics_embodied/embodied_reasoning_eval.md#simulation-benchmarks-and-simpler-evaluation) |
| Wilson interval for $k$ successes in $n$ trials, $\hat p = k / n$, $z = 1.96$ for 95% | $\frac{1}{1 + z^2 / n} \left(\hat p + \frac{z^2}{2n} \pm z \sqrt{\frac{\hat p (1 - \hat p)}{n} + \frac{z^2}{4 n^2}}\right)$ | [Statistical Power, Sample Sizing, and Confidence Intervals](../09_evaluation/eval_design.md#statistical-power-sample-sizing-and-confidence-intervals) |
| Paired comparison on $n$ shared items, $d_i = s_{B,i} - s_{A,i}$ with mean $\bar d$, detectable effect $\delta$, power $1 - \beta$ | $\mathrm{SE}(\bar d) = \sqrt{\frac{\mathrm{Var}(d)}{n}}, \quad n \ge \frac{(z_{\alpha/2} + z_\beta)^2 \mathrm{Var}(d)}{\delta^2}$ | [Statistical Power, Sample Sizing, and Confidence Intervals](../09_evaluation/eval_design.md#statistical-power-sample-sizing-and-confidence-intervals) |
| $c$ of $n$ trials passed: any of $k$ attempts passes, then all $k$ pass | $\mathrm{pass@}k = 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}}, \quad \mathrm{pass}^{\wedge}k = \frac{\binom{c}{k}}{\binom{n}{k}}$ | [Pass@k vs Pass^k Reliability Metrics](../09_evaluation/agentic_metrics.md#passk-vs-passk-reliability-metrics) |
| Elo expected score, update step $K$, link to Bradley–Terry strength $\theta_i$ | $E_A = \frac{1}{1 + 10^{(R_B - R_A) / 400}}, \quad R_A \leftarrow R_A + K (S_A - E_A), \quad R_i = \frac{400}{\ln 10} \theta_i + \mathrm{const}$ | [Arena Leaderboards and Bradley-Terry Elo Ratings](../09_evaluation/llm_as_judge.md#arena-leaderboards-and-bradley-terry-elo-ratings) |
| Ohm's law, resistive power, and RC cutoff frequency | $V = I R, \quad P = I^2 R, \quad f_c = \frac{1}{2 \pi R C}$ | [Ohms Law, Kirchhoffs Laws, and Resistive Dividers](../18_physical_foundations/basic_electronics.md#ohms-law-kirchhoffs-laws-and-resistive-dividers) · [Capacitors, Inductors, and RC RLC Filters](../18_physical_foundations/basic_electronics.md#capacitors-inductors-and-rc-rlc-filters) |
| Motor torque, back-EMF, and reflected rotor inertia across ratio $N$ | $\tau = K_t I, \quad e = K_e \omega, \quad J_{\mathrm{ref}} = N^2 J_m$ | [Brushed DC, BLDC, and Stepper Motor Physics](../18_physical_foundations/actuators_embedded.md#brushed-dc-bldc-and-stepper-motor-physics) · [Gearboxes, Transmissions, and Reflected Inertia](../18_physical_foundations/actuators_embedded.md#gearboxes-transmissions-and-reflected-inertia) |
| Tip-loaded cantilever deflection and Euler critical buckling load | $\delta = \frac{F L^3}{3 E I}, \quad P_{\mathrm{cr}} = \frac{\pi^2 E I}{(K L)^2}$ | [Structural Sizing, Beams, Buckling, and Fatigue](../18_physical_foundations/cad_mechanical_design.md#structural-sizing-beams-buckling-and-fatigue) |
| Parallel-axis shift of inertia tensor $I_C$ by CoM offset $d$ | $I_O = I_C + m \left((d^\top d) I_3 - d d^\top\right)$ | [Mass, Center of Mass, and Inertia Tensors in Robot Models](../18_physical_foundations/robot_models_urdf_mjcf.md#mass-center-of-mass-and-inertia-tensors-in-robot-models) |
| Manipulator rigid-body equation with external wrench $f_{\mathrm{ext}}$ | $M(q) \ddot q + C(q, \dot q) \dot q + g(q) = \tau + J^\top f_{\mathrm{ext}}$ | [Lagrangian Mechanics and the Manipulator Equation](../18_physical_foundations/rigid_body_physics.md#lagrangian-mechanics-and-the-manipulator-equation) |
| PINN composite objective with PDE operator $\mathcal{N}$ and boundary $\mathcal{B}$ | $L = L_{\mathrm{data}} + \lambda_{\mathrm{pde}} \Vert \mathcal{N}[u_\theta] \Vert^2 + \lambda_{\mathrm{bc}} \Vert \mathcal{B}[u_\theta] \Vert^2$ | [Physics-Informed Neural Networks and PDE Residuals](../18_physical_foundations/physics_based_ml.md#physics-informed-neural-networks-and-pde-residuals) |

**Example:**

```python
import numpy as np
from math import comb
J, lam = np.array([[1.0, 0.8, 0.3], [0.2, 0.5, 0.4]]), 0.3      # two task directions, three joints
dls = J.T @ np.linalg.inv(J @ J.T + lam**2 * np.eye(2))
ridge = np.linalg.inv(J.T @ J + lam**2 * np.eye(3)) @ J.T       # lambda_ridge is lam squared
P, H, R = np.eye(3), J, lam**2 * np.eye(2); gain = P @ H.T @ np.linalg.inv(H @ P @ H.T + R)
print(np.allclose(dls, ridge), np.allclose(dls, gain), round(float(np.linalg.norm(dls, 2)), 3))  # True True 1.643
def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z*z / n; h = z * (p * (1 - p) / n + z*z / (4*n*n)) ** 0.5
    return [round((p + z*z / (2*n) + s * h) / d, 3) for s in (-1, 1)]
print(wilson(10, 10), wilson(5, 10))                            # [0.722, 1.0] [0.237, 0.763]
print(round(1 - comb(2, 2) / comb(8, 2), 3), round(comb(6, 4) / comb(8, 4), 3))  # 0.964 0.214
```

**Gotchas & Edge Cases:**

- **Damping enters squared:** damped least squares adds $\lambda^2 I$ and ridge adds $\lambda I$. Passing $\lambda = 0.1$ from an IK config to a ridge solver regularizes ten times too much.
- **Do not name a variable `K`, `R`, `H` or `Q`:** in this table $K$ is a stiffness, a filter gain and an Elo step, $R$ a rotation, a noise covariance, a success rate and a rating. Write `R_we`, `R_noise` and `rating` instead.
- **Planners consume cost, RL maximizes reward:** MPPI weights fall with $S_i$, so pass $-r$. TD-MPC multiplies returns by its temperature while MPPI divides costs, so a copied temperature reverses its effect.
- **Left, right, or neither:** $T_{WE} D$ moves along hand axes and $D T_{WE}$ along world axes. Many controllers use a third rule, translating along base axes while rotating about the gripper: $p' = p + \Delta p$, $R' = \Delta R R$.
- **Ensembling favors the past:** $w_0$ belongs to the oldest chunk, so a larger $m$ reacts more slowly. The recursion in the optimizer card works the other way: its newest input has the largest weight.
- **The Wald interval fails exactly where robots are evaluated:** 10 successes in 10 trials gives zero width, while Wilson gives 0.722 to 1.0. With no failures in $N$ trials the one-sided 95% limit on the failure rate is about $3 / N$, so 100 clean runs still allow 3%.
- **Pair what was paired:** matched starting scenes or shared questions call for $\mathrm{Var}(d)$. Adding the two variances wastes the matching, and counting repeats of one scene as new items makes the error bar too small.
- **Reliability metrics are not powers of the observed rate:** with 6 of 8 successes, $(6/8)^4 = 0.316$ but the unbiased all-pass estimate for four attempts is 0.214. Compute it per task, then average over tasks.
- **Elo uses base 10, Bradley–Terry uses $e$:** one unit of log-strength is $400 / \ln 10 = 173.7$ points. Convert before comparing a reward-model gap, which is a log-odds in nats, with an Elo gap.
- **Reflected inertia scales as $N^2$, and CAD signs flip:** a 50:1 gearbox multiplies rotor inertia by 2,500; in MuJoCo set either joint `armature` (reflected) or actuator `armature` (rotor), never both. Flip SolidWorks' positive off-diagonal inertia products when importing to URDF, SDF, or MJCF.

**See:** [MPC and Cross-Entropy Method Planning](../06_rl/model_based_rl.md#mpc-and-cross-entropy-method-planning) · [Ridge Regression](../01_classic_ml/linear_models.md#ridge-regression) · [Observation Conditioning, History Windows, and Real-Time Latency](../15_robotics_embodied/policy_architectures.md#observation-conditioning-history-windows-and-real-time-latency) · [Real-World Robot Evaluation Protocols and Statistical Rigor](../15_robotics_embodied/embodied_reasoning_eval.md#real-world-robot-evaluation-protocols-and-statistical-rigor) · [Synthetic Policy Evaluation with World Models](../16_world_models/world_models_for_robotics.md#synthetic-policy-evaluation-with-world-models) · [Inter-Rater Agreement and Judge Calibration](../09_evaluation/llm_as_judge.md#inter-rater-agreement-and-judge-calibration) · [18_physical_foundations/README.md](../18_physical_foundations/README.md) · [Choosing Robotics Policy, Serving, and Evaluation Pipelines](decision_trees.md#choosing-robotics-policy-serving-and-evaluation-pipelines) · **Learn more:** [Modern Robotics](https://hades.mech.northwestern.edu/index.php/Modern_Robotics) · [Kalman filter](https://en.wikipedia.org/wiki/Kalman_filter) · [SIMPLER](https://arxiv.org/abs/2405.05941) · [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640)
