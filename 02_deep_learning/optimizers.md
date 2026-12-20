# Optimizers and Learning-Rate Schedules
> Scope: SGD/momentum, AdaGrad/RMSProp, Adam/AdamW, Muon, warmup and decay schedules, gradient clipping and mixed-precision loss scaling in PyTorch 2.10 · **Related:** [README.md](README.md) · [nn_basics.md](nn_basics.md) · [regularization_norm.md](regularization_norm.md) · [training_dynamics.md](training_dynamics.md) · [../00_math/calculus_autodiff.md](../00_math/calculus_autodiff.md) · **Source:** HG Part I + broader DL

### SGD and Momentum

**What:** SGD steps against a minibatch gradient estimate. Heavy-ball momentum keeps a velocity buffer $b_t=\mu b_{t-1}+g_t$ and moves by $-\eta b_t$ (PyTorch convention, learning rate applied outside the buffer). Nesterov evaluates the correction with a look-ahead gradient, $g_t+\mu b_t$.

**Why/When:** Default for vision models and the base case every adaptive method is compared to; momentum damps oscillation across steep, narrow valleys.

**Key eq:**

$$b_t=\mu\,b_{t-1}+(1-\tau_{\mathrm{damp}})\,g_t,\qquad \theta_{t+1}=\theta_t-\eta\,b_t,\qquad \text{steady-state gain}=\frac{1}{1-\mu}\ \ (\tau_{\mathrm{damp}}=0)$$

**Example:**

```python
import torch
p = torch.nn.Parameter(torch.tensor([1.0]))
opt = torch.optim.SGD([p], lr=0.1, momentum=0.9)
for _ in range(3):
    opt.zero_grad(); (2 * p).sum().backward(); opt.step()   # constant gradient g = 2
print(round(p.item(), 4))  # -0.122
print(round(opt.state[p]['momentum_buffer'].item(), 4))  # 5.42
print(round(1 / (1 - 0.9), 4))  # 10.0
```

**Gotchas & Edge Cases:**

- **Learning rate sits outside the buffer:** PyTorch computes `buf = momentum * buf + grad; p -= lr * buf`, whereas the Sutskever/Keras-style formulation puts $\eta$ inside the velocity. Changing `lr` mid-run therefore rescales the *whole* accumulated velocity immediately in PyTorch but only new gradients in the inside-$\eta$ form; reproductions across frameworks drift for this reason.
- **First step has no dampening:** the buffer is initialised to the raw gradient (`buf = grad.clone()`), then `dampening` applies from step 2. Setting dampening equal to $\mu$ makes the steady-state gain 1, but the first step still takes a full-size gradient.
- **Effective step grows $1/(1-\mu)$:** with $\mu=0.9$ a constant gradient ends up 10x bigger (last line above); raising $\mu$ from 0.9 to 0.99 without lowering $\eta$ is a 10x larger effective learning rate and typically diverges. Scale $\eta\propto(1-\mu)$ when tuning momentum.
- **`nesterov=True` constraints:** requires `momentum > 0` and `dampening == 0`, otherwise `ValueError: Nesterov momentum requires a momentum and zero dampening`. PyTorch's Nesterov is the cheap reformulation $g+\mu b$, not a second forward pass.
- **`weight_decay` is coupled L2:** SGD adds `wd * p` to the gradient *before* the momentum buffer, so the decay is also momentum-amplified; with `grad=0`, `p=2.0`, `lr=0.1`, `wd=0.5` one step gives 1.9. Contrast with the decoupled rule in [AdamW and Decoupled Weight Decay](#adamw-and-decoupled-weight-decay).
- **Noise scale $\eta/B$:** SGD noise is governed by the ratio of learning rate to batch size, so doubling the batch without touching $\eta$ cuts the noise; see the linear scaling rule in [Batch Size, LR Scaling, and Gradient Accumulation](training_dynamics.md#batch-size-lr-scaling-and-gradient-accumulation).
- **Ill-conditioning:** convergence on a quadratic depends on the condition number $\kappa$ of the Hessian; plain GD needs $O(\kappa)$ iterations and momentum $O(\sqrt\kappa)$ with tuned $\eta,\mu$. See [Hessian, Curvature, and Saddle Points](../00_math/calculus_autodiff.md#hessian-curvature-and-saddle-points).
- **Stale buffers after surgery:** when freezing layers, swapping heads or resuming from a checkpoint with a changed parameter list, `load_state_dict` of the optimizer maps buffers by position within param groups; a reordered list silently attaches the wrong velocity to a parameter.
- **`zero_grad` omitted:** gradients accumulate in `.grad`, and momentum then compounds the accumulated sum, producing polynomially (roughly quadratically) growing steps rather than just a bigger gradient.

**See:** [Adam](#adam) · [Learning Rate Warmup and Schedules](#learning-rate-warmup-and-schedules) · [Taylor Expansion and Lipschitz Smoothness](../00_math/calculus_autodiff.md#taylor-expansion-and-lipschitz-smoothness) · [Convexity and Global Optima](../00_math/calculus_autodiff.md#convexity-and-global-optima) · [Backpropagation in Neural Nets](nn_basics.md#backpropagation-in-neural-nets) · **Learn more:** [torch.optim.SGD](https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html)

---

### AdaGrad and RMSProp

**What:** AdaGrad divides each coordinate's step by the root of its accumulated squared gradients, so rarely updated coordinates keep large steps. RMSProp replaces the ever-growing sum with an exponential moving average, so the effective learning rate stops decaying toward zero.

**Why/When:** Sparse features (embeddings, bag-of-words) favour AdaGrad; RMSProp is the ancestor of Adam and survives in RL and RNN training.

**Key eq:**

$$G_t=G_{t-1}+g_t^2,\qquad \theta_{t+1}=\theta_t-\frac{\eta\,g_t}{\sqrt{G_t}+\epsilon}\qquad\qquad v_t=\alpha\,v_{t-1}+(1-\alpha)\,g_t^2,\qquad \theta_{t+1}=\theta_t-\frac{\eta\,g_t}{\sqrt{v_t}+\epsilon}$$

**Example:**

```python
import torch
G = v = 0.0
ada, rms = [], []
for t in range(1, 5):
    G += 1.0; v = 0.9 * v + 0.1                      # constant gradient g = 1, RMSProp alpha = 0.9
    ada.append(round(G ** -0.5, 4)); rms.append(round(v ** -0.5, 4))
print(ada)  # [1.0, 0.7071, 0.5774, 0.5]
print(rms)  # [3.1623, 2.2942, 1.9209, 1.7052]
print(torch.optim.RMSprop([torch.nn.Parameter(torch.zeros(1))]).defaults['alpha'])  # 0.99
```

**Gotchas & Edge Cases:**

- **AdaGrad's step decays as $1/\sqrt t$:** for a constant gradient the multiplier is $t^{-1/2}$ (first line above), so long runs stall unless the problem is convex; this is why AdaGrad is rare for deep nets and common for sparse linear models.
- **RMSProp has no bias correction:** $v_0=0$ makes the first denominator $\sqrt{1-\alpha}\,\lvert g\rvert$, so the first step is $1/\sqrt{0.1}\approx3.16$ times too large at $\alpha=0.9$ (second line above). Adam's bias correction exists to remove this.
- **`alpha` default is 0.99, not 0.9:** Hinton's lecture used 0.9, `torch.optim.RMSprop` uses 0.99 (last line above), and TensorFlow's default is 0.9; ported RL code (e.g. Atari A3C) often silently changes behaviour.
- **$\epsilon$ placement differs by framework:** PyTorch adds `eps=1e-8` *outside* the square root, $\sqrt{v}+\epsilon$; TensorFlow/Keras use a different default and placement, so ported hyperparameters are not equivalent. A tiny $\epsilon$ with sparse gradients gives enormous steps for coordinates whose $v$ is near zero.
- **`centered=True`:** subtracts the running mean gradient, $\sqrt{v-\bar g^2}$, estimating variance rather than the second moment; it costs an extra buffer, and rounding can push $v-\bar g^2$ slightly negative, which gives NaN under the square root.
- **`initial_accumulator_value` and `lr_decay`:** `Adagrad(initial_accumulator_value=0.1)` avoids the division-by-near-zero first step; `lr_decay` adds an extra $1/(1+(t-1)\,\mathrm{decay})$ factor on top of the intrinsic decay.
- **Sparse gradients:** `torch.optim.Adagrad` supports `sparse=True` embeddings, but RMSProp and Adam do not support sparse gradients (use `SparseAdam` for those), so choosing `nn.Embedding(sparse=True)` constrains the optimizer.
- **Accumulator precision:** $G_t$ is a sum of squares that only grows, so FP16 saturates at 65504 or loses small contributions; keep accumulators in FP32.

**See:** [Adam](#adam) · [SGD and Momentum](#sgd-and-momentum) · [Expectation, Variance, and Covariance](../00_math/probability_stats.md#expectation-variance-and-covariance) · [Vanilla RNN and BPTT](rnn_lstm.md#vanilla-rnn-and-bptt) · **Learn more:** [torch.optim.Adam](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html)

---

### Adam

**What:** Adam keeps an EMA of gradients (first moment $m_t$) and of squared gradients (second moment $v_t$), corrects both for their zero initialisation, and steps by $\hat m_t/(\sqrt{\hat v_t}+\epsilon)$. Each coordinate's update has magnitude roughly $\eta$, independent of gradient scale.

**Why/When:** Default for transformers and anything with heterogeneous gradient scales; standard for LLM pretraining with $\beta_2$ lowered to about 0.95.

**Key eq:**

$$m_t=\beta_1 m_{t-1}+(1-\beta_1)g_t,\quad v_t=\beta_2 v_{t-1}+(1-\beta_2)g_t^2,\quad \hat m_t=\frac{m_t}{1-\beta_1^{\,t}},\quad \hat v_t=\frac{v_t}{1-\beta_2^{\,t}}$$

$$\theta_{t+1}=\theta_t-\eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}\qquad(\epsilon\ \text{outside the root})$$

**Example:**

```python
import torch
def first_step(g, eps=1e-8):
    p = torch.nn.Parameter(torch.tensor([1.0])); opt = torch.optim.Adam([p], lr=0.1, eps=eps)
    p.grad = torch.tensor([g]); opt.step(); return round(1.0 - p.item(), 4)
print([first_step(g) for g in (0.01, 1.0, 100.0)])  # [0.1, 0.1, 0.1]
print(first_step(1e-9))  # 0.0091
print(first_step(1e-9, eps=1e-3))  # 0.0
```

**Gotchas & Edge Cases:**

- **Scale-free first step:** at $t=1$, $\hat m=g$ and $\sqrt{\hat v}=\lvert g\rvert$, so the update is $\eta\cdot\mathrm{sign}(g)$ for any gradient scale (first line above). Adam behaves like sign-SGD early, which is why warmup matters; see [Learning Rate Warmup and Schedules](#learning-rate-warmup-and-schedules).
- **$\epsilon$ is a floor, not just a guard:** when $\sqrt{\hat v}\lesssim\epsilon$ the step shrinks (second and third lines above); with $\epsilon=10^{-3}$ and $g=10^{-9}$ the step is effectively zero. Large models with tiny gradients sometimes need $\epsilon=10^{-6}$ to $10^{-5}$, and the effective cap on the learning-rate multiplier is $\eta/\epsilon$.
- **FP16 kills `eps=1e-8`:** `torch.tensor(1e-8).half()` is `0.0` (FP16 subnormal floor $\approx6\times10^{-8}$), so a pure-FP16 optimizer state divides by zero. BF16 keeps `1e-8` but only about 3 digits; keep Adam moments and master weights in FP32.
- **$\beta_2=0.999$ reacts slowly to spikes:** $v_t$ remembers about 1000 steps, so a sudden gradient spike produces a huge $\hat m/\sqrt{\hat v}$ and a loss spike; LLM recipes lower $\beta_2$ to 0.95 (HG Part I lists 0.95 or 0.999) and clip gradients. Very late in training a stale large $v$ can also underweight new directions.
- **Memory is 2 states per parameter:** $m$ and $v$ in FP32 cost 8 bytes per parameter; with BF16 weights, BF16 grads and an FP32 master copy the full mixed-precision footprint is about 16 bytes per parameter before activations.
- **Bias correction in the state dict:** `step` is stored per parameter; resuming without restoring optimizer state restarts from $t=1$, giving a sign-SGD-sized step on a trained model. Always checkpoint `optimizer.state_dict()` for continued pretraining.
- **Adam does not generalise like SGD by default:** on some vision tasks adaptive methods generalise worse or need more tuning; the coordinate-wise normalisation also breaks rotation invariance of the parameterisation.
- **`amsgrad`, `fused`, `foreach`:** `amsgrad=True` keeps a running max of $\hat v$ (monotone denominator, extra buffer); `fused=True` is the fastest implementation (it also runs on CPU in 2.10) but supports only floating-point parameters; `capturable=True` is needed for CUDA graphs.
- **Defaults:** `lr=1e-3`, `betas=(0.9, 0.999)`, `eps=1e-8`, `weight_decay=0` (coupled L2); do not confuse with AdamW's default of 0.01.

**See:** [AdamW and Decoupled Weight Decay](#adamw-and-decoupled-weight-decay) · [AdaGrad and RMSProp](#adagrad-and-rmsprop) · [Gradient Clipping and Mixed Precision](#gradient-clipping-and-mixed-precision) · [Expectation, Variance, and Covariance](../00_math/probability_stats.md#expectation-variance-and-covariance) · [Log-Space Arithmetic and Log-Sum-Exp](../00_math/calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) · **Learn more:** [torch.optim.Adam](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html)

---

### AdamW and Decoupled Weight Decay

**What:** Adam with L2 adds $\lambda_{\mathrm{wd}}\theta$ to the gradient, so the decay is divided by $\sqrt{\hat v}$ and weakens on coordinates with large gradients. AdamW applies the decay directly to the weights, outside the adaptive scaling, so every weight shrinks by the same factor $1-\eta\lambda_{\mathrm{wd}}$ per step.

**Why/When:** Standard optimizer for LLMs and ViTs (HG Part I recommends $\lambda_{\mathrm{wd}}=0.1$); never use plain Adam with `weight_decay` for transformer pretraining.

**Key eq:**

$$\text{Adam + L2:}\ \ \theta\leftarrow\theta-\eta\frac{\hat m(g+\lambda_{\mathrm{wd}}\theta)}{\sqrt{\hat v}+\epsilon}\qquad\text{AdamW:}\ \ \theta\leftarrow\theta-\eta\frac{\hat m}{\sqrt{\hat v}+\epsilon}-\eta\lambda_{\mathrm{wd}}\theta$$

**Example:**

```python
import torch
def step(cls, g):
    p = torch.nn.Parameter(torch.tensor([1.0])); opt = cls([p], lr=0.1, weight_decay=0.1)
    p.grad = torch.tensor([g]); opt.step(); return round(p.item(), 4)
print([step(torch.optim.Adam, g) for g in (0.0, 100.0)])  # [0.9, 0.9]
print([step(torch.optim.AdamW, g) for g in (0.0, 100.0)])  # [0.99, 0.89]
```

**Gotchas & Edge Cases:**

- **Adam+L2 decay is gradient-dependent:** in the example the L2 gradient $0.1\theta$ is normalised away, so Adam moves `p` by the full $\eta=0.1$ for *both* $g=0$ and $g=100$ (both give 0.9), whereas AdamW decays by exactly $\eta\lambda_{\mathrm{wd}}\theta=0.01$ (0.99 and, with the data step, 0.89).
- **Different defaults:** `torch.optim.AdamW` defaults to `weight_decay=0.01` and `Adam` to `0`; swapping class names while keeping the same hyperparameter value is a 10x or infinite change in regularisation.
- **Decay is scaled by the learning rate:** the per-step shrink is $\eta_t\lambda_{\mathrm{wd}}$, so it follows warmup and cosine decay; the decay timescale is about $1/(\eta\lambda_{\mathrm{wd}})$ steps, and late in a decayed schedule weight decay effectively switches off.
- **Do not decay everything:** `model.parameters()` also decays biases, LayerNorm/RMSNorm gains (pulling scale toward 0) and often embeddings. Build two groups: 2D+ weight matrices with `weight_decay=0.1`, and biases/norm gains with `0.0`; decide explicitly about tied embedding/LM-head weights, which appear only once in `parameters()`.
- **Interaction with normalised layers:** weights followed by a norm are scale-invariant, so decay does not regularise the function but controls the *effective learning rate* (the weight norm settles where decay balances gradient growth, so the equilibrium norm grows with $\eta/\lambda_{\mathrm{wd}}$); changing $\lambda_{\mathrm{wd}}$ mid-run is really a learning-rate change.
- **Frozen parameters still decay:** a parameter with `requires_grad=False` is skipped only if its `.grad` is `None`; a stale non-`None` grad (or LoRA base weights left in the optimizer) keeps shrinking under decay. Build the optimizer from trainable parameters only.
- **$\epsilon$ and $\beta_2$ unchanged:** the AdamW-vs-Adam difference is only the decay term, so the first-step and FP16 `eps` gotchas in [Adam](#adam) apply verbatim.
- **Large-scale transfer:** AdamW hyperparameters tuned at small width do not transfer across width without a parameterisation such as muP; `betas=(0.9, 0.95)`, `eps=1e-8`, `wd=0.1` and gradient clip 1.0 is a common LLM starting point rather than a rule.
- **Comparing to L2 in classic models:** ridge regression is exactly L2 with a closed form; see [Regularization and L1 vs L2](../01_classic_ml/ml_fundamentals.md#regularization-and-l1-vs-l2) and [Ridge Regression](../01_classic_ml/linear_models.md#ridge-regression), where gradient-based coupling is not an issue.

**See:** [Adam](#adam) · [Muon](#muon) · [Layer Normalization](regularization_norm.md#layer-normalization) · [RMSNorm](regularization_norm.md#rmsnorm) · [Weight Tying and Parameter Sharing](nn_basics.md#weight-tying-and-parameter-sharing) · **Learn more:** [torch.optim.AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)

---

### Muon

**What:** Muon keeps a Nesterov momentum buffer for each 2D hidden weight matrix and replaces the update with its approximate orthogonal polar factor $UV^\top$, computed by 5 Newton-Schulz iterations. All singular directions then move at similar speed instead of one or two dominating.

**Why/When:** Large-scale pretraining of transformer hidden layers, reported by Liu et al. at about 2x compute efficiency over AdamW; embeddings, LM head, norms and scalars stay on AdamW.

**Key eq:**

$$M_t=\mu M_{t-1}+G_t,\qquad \tilde M_t=G_t+\mu M_t,\qquad X_0=\frac{\tilde M_t}{\Vert \tilde M_t\Vert_F},\qquad X_{k+1}=aX_k+b\,(X_kX_k^\top)X_k+c\,(X_kX_k^\top)^2X_k$$

$$(a,b,c)=(3.4445,\,-4.7750,\,2.0315),\qquad W_{t+1}=W_t-\eta\,\mathrm{scale}\cdot X_5$$

**Example:**

```python
import torch
def ns(G, steps=5):
    X = G / (G.norm() + 1e-7)                                  # Frobenius-normalise first
    for _ in range(steps):
        A = X @ X.T; X = 3.4445 * X + (-4.7750 * A + 2.0315 * A @ A) @ X
    return X
G = torch.tensor([[4., 0., 0.], [0., 1., 0.1]])
print([round(s, 4) for s in torch.linalg.svdvals(G).tolist()])  # [4.0, 1.005]
print([round(s, 4) for s in torch.linalg.svdvals(ns(G)).tolist()])  # [0.7394, 0.7377]
```

**Gotchas & Edge Cases:**

- **Only roughly orthogonal:** the quintic is tuned for speed, not convergence to exactly 1; after 5 steps singular values land between about 0.7 and 1.3 (HG Part I). Do not test `X @ X.T == I` with a tight tolerance, and do not substitute a convergent cubic iteration unless you want to pay more steps.
- **Apply only to 2D hidden matrices:** embeddings, the output projection, biases, norm gains and scalars should use AdamW (groups with different `lr` and `wd`); applying Muon to the embedding table ignores that its rows are sparse, token-indexed vectors rather than a linear map.
- **Normalise before iterating:** the iteration needs the top singular value of $X_0$ at most 1, hence the Frobenius normalisation; omitting it can diverge. The `eps` in the denominator keeps an all-zero gradient at $X=0$ (no motion, no NaN).
- **Shape handling:** implementations transpose tall matrices ($m>n$) so the Gram matrix $XX^\top$ is the small one, and apply a shape-dependent scale (original recipe) or an RMS-matching scale (Liu et al.) so AdamW learning rates and weight decay carry over; mixing the two scales silently changes the effective learning rate by $\sqrt{\max(m,n)}$-like factors.
- **Newton-Schulz in BF16:** reference implementations run the iteration in BF16 for speed; the Frobenius normalisation keeps values in range, but the update is already approximate so the extra rounding is tolerated. Accumulate the weights themselves in FP32.
- **Sharding and cost:** orthogonalisation needs the whole matrix, so FSDP/tensor-parallel shards must be gathered (or use a distributed variant) before the iteration; the 3 matmuls per step are cheap relative to forward/backward but non-zero. State is one buffer per matrix versus two for Adam.
- **Attention-logit blow-up:** Muon can push query/key norms up and cause loss spikes; Kimi K2's MuonClip adds QK-Clip, rescaling the query/key projections to cap attention logits (as of 2026-12, per HG Part I). Pair Muon with QK-norm or logit capping.
- **Not a drop-in for fine-tuning/RL/LoRA:** HG Part I notes behaviour on LoRA adapters, small fine-tunes and PPO/GRPO is less characterised; a model pretrained with AdamW then fine-tuned with Muon (or the reverse) is a known mismatch source.
- **Conv filters and 3D+ tensors:** reshape to `[out, in*k*k]` before orthogonalising; treating a 4D tensor as a batch of matrices is a different algorithm.

**See:** [AdamW and Decoupled Weight Decay](#adamw-and-decoupled-weight-decay) · [SVD and Low-Rank Approximation](../00_math/linear_algebra.md#svd-and-low-rank-approximation) · [Matrix Multiplication and Transpose](../00_math/linear_algebra.md#matrix-multiplication-and-transpose) · [Special Matrices](../00_math/linear_algebra.md#special-matrices) · [Attention Pathologies](../03_transformers/attention.md#attention-pathologies) · **Learn more:** [Muon (K. Jordan)](https://kellerjordan.github.io/posts/muon/)

---

### Learning Rate Warmup and Schedules

**What:** A schedule varies $\eta_t$ during training: a linear warmup from near zero to the peak, then a decay (cosine, linear or warmup-stable-decay) toward a floor. Warmup protects the early phase where Adam's second-moment estimate is unreliable and the loss surface is sharpest.

**Why/When:** Every transformer pretraining run; cosine to about 10% of peak is the common default, WSD allows branching a cheap final decay.

**Key eq:**

$$\eta_t=\eta_{\max}\frac{t+1}{T_w}\ (t\lt T_w),\qquad \eta_t=\eta_{\min}+\tfrac12(\eta_{\max}-\eta_{\min})\Big(1+\cos\frac{\pi (t-T_w)}{T-T_w}\Big)\ (t\ge T_w)$$

**Example:**

```python
import math, torch
def lr_at(t, T=100, W=10, peak=1.0, floor=0.1):
    if t < W: return peak * (t + 1) / W
    return floor * peak + 0.5 * (peak - floor * peak) * (1 + math.cos(math.pi * (t - W) / (T - W)))
print([round(lr_at(t), 4) for t in (0, 9, 10, 55, 99)])  # [0.1, 1.0, 1.0, 0.55, 0.1003]
p = torch.nn.Parameter(torch.zeros(1)); opt = torch.optim.SGD([p], lr=1.0)
s = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10, eta_min=0.1)
lrs = []
for _ in range(10): opt.step(); s.step(); lrs.append(round(opt.param_groups[0]['lr'], 4))
print(lrs)  # [0.978, 0.9141, 0.8145, 0.6891, 0.55, 0.4109, 0.2855, 0.1859, 0.122, 0.1]
```

**Gotchas & Edge Cases:**

- **Scheduler step order:** call `optimizer.step()` before `scheduler.step()` (as above); reversing them skips the first value of the schedule and emits a warning. Per-iteration schedules need `scheduler.step()` every optimizer step, not every epoch.
- **`CosineAnnealingLR` is periodic:** stepping past `T_max` makes the learning rate climb back up (the cosine continues), so a run that overshoots its planned length restarts at high $\eta$. Clamp with a `LambdaLR`, or compute $\eta_t$ from `min(t, T)`.
- **Warmup length:** a few hundred to a few thousand steps (often 0.1 to 2% of training tokens); too short gives early loss spikes with large batch or deep post-norm models, too long wastes budget. Warmup also lets Adam's $\hat v$ settle and matters more as batch size and peak $\eta$ grow.
- **Zero learning rate at step 0:** a warmup from exactly 0 makes the first update a no-op and wastes a step (Adam's moments and step count still advance); use $(t+1)/T_w$ as above.
- **Gradient accumulation:** schedule on *optimizer* steps, not micro-batches; counting micro-batches stretches warmup by the accumulation factor.
- **WSD schedule:** warmup, long constant plateau, short decay (often 10 to 20% of steps); the plateau checkpoint can be decayed later for any budget, so it supports continued pretraining without committing to $T$ upfront. Cosine requires knowing $T$ in advance, since its midpoint depends on it.
- **Resume correctness:** save and load `scheduler.state_dict()` with the optimizer; recreating a scheduler with `last_epoch=-1` after resuming restarts warmup. `LambdaLR` stores the callable only by reference, so closures are not restored.
- **Chained schedulers:** `SequentialLR([warmup, cosine], milestones=[2])` hands off at the milestone (with `LinearLR(start_factor=0.4, total_iters=2)` and `CosineAnnealingLR(T_max=4)`, the second scheduler restarts from the optimizer's base learning rate, printing `0.4, 0.7, 1.0, 0.8536, 0.5`); `ChainedScheduler` applies every scheduler on each step, so two decaying schedulers compound. Verify `get_last_lr()` at a few step indices before launching.
- **Per-group learning rates:** a scheduler scales each parameter group's `initial_lr`; groups with different base rates (e.g. embeddings versus hidden) keep their ratio, and closed-form schedulers such as `LambdaLR` overwrite manual `param_group['lr']` edits on the next `step()`, whereas recursive ones such as `CosineAnnealingLR` build on the current value, so a manual edit persists and is carried forward (with `T_max=10, eta_min=0`, editing LR to `5.0` after 2 steps jumped the next value to `4.3885`).

**See:** [Adam](#adam) · [Batch Size, LR Scaling, and Gradient Accumulation](training_dynamics.md#batch-size-lr-scaling-and-gradient-accumulation) · [Taylor Expansion and Lipschitz Smoothness](../00_math/calculus_autodiff.md#taylor-expansion-and-lipschitz-smoothness) · [Pre-Norm vs Post-Norm](../03_transformers/transformer_block.md#pre-norm-vs-post-norm) · **Learn more:** [CosineAnnealingLR](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html)

---

### Gradient Clipping and Mixed Precision

**What:** Global-norm clipping rescales all gradients by $\min(1,\,c/\Vert g\Vert_2)$ so one bad batch cannot take a huge step. Mixed precision runs forward/backward in FP16 or BF16 with FP32 master weights; FP16 additionally needs dynamic loss scaling so small gradients do not underflow.

**Why/When:** Clip at 1.0 is standard in LLM training; autocast is the default for any GPU run, GradScaler only for FP16.

**Key eq:**

$$g\leftarrow g\cdot\min\Big(1,\frac{c}{\Vert g\Vert_2}\Big),\qquad \Vert g\Vert_2=\sqrt{\textstyle\sum_{p}\Vert g_p\Vert_2^2},\qquad \text{FP16: }\ g_{\mathrm{true}}=\frac{g_{\mathrm{scaled}}}{S}$$

**Example:**

```python
import torch
l = torch.nn.Linear(3, 1); l.weight.grad = torch.tensor([[3., 4., 0.]]); l.bias.grad = torch.zeros(1)
n = torch.nn.utils.clip_grad_norm_(l.parameters(), 1.0)
print(n.item(), [round(v, 4) for v in l.weight.grad[0].tolist()])  # 5.0 [0.6, 0.8, 0.0]
print(torch.tensor(70000.).half().item(), torch.tensor(1e-8).half().item())  # inf 0.0
print((torch.tensor(1.0, dtype=torch.bfloat16) + 1e-3).item())  # 1.0
```

**Gotchas & Edge Cases:**

- **Returns the pre-clip norm:** `clip_grad_norm_` modifies `.grad` in place but returns the *original* total norm (5.0 above), which is exactly what you should log each step; a spike in that value precedes most divergences.
- **Global versus per-tensor:** it computes one norm over all parameters, preserving gradient direction; `clip_grad_value_` clamps each element and distorts direction. Clipping per layer changes relative layer updates and is not what LLM recipes mean by "clip 1.0".
- **Unscale before clipping with FP16:** with `GradScaler`, call `scaler.unscale_(optimizer)` first, otherwise you clip *scaled* gradients (scale starts at $2^{16}=65536$) and freeze learning; then `scaler.step(optimizer)` and `scaler.update()`. Never call `unscale_` twice per step.
- **NaN/Inf norms:** `error_if_nonfinite=False` by default, so a NaN norm multiplies every gradient by NaN and poisons the weights; under `GradScaler`, an inf step is skipped and the scale halves (backoff 0.5, growth 2x every 2000 clean steps), but with BF16 and no scaler you must check `torch.isfinite(norm)` and skip the step yourself.
- **Clipping never amplifies:** the coefficient is clamped to at most 1, so gradients below the threshold are untouched; a threshold set below the typical norm makes every step the same fixed-size normalised step, which hides learning-rate tuning.
- **BF16 versus FP16:** BF16 has FP32's exponent range, so no scaler is needed, but only 7 explicit mantissa bits, so `1 + 1e-3` rounds to 1.0 (last line above) and small updates to BF16 weights vanish; keep FP32 master weights and optimizer states. FP16 overflows past 65504 (`inf` above) and flushes small gradients to zero, which loss scaling shifts back into range.
- **`autocast` scope:** wrap only the forward pass and loss in `torch.autocast`; backward runs outside and uses the same dtypes as forward. Ops such as softmax, layer norm, and losses autocast to FP32; precision-sensitive MoE routing and RoPE frequencies should be forced to FP32 manually.
- **Distributed:** with FSDP1 use `model.clip_grad_norm_` (the norm must be reduced over shards; the plain utility on flat sharded parameters clips on a local norm only); FSDP2 (DTensor gradients) works with the plain utility, so check which wrapper you run. With gradient accumulation, clip once per optimizer step after the last micro-batch, not per micro-batch.
- **CPU GradScaler:** `torch.amp.GradScaler("cpu")` constructs without a warning in 2.10, but loss scaling matters for FP16 on accelerators; CPU autocast uses BF16, which needs no scaler.

**See:** [Adam](#adam) · [AdamW and Decoupled Weight Decay](#adamw-and-decoupled-weight-decay) · [Vanishing and Exploding Gradients](training_dynamics.md#vanishing-and-exploding-gradients) · [Batch Size, LR Scaling, and Gradient Accumulation](training_dynamics.md#batch-size-lr-scaling-and-gradient-accumulation) · [Vectors and Norms](../00_math/linear_algebra.md#vectors-and-norms) · [Language Modeling Head](../03_transformers/prediction_heads.md#language-modeling-head) · [Tensor Cores and Low-Precision MMA](../05_llm_systems/gpu_fundamentals.md#tensor-cores-and-low-precision-mma) · [ZeRO and FSDP Sharding](../05_llm_systems/distributed_training.md#zero-and-fsdp-sharding) · **Learn more:** [clip_grad_norm_](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html) · [PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html)
