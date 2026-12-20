# Regularization and Normalization
> Scope: dropout/DropPath, BatchNorm, LayerNorm, RMSNorm (canonical home), GroupNorm/InstanceNorm/WeightNorm, label smoothing/Mixup, augmentation, and early stopping · **Related:** [README.md](README.md) · [nn_basics.md](nn_basics.md) · [training_dynamics.md](training_dynamics.md) · [transformer_block.md](../03_transformers/transformer_block.md) · **Source:** HG Part I + broader DL

### Dropout and DropPath

**What:** Dropout zeroes individual activations independently with probability $p$ during training and scales survivors by $1/(1-p)$ (inverted dropout) so test-time inference is the identity. DropPath (stochastic depth) drops entire residual branches per sample instead of single coordinates, regularizing very deep networks.

**Why/When:** Classic regularizer for MLPs, CNN heads, and smaller Transformers (typically `p = 0.1`); frontier LLMs trained on trillions of single-epoch tokens usually set dropout to `0.0`.

**Key eq:**

$$\tilde{h} = \frac{m \odot h}{1 - p}, \quad m_i \sim \mathrm{Bernoulli}(1 - p), \qquad \mathbb{E}[\tilde{h}] = h, \quad \mathrm{Var}(\tilde{h}_i) = \frac{p}{1-p} h_i^2$$

**Example:**

```python
import torch, torch.nn as nn
torch.manual_seed(0)
x = torch.ones(2, 4)
drop = nn.Dropout(p=0.5)
drop.train(); y_tr = drop(x)
drop.eval();  y_ev = drop(x)
print(y_tr.tolist(), round(y_tr.mean().item(), 4))  # [[0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 2.0, 2.0]] 0.75
print(y_ev.tolist())                                # [[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]
# DropPath: drop entire residual branch per sample [B, 1, 1]
mask = (torch.rand(2, 1, 1) >= 0.5).float() / 0.5
print(mask.squeeze().tolist())                      # [2.0, 2.0]
```

**Gotchas & Edge Cases:**

- **Forgetting `model.eval()` ruins validation:** Leaving dropout active during evaluation adds stochastic noise and randomly zeroes features, producing volatile, understated metrics. Conversely, forgetting `model.train()` afterward silently turns off regularization during training.
- **`torch.no_grad()` does NOT disable dropout:** `no_grad()` only disables autograd graph building; you still must call `model.eval()` for deterministic inference.
- **Dropout before `BatchNorm` causes variance shift:** Dropout changes activation variance by $1/(1-p)$ during training while leaving it at `1` during eval, mismatching `BatchNorm` running statistics. Avoid placing dropout right before `BatchNorm` (place it after, or before the final linear head).
- **Spatial correlation defeats elementwise dropout in CNNs:** Adjacent pixels share nearly identical features, so elementwise `nn.Dropout` barely regularizes conv maps. Use `nn.Dropout2d` (channel-wise dropout) or DropPath instead.
- **Zero dropout in single-epoch LLM pretraining:** When each token is seen only once, overfitting is rare and dropout destroys useful signal and adds RNG memory/compute overhead inside FlashAttention. Turn it back on (`0.05`–`0.1`) during multi-epoch SFT on small datasets if overfitting appears.
- **DropPath broadcasts over `[B, 1, ...]` and scales by `1 / keep_prob`:** Accidentally sampling a per-element mask instead of per-sample reduces DropPath to ordinary Dropout. Also note `p=1.0` divides by zero (`keep_prob = 0`), producing `NaN`.
- **Reproducibility and activation-checkpointing mismatch:** With `torch.utils.checkpoint`, recomputing the forward pass must restore the exact RNG state (PyTorch's checkpoint does this when `preserve_rng_state=True`), otherwise the backward pass uses a different dropout mask and corrupts gradients.
- **`inplace=True` dropout trap:** `nn.Dropout(inplace=True)` fails if the input tensor is reused elsewhere (e.g., a residual skip connection). Keep `inplace=False` unless memory profiling proves it is safe.

**See:** [Overfitting, Underfitting, and Capacity](../01_classic_ml/ml_fundamentals.md#overfitting-underfitting-and-capacity) · [Residual Connections and Highway Paths](training_dynamics.md#residual-connections-and-highway-paths) · [Batch Normalization](#batch-normalization) · [Data Augmentation and Early Stopping](#data-augmentation-and-early-stopping) · **Learn more:** [torch.nn.Dropout](https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html)

---

### Batch Normalization

**What:** BatchNorm normalizes each feature channel across the minibatch (and spatial dimensions `H, W` for 2D inputs) to zero mean and unit variance, then applies learned per-channel scale $g$ and shift $\beta$. During eval, it uses exponentially smoothed running statistics collected during training.

**Why/When:** Standard inside ConvNets (ResNet, EfficientNet) where large batches provide reliable per-channel statistics; rarely used in Transformers because sequence lengths vary and small per-device microbatches break batch statistics.

**Key eq:**

$$\hat{x}_i = \frac{x_i - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}}, \qquad y_i = g \hat{x}_i + \beta, \qquad \mu_{\mathrm{run}} \leftarrow (1 - m)\mu_{\mathrm{run}} + m \mu_{\mathcal{B}}$$

**Example:**

```python
import torch, torch.nn as nn
x = torch.tensor([[[[1.]], [[10.]]], [[[3.]], [[20.]]]])  # [B=2, C=2, H=1, W=1]
bn = nn.BatchNorm2d(2, eps=1e-5, momentum=0.1)
bn.train(); y_tr = bn(x)
print([round(v, 4) for v in y_tr.view(2, 2).flatten().tolist()])          # [-1.0, -1.0, 1.0, 1.0]
print([round(v, 4) for v in bn.running_mean.tolist()], [round(v, 4) for v in bn.running_var.tolist()]) # [0.2, 1.5] [1.1, 5.9]
bn.eval(); y_ev = bn(x[:1])
print([round(v, 4) for v in y_ev.view(2).tolist()])                       # [0.7628, 3.4994]
```

**Gotchas & Edge Cases:**

- **Inverted `momentum` convention in PyTorch:** PyTorch updates `running = (1 - momentum) * running + momentum * batch_stat` (so `momentum=0.1` puts weight `0.1` on the *new* batch, `0.9` on history) — the exact opposite of SGD momentum!
- **Biased variance for normalizing, unbiased for `running_var`:** Notice above `bn.train()` normalizes with population variance (`1.0`, `25.0`), while `running_var` updates with Bessel-corrected sample variance (`2.0`, `50.0`: `0.9*1 + 0.1*2 = 1.1`, `0.9*1 + 0.1*50 = 5.9`). Reproducing BN by hand catches people off guard.
- **Batch size 1 crashes in `train()`:** A single spatial sample (`B=1, H=1, W=1`) has zero variance and raises `ValueError: Expected more than 1 value per channel when training`. Even `B=2..8` gives noisy statistics; switch to `GroupNorm`, `LayerNorm`, or `SyncBatchNorm`.
- **Gradient accumulation does NOT fix small microbatches:** Running 8 microbatches of size 4 still computes noisy BN stats over size 4, not 32, and updates running buffers 8 times per optimizer step.
- **Transfer-learning / fine-tuning trap:** Calling `model.train()` during fine-tuning on a small dataset overwrites pretrained ImageNet `running_mean` / `running_var` with tiny-batch noise. Freeze BN layers explicitly with `bn.eval()` when fine-tuning backbones.
- **Redundant bias before BN:** Any additive bias in a `Conv2d` / `Linear` immediately preceding `BatchNorm` cancels in $x - \mu_{\mathcal{B}}$; set `bias=False` on that layer to save parameters and ops.
- **Multi-GPU divergence without `SyncBatchNorm`:** Standard DDP computes BN stats independently per GPU replica. With small per-GPU batches, convert via `nn.SyncBatchNorm.convert_sync_batchnorm(model)` (note extra all-reduce latency) or drop BN altogether.
- **`track_running_stats=False` disables eval freezing:** If `track_running_stats=False`, BN always normalizes using the *current* batch even inside `eval()`, making predictions depend on sibling samples in the test batch.
- **FP16/BF16 accumulator precision:** Computing batch mean and variance in FP16 loses precision and can yield negative/inaccurate variances. PyTorch keeps BN reduction math and buffers in FP32 even under `autocast`.

**See:** [Layer Normalization](#layer-normalization) · [GroupNorm, InstanceNorm, and Weight Norm](#groupnorm-instancenorm-and-weight-norm) · [Dropout and DropPath](#dropout-and-droppath) · [Expectation, Variance, and Covariance](../00_math/probability_stats.md#expectation-variance-and-covariance) · **Learn more:** [torch.nn.BatchNorm2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html) · [Wikipedia: Batch normalization](https://en.wikipedia.org/wiki/Batch_normalization)

---

### Layer Normalization

**What:** LayerNorm (canonical home) normalizes each token/sample independently across its last `normalized_shape` feature dimensions to zero mean and unit variance, then applies learned elementwise gain $g$ and bias $\beta$. Because it never aggregates across the batch, train and eval behavior are identical.

**Why/When:** Workhorse normalization in BERT, GPT-2/GPT-3, ViT, and classic Transformers; handles variable sequence lengths and batch size 1 cleanly (for pre- vs post-norm placement, see [Pre-Norm vs Post-Norm](../03_transformers/transformer_block.md#pre-norm-vs-post-norm)).

**Key eq:**

$$\mathrm{LN}(x) = g \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta, \qquad \mu = \frac{1}{d}\sum_{i=1}^d x_i, \quad \sigma^2 = \frac{1}{d}\sum_{i=1}^d (x_i - \mu)^2$$

**Example:**

```python
import torch, torch.nn as nn
x = torch.tensor([[1., 2., 3., 4.], [10., 20., 30., 40.]])  # [B=2, d=4]
ln = nn.LayerNorm(4, eps=1e-5)
y = ln(x)
print([[round(v, 4) for v in r] for r in y.tolist()])       # [[-1.3416, -0.4472, 0.4472, 1.3416], [-1.3416, -0.4472, 0.4472, 1.3416]]
# Population variance (correction=0), NOT sample variance (correction=1)
mu = x.mean(-1, keepdim=True); var = x.var(-1, correction=0, keepdim=True)
print(torch.allclose(y, (x - mu) / torch.sqrt(var + 1e-5))) # True
print([round(v, 4) for v in x.var(-1, correction=0).tolist()], [round(v, 4) for v in x.var(-1, correction=1).tolist()]) # [1.25, 125.0] [1.6667, 166.6667]
```

**Gotchas & Edge Cases:**

- **Population variance ($N$), NOT Bessel-corrected ($N-1$):** `nn.LayerNorm` divides by $d$ (`correction=0`). Hand-written checks using `x.var(-1)` (PyTorch default `correction=1`) disagree with `nn.LayerNorm`, especially at small $d$.
- **`eps` sits INSIDE the square root:** LayerNorm computes $\sqrt{\sigma^2 + \epsilon}$, unlike Adam/GRPO where $\epsilon$ sits outside. Common defaults differ across models: PyTorch `1e-5`, BERT `1e-12`, T5 `1e-6`, GPT-2 `1e-5` — copying weights with the wrong `eps` shifts near-zero-variance channels.
- **Weight decay on `weight` ($g$) and `bias` ($\beta$):** Putting `LayerNorm` parameters into an AdamW weight-decay group shrinks $g \to 0$ over training, starving residual updates. Always exclude 1D norm params and biases from weight decay (`weight_decay=0.0`).
- **Low-precision variance overflow/cancellation:** Squaring large outliers in FP16 (`x > 256`) overflows variance to `inf`, and naive $\mathbb{E}[x^2] - \mathbb{E}[x]^2$ suffers catastrophic cancellation in FP32/BF16. Always upcast LayerNorm reductions to FP32 and use two-pass / Welford variance.
- **Constant input vector yields zero output and huge Jacobian:** If every coordinate of $x$ is identical ($x_i = c$), then $\sigma^2 = 0$ and the normalized output is `0` (before bias $\beta$). Its Jacobian is $(I - \mathbf{1}\mathbf{1}^\top / d)/\sqrt{\epsilon}$ ($\approx 316\times$ scale at $\epsilon = 10^{-5}$, diagonal `237.17` for $d=4$), amplifying perturbations perpendicular to $\mathbf{1}$ rather than damping gradients.
- **Scale and shift invariance holds before $g, \beta$:** LayerNorm satisfies $\mathrm{LN}(\alpha x + c) = \mathrm{LN}(x)$ for $\alpha > 0$ (up to $\epsilon$). Downstream layers therefore lose information about raw activation magnitude unless carried in the unnormalized residual stream.
- **Outlier features amplify norm suppression:** One huge outlier channel inflates $\sigma$ for the whole token, crushing all other coordinates toward zero after normalization. This interacts strongly with quantization (`INT8`/`FP8`) and attention-sink tokens.

**See:** [RMSNorm](#rmsnorm) · [Batch Normalization](#batch-normalization) · [Pre-Norm vs Post-Norm](../03_transformers/transformer_block.md#pre-norm-vs-post-norm) · [AdamW and Decoupled Weight Decay](optimizers.md#adamw-and-decoupled-weight-decay) · **Learn more:** [torch.nn.LayerNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html)

---

### RMSNorm

**What:** RMSNorm (canonical home) normalizes activations solely by their root-mean-square magnitude without subtracting the mean or adding a bias, then applies a learned gain $g$. Dropping mean-centering removes one reduction pass and parameter vector while matching LayerNorm quality in LLMs.

**Why/When:** Default normalization layer in modern decoder-only LLMs (Llama, Mistral, Qwen, Gemma, DeepSeek) and QK-Norm stability layers (for block placement, see [Pre-Norm vs Post-Norm](../03_transformers/transformer_block.md#pre-norm-vs-post-norm)).

**Key eq:**

$$\mathrm{RMSNorm}(x) = g \odot \frac{x}{\mathrm{RMS}(x)}, \qquad \mathrm{RMS}(x) = \sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}$$

**Example:**

```python
import torch, torch.nn as nn
x = torch.tensor([[1., 2., 3., 4.], [10., 20., 30., 40.]])
rms = nn.RMSNorm(4, eps=1e-6)
y = rms(x)
print([[round(v, 4) for v in r] for r in y.tolist()])      # [[0.3651, 0.7303, 1.0954, 1.4606], [0.3651, 0.7303, 1.0954, 1.4606]]
manual = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
print(torch.allclose(y, manual))                            # True
# Shift invariance check: RMSNorm is NOT shift-invariant, LayerNorm IS
print(torch.allclose(rms(x + 100.), y), torch.allclose(nn.LayerNorm(4)(x + 100.), nn.LayerNorm(4)(x), atol=1e-4)) # False True
```

**Gotchas & Edge Cases:**

- **NOT shift-invariant:** Unlike LayerNorm, adding a constant vector $c \mathbf{1}$ changes RMSNorm's output (`False` above). If earlier layers develop a large shared mean offset, RMSNorm scales it down into a near-constant direction rather than erasing it.
- **Gemma's `(1 + weight)` offset trap:** Standard PyTorch `nn.RMSNorm` and Llama compute `weight * x_norm` with `weight` initialized to `1.0`. Gemma instead initializes `weight` to `0.0` and computes `(1.0 + weight) * x_norm`, so weight decay shrinks gain toward `1.0` rather than `0.0`! Mixing checkpoints silently zeroes the layer.
- **`eps=None` default in `torch.nn.RMSNorm`:** Available natively since PyTorch 2.4 (`torch 2.10` here), `nn.RMSNorm(d)` defaults to `eps=None`, which substitutes `torch.finfo(x.dtype).eps` (`1.19e-7` for FP32, **`9.77e-4` for FP16**, **`7.81e-3` for BF16**!). Always pass `eps=1e-5` or `1e-6` explicitly.
- **Must compute variance/rsqrt in FP32:** Squaring `x` in BF16 or FP16 loses mantissa precision and overflows above `256` (in FP16). Compute `x_f32 = x.float()`, normalize, multiply by `g` (or cast back *after* multiplying — check checkpoint conventions; Llama multiplies after casting to `x.dtype`, others multiply in FP32).
- **Scale invariance preserves angle, drops norm:** `RMSNorm(alpha * x) == RMSNorm(x)` for $\alpha > 0$ (up to $\epsilon$), projecting vectors onto a sphere of radius $\sqrt{d}$. The zero vector stays finite at `0` because of `eps` inside the root.
- **Zero-mean weight-decay trap:** Just like LayerNorm, applying standard AdamW weight decay to Llama's `RMSNorm.weight` pulls gains toward `0`, destabilizing deep stacks. Always put norm weights in a `weight_decay=0.0` param group.
- **QK-Norm prevents attention logit explosion:** Applying RMSNorm per-head to $Q$ and $K$ before the dot product bounds attention logits regardless of weight growth, stabilizing large-LR / long-context training (used in Gemma-3, Qwen3, Olmo-2).

**See:** [Layer Normalization](#layer-normalization) · [Pre-Norm vs Post-Norm](../03_transformers/transformer_block.md#pre-norm-vs-post-norm) · [Attention Pathologies](../03_transformers/attention.md#attention-pathologies) · [Vectors and Norms](../00_math/linear_algebra.md#vectors-and-norms) · **Learn more:** [torch.nn.RMSNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.RMSNorm.html)

---

### GroupNorm, InstanceNorm, and Weight Norm

**What:** GroupNorm splits channels into $G$ groups and normalizes per-sample within each group (batch-size independent); InstanceNorm is the $G = C$ special case (per-sample, per-channel across space). WeightNorm instead reparameterizes each weight row into a scalar magnitude $g$ and unit direction $v / \Vert v \Vert_2$.

**Why/When:** GroupNorm dominates small-batch detection, segmentation, and diffusion UNets; InstanceNorm powers style transfer; WeightNorm stabilizes select GANs, RL critics, and physics-informed nets.

**Key eq:**

$$W = g \frac{v}{\Vert v \Vert_2}, \qquad \text{GroupNorm: } [B, G, C/G, H, W] \text{ normalized over } (C/G, H, W)$$

**Example:**

```python
import torch, torch.nn as nn
torch.manual_seed(0)
x = torch.tensor([[[[1., 3.]], [[5., 7.]], [[2., 4.]], [[6., 8.]]]])  # [1, 4, 1, 2]
gn = nn.GroupNorm(num_groups=2, num_channels=4)  # 2 channels per group
inn = nn.InstanceNorm2d(4)                       # 1 channel per group
print([round(v, 4) for v in gn(x)[0, :, 0, :].flatten().tolist()])  # [-1.3416, -0.4472, 0.4472, 1.3416, -1.3416, -0.4472, 0.4472, 1.3416]
print([round(v, 4) for v in inn(x)[0, :, 0, :].flatten().tolist()]) # [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]
lin = nn.utils.parametrizations.weight_norm(nn.Linear(3, 2, bias=False))
p = lin.parametrizations.weight
print(round(lin.weight.norm(dim=1).mean().item(), 4), tuple(p.original0.shape), tuple(p.original1.shape)) # 0.5356 (2, 1) (2, 3)
```

**Gotchas & Edge Cases:**

- **`num_channels % num_groups == 0` is mandatory:** `GroupNorm(G, C)` raises a `ValueError` if $C$ is not divisible by $G$. At $G = 1$ GroupNorm reduces to LayerNorm (across $C, H, W$); at $G = C$ it reduces to InstanceNorm.
- **`InstanceNorm2d` defaults to `affine=False`:** Unlike `BatchNorm2d` and `GroupNorm` (`affine=True`), `InstanceNorm2d` has **no** learnable scale or shift unless you pass `affine=True`, and defaults to `track_running_stats=False` (always uses current-sample spatial stats).
- **Deprecated `nn.utils.weight_norm` API:** Older code calls `torch.nn.utils.weight_norm(m)`, which is deprecated in favor of `torch.nn.utils.parametrizations.weight_norm(m)` (with `original0`/`original1` attributes rather than `weight_g`/`weight_v`). Remove parametrization before exporting with `remove_parametrizations`.
- **Single-pixel `InstanceNorm` crashes in `train()`:** On `[B, C, 1, 1]` feature maps, every channel has only 1 spatial element, so `InstanceNorm2d` raises `ValueError: Expected more than 1 spatial element when training` in training mode! Never put `InstanceNorm2d` after global pooling.
- **WeightNorm does NOT bound activation norms:** Because it constrains weight rows, not activations, scaling inputs by `10x` still scales outputs by `10x` — unlike LayerNorm/RMSNorm/BatchNorm.
- **Weight decay interacts awkwardly with WeightNorm:** Applying weight decay to the direction vector $v$ has almost no effect on the forward pass (since $v$ is normalized), only shrinking its norm until division by tiny $\Vert v \Vert_2$ amplifies gradient noise. Decay only the magnitude or disable decay on $v$.
- **GroupNorm channel ordering matters:** Adjacent channels share a group, so permuting channels changes the normalization (unlike LayerNorm with $G=1$ or InstanceNorm with $G=C$).

**See:** [Batch Normalization](#batch-normalization) · [Layer Normalization](#layer-normalization) · [Vectors and Norms](../00_math/linear_algebra.md#vectors-and-norms) · **Learn more:** [torch.nn.GroupNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.GroupNorm.html)

---

### Label Smoothing and Mixup

**What:** Label smoothing blends a hard one-hot target with a uniform distribution over all $K$ classes, capping optimal logit margins to prevent overconfidence. Mixup takes random convex combinations of pairs of inputs and targets, forcing linear interpolation of predictions between examples.

**Why/When:** Standard regularizers in vision classification (ResNet/ViT recipes) and classic seq2seq Transformers (e.g., original Transformer used `label_smoothing=0.1`); rarely used in modern LLM pretraining because it degrades rare-token log-probabilities.

**Key eq:**

$$q_k = (1 - \varepsilon)\,\mathbf{1}[k = y] + \frac{\varepsilon}{K}, \qquad \tilde{x} = \lambda_{\mathrm{mix}} x_i + (1-\lambda_{\mathrm{mix}}) x_j, \quad \tilde{y} = \lambda_{\mathrm{mix}} y_i + (1-\lambda_{\mathrm{mix}}) y_j$$

**Example:**

```python
import torch, torch.nn.functional as F
logits = torch.tensor([[4.0, 0.0, 0.0]])
y = torch.tensor([0])
ce = F.cross_entropy(logits, y)
ce_ls = F.cross_entropy(logits, y, label_smoothing=0.1)
# Soft target q = (1-eps)*one_hot + eps/K
q = torch.tensor([[0.9 + 0.1/3, 0.1/3, 0.1/3]])
print(round(ce.item(), 4), round(ce_ls.item(), 4), round((-q * F.log_softmax(logits, -1)).sum().item(), 4)) # 0.036 0.3026 0.3026
# Mixup: lam * x1 + (1-lam) * x2
lam = 0.7; y1, y2 = torch.tensor([1., 0., 0.]), torch.tensor([0., 1., 0.])
print([round(v, 4) for v in (lam * y1 + (1 - lam) * y2).tolist()])                                          # [0.7, 0.3, 0.0]
```

**Gotchas & Edge Cases:**

- **Loss floor is strictly positive:** With label smoothing $\varepsilon > 0$, even a perfect model cannot achieve loss `0`; its floor is the entropy $H(q) > 0$. Comparing smoothed train loss directly against unsmoothed validation loss looks artificially inverted!
- **Perplexity & calibration distortion:** Label smoothing penalizes putting mass on the true class above $1 - \varepsilon + \varepsilon/K$, hurting exact probabilities and inflating perplexity. In knowledge distillation, teachers trained with label smoothing can actually produce *worse* soft targets (Müller et al., 2019).
- **Large-vocabulary uniform smoothing trap:** In LLMs ($K \approx 128{,}000$), adding $\varepsilon / K$ to every irrelevant token pushes probability mass onto impossible tokens and hurts downstream generation and calibration. Prefer `z-loss` or unsmoothed CE for LM pretraining.
- **Mixup breaks discrete tokens and `CrossEntropyLoss` indices:** Mixing integer token IDs is meaningless (interpolate embeddings instead), and mixed targets must be **float probability vectors** — `F.cross_entropy` supports soft targets directly, or compute `lam * ce(logits, y1) + (1-lam) * ce(logits, y2)`.
- **Symmetric $\mathrm{Beta}(\alpha, \alpha)$ concentration:** Very small $\alpha$ (`0.1`) samples near `0`/`1` (mild mixup); $\alpha = 1$ is uniform; large $\alpha$ concentrates near `0.5` and can underfit clean inputs. Disable Mixup during the final cooldown epochs for sharpest accuracy.
- **Manifold ambiguity when classes are identical or fine-grained:** Averaging two visually distinct digits or semantically incompatible labels (`"cat"` + `"dog"`) works for coarse classification, yet breaks tasks needing exact boundaries (OCR, counting, localization, code generation).
- **Never apply smoothing or Mixup at validation/test time:** Always evaluate with clean hard labels and `label_smoothing=0.0` so metrics remain comparable across experiments.

**See:** [Loss Functions in Deep Learning](nn_basics.md#loss-functions-in-deep-learning) · [Calibration, Brier Score, and ECE](../01_classic_ml/metrics.md#calibration-brier-score-and-ece) · [Cross-Entropy](../00_math/information_theory.md#cross-entropy) · [Data Augmentation and Early Stopping](#data-augmentation-and-early-stopping)

---

### Data Augmentation and Early Stopping

**What:** Data augmentation applies label-preserving transforms (crops, flips, jitter, CutMix, noise) during training to expand effective dataset diversity and encode invariances. Early stopping monitors a held-out validation metric and halts training (restoring the best checkpoint) once improvement stalls for `patience` checks.

**Why/When:** Both are cheap, model-agnostic defenses against overfitting — essential for vision training, tabular fine-tuning, and multi-epoch SFT on limited instruction datasets.

**Key eq:**

$$\theta^{\ast} = \arg\min_{t \le t_{\mathrm{stop}}} \mathcal{L}_{\mathrm{val}}(\theta_t), \qquad t_{\mathrm{stop}} = \min\lbrace t : \mathcal{L}_{\mathrm{val}}(\theta_{t-j}) \ge \min_{s \le t-p}\mathcal{L}_{\mathrm{val}}(\theta_s)\;\forall j \in \lbrace 0,\dots,p-1\rbrace\rbrace$$

**Example:**

```python
val_losses = [1.20, 0.95, 0.80, 0.82, 0.81, 0.85, 0.90]
patience, best, bad, best_ep, stop_ep = 2, float('inf'), 0, 0, None
for ep, vl in enumerate(val_losses):
    if vl < best:
        best, best_ep, bad = vl, ep, 0
    else:
        bad += 1
        if bad >= patience: stop_ep = ep; break
print(best_ep, best, stop_ep)  # 2 0.8 4
# CutMix / RandomErasing kept area fraction (0.5 x 0.5 patch dropped)
print(round(1 - 0.5 * 0.5, 4)) # 0.75
```

**Gotchas & Edge Cases:**

- **Label-breaking augmentations:** Horizontal flips invert `"left"`/`"right"` arrows and turn `"b"` into `"d"` (breaking OCR and chirality tasks); heavy hue jitter ruins flower/medical-stain classification; cropping off small objects breaks detection without matching bounding-box updates.
- **Augmenting validation/test data creates leakage or noise:** Apply stochastic augmentations strictly to the **training** split (`train_dataset`), never to validation or test. Use deterministic resize/center-crop at evaluation (unless deliberately doing Test-Time Augmentation).
- **Saving the *last* checkpoint instead of the *best*:** Early stopping detects overfitting *after* `patience` degraded epochs; always reload `best_state_dict` from `best_ep`, not the weights at `stop_ep`!
- **Grokking and LR-schedule interaction:** Stopping prematurely on a flat validation plateau can cut off delayed generalization (see [Grokking and Loss Landscape Geometry](training_dynamics.md#grokking-and-loss-landscape-geometry)). Likewise, a cosine LR schedule can plateau early while LR is still high, only dropping sharply during final cooldown.
- **Double-dipping on the validation set:** Selecting both hyperparameters *and* the exact stopping epoch on the same validation set slightly overestimates true generalization. Report final numbers on a separate untouched test set.
- **Early stopping on noisy minibatch loss:** Evaluating on too small a val set triggers spurious resets or early halts due to sampling variance. Add a `min_delta` tolerance and ensure enough validation samples.
- **DataLoader worker RNG duplication:** Since PyTorch 1.9, forked workers automatically re-seed `torch`, Python's `random`, and legacy `np.random` per worker; the remaining trap is RNG objects created **pre-fork** (e.g., `np.random.default_rng()` stored in `Dataset.__init__`), which duplicate identical augmentation streams across workers unless re-seeded in `worker_init_fn`.
- **Training loss rising while val loss falls (or vice versa):** During SFT on small datasets, token cross-entropy can rise on held-out text even while downstream accuracy/pass@k keeps improving; monitor task-aligned metrics alongside val loss.

**See:** [Train, Validation, and Test Splits](../01_classic_ml/ml_fundamentals.md#train-validation-and-test-splits) · [Data Leakage](../01_classic_ml/ml_fundamentals.md#data-leakage) · [Grokking and Loss Landscape Geometry](training_dynamics.md#grokking-and-loss-landscape-geometry) · [Label Smoothing and Mixup](#label-smoothing-and-mixup) · **Learn more:** [Wikipedia: Early stopping](https://en.wikipedia.org/wiki/Early_stopping)
