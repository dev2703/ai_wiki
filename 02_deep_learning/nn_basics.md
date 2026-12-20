# Neural Network Basics
> Scope: perceptrons, MLPs, activation functions, backpropagation, DL losses, universal approximation, and weight tying · **Related:** [README.md](README.md) · [optimizers.md](optimizers.md) · [regularization_norm.md](regularization_norm.md) · [training_dynamics.md](training_dynamics.md) · [rnn_lstm.md](rnn_lstm.md) · **Source:** HG Part I + broader DL

### Perceptron and MLP

**What:** A perceptron computes a linear projection followed by a threshold, separating only linearly separable classes. A multilayer perceptron (MLP) stacks affine layers $x \mapsto Wx + b$ with elementwise nonlinearities, composing hidden representations that carve arbitrarily curved decision boundaries.

**Why/When:** MLPs serve as standalone tabular/embedding classifiers and as the token-wise feed-forward sublayer inside every Transformer block.

**Key eq:**

$$h^{(\ell)} = \phi\left(W^{(\ell)} h^{(\ell-1)} + b^{(\ell)}\right), \qquad \hat{y} = W^{(L)} h^{(L-1)} + b^{(L)}$$

**Example:**

```python
import torch, torch.nn as nn
X = torch.tensor([[0.,0.],[0.,1.],[1.,0.],[1.,1.]])
torch.manual_seed(0)
mlp = nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 1))
print([tuple(p.shape) for p in mlp.parameters()])        # [(4, 2), (4,), (1, 4), (1,)]
print(sum(p.numel() for p in mlp.parameters()))          # 17
print([round(v, 4) for v in mlp(X).squeeze(-1).tolist()]) # [0.2072, 0.1701, 0.4446, 0.3598]
lin = nn.Linear(2, 1)
print(tuple(lin.weight.shape), tuple(lin.bias.shape))    # (1, 2) (1,)
```

**Gotchas & Edge Cases:**

- **Linear collapse without nonlinearities:** Stacking $L$ affine layers with no activation collapses algebraically to one affine map $W_{\mathrm{eff}} x + b_{\mathrm{eff}}$ regardless of width or depth, while adding extra non-convexity and wasted FLOPs.
- **`nn.Linear` stores `W` transposed:** Math papers write $Wx$ with $W \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}$, and `nn.Linear(in, out)` stores `weight` as `[out, in]` and computes `x @ weight.T + bias`. Manually multiplying `x @ lin.weight` fails or silently computes the transpose when square!
- **Symmetric zero initialization kills hidden units:** Setting all weights to `0` (or the same constant) makes every neuron in a layer compute identical outputs and receive identical gradients forever. Random symmetry-breaking init is mandatory (see [Xavier and He Initialization](training_dynamics.md#xavier-and-he-initialization)).
- **Default `nn.Linear` init is Kaiming uniform with `a=sqrt(5)`:** PyTorch's default init scales weights by $1/\sqrt{d_{\mathrm{in}}}$ and biases uniformly on $[-1/\sqrt{d_{\mathrm{in}}}, 1/\sqrt{d_{\mathrm{in}}}]$, which is tuned for LeakyReLU rather than GELU/SiLU or deep residual blocks. Transformers override this explicitly.
- **Unbiased linear layers and norm interaction:** When an `nn.Linear` feeds immediately into `BatchNorm`, its own `bias` cancels out identically (`LayerNorm` removes only the mean of the bias across features, not the entire bias vector). Modern LLM FFNs and QKV/O projections set `bias=False` to save params and simplify fused GEMMs.
- **Broadcasting surprise on trailing dim:** `nn.Linear` operates strictly on the last axis `x[..., d_in] -> [..., d_out]`, so passing a 1D `[d_in]` vector works, while passing `[B, d_in, T]` raises a shape error or misbehaves if `T == d_in`. Always assert shapes before projecting.
- **XOR cannot be solved by a single perceptron:** Minsky and Papert showed a linear hyperplane cannot separate `(0,0),(1,1)` from `(0,1),(1,0)`. Adding just one hidden layer of width 2 with a nonlinearity solves XOR exactly.

**See:** [Activation Functions](#activation-functions) · [Backpropagation in Neural Nets](#backpropagation-in-neural-nets) · [Feed-Forward Networks and SwiGLU](../03_transformers/transformer_block.md#feed-forward-networks-and-swiglu) · [Matrix Multiplication and Transpose](../00_math/linear_algebra.md#matrix-multiplication-and-transpose) · **Learn more:** [torch.nn.Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html) · [CS231n Neural Networks 1](https://cs231n.github.io/neural-networks-1/)

---

### Activation Functions

**What:** Activation functions apply elementwise nonlinearities so stacked layers represent non-affine functions while controlling gradient flow. ReLU preserves unit slope on positives, whereas smooth non-monotonic gates like GELU and SiLU (Swish) avoid hard dead zones at zero.

**Why/When:** ReLU dominates classic CNNs; GELU drives BERT/GPT-2/ViT; SiLU powers SwiGLU FFNs in Llama, Qwen, Mistral, and DeepSeek.

**Key eq:**

$$\mathrm{ReLU}(x)=\max(0,x), \quad \mathrm{GELU}(x)=x\,\Phi(x), \quad \mathrm{SiLU}(x)=x\,\sigma(x)$$

**Example:**

```python
import torch, torch.nn.functional as F
x = torch.tensor([-2., -0.5, 0., 0.5, 2.])
print([round(v, 4) for v in F.relu(x).tolist()])                    # [0.0, 0.0, 0.0, 0.5, 2.0]
print([round(v, 4) for v in F.gelu(x).tolist()])                    # [-0.0455, -0.1543, 0.0, 0.3457, 1.9545]
print([round(v, 4) for v in F.silu(x).tolist()])                    # [-0.2384, -0.1888, 0.0, 0.3112, 1.7616]
print([round(v, 4) for v in F.gelu(x, approximate='tanh').tolist()])# [-0.0454, -0.1543, 0.0, 0.3457, 1.9546]
print([round(v, 4) for v in torch.tanh(x).tolist()])                # [-0.964, -0.4621, 0.0, 0.4621, 0.964]
print([round(v, 4) for v in torch.sigmoid(x).tolist()])             # [0.1192, 0.3775, 0.5, 0.6225, 0.8808]
```

**Gotchas & Edge Cases:**

- **Dying ReLU:** Large negative biases or oversized learning rates push pre-activations below `0` for every input, making both output and gradient identically `0`. The unit never recovers; LeakyReLU, GELU, or SiLU keep nonzero slope near `0`.
- **Sigmoid/tanh saturation kills gradients:** `sigmoid'(x) <= 0.25` everywhere, so multiplying across $L$ layers shrinks gradients by at least $4^{-L}$. Positive-only sigmoid outputs also induce zig-zagging weight updates because all incoming gradients share one sign per neuron.
- **`F.gelu` exact vs `approximate='tanh'` mismatch:** PyTorch defaults to `approximate='none'` (exact `erf`), whereas older GPT-2/Megatron checkpoints use the Hendrycks tanh approximation (`gelu_new`). Mixing them causes small numerical drift (~`1e-4` per layer) that compounds across deep stacks.
- **ReLU is non-differentiable at `0`:** Frameworks adopt the subgradient convention `relu'(0) = 0`, which means exact zero pre-activations block gradient flow. In BF16/FP16 where rounding creates exact zeros more often, smooth activations are more stable.
- **In-place `relu_(x)` autograd traps:** Calling `F.relu(x, inplace=True)` saves memory only when `x` is not needed by another branch (e.g., a residual skip connection or `x` itself). Using `inplace=True` right after a forked tensor triggers `RuntimeError: modified by an inplace operation`.
- **Unbounded positive outputs overflow FP16:** Unlike `tanh`/`sigmoid`, ReLU/GELU/SiLU are unbounded above; massive activations in deep FFNs can exceed FP16's `65504` ceiling. Use `BF16`, residual scaling, or QK/pre-norm layers to keep magnitudes bounded.
- **Non-monotonic negative lobes affect init gain:** Both GELU and SiLU dip negative (minimum $\approx -0.17$ for GELU, $\approx -0.278$ for SiLU) and have variance gain distinct from ReLU's $\sqrt{2}$. Pair with appropriate initialization or normalization.
- **ReLU induces sparse activations:** Squared ReLU (`relu(x)**2`) and ReLU create exact zeros, enabling activation sparsity speedups at inference, whereas GELU/SiLU keep activations dense.

**See:** [Perceptron and MLP](#perceptron-and-mlp) · [Feed-Forward Networks and SwiGLU](../03_transformers/transformer_block.md#feed-forward-networks-and-swiglu) · [Vanishing and Exploding Gradients](training_dynamics.md#vanishing-and-exploding-gradients) · [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · **Learn more:** [torch.nn.GELU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GELU.html) · [torch.nn.SiLU](https://docs.pytorch.org/docs/stable/generated/torch.nn.SiLU.html) · [Wikipedia: ReLU](https://en.wikipedia.org/wiki/Rectifier_(neural_networks))

---

### Backpropagation in Neural Nets

**What:** Backpropagation applies reverse-mode autodiff to a scalar loss, propagating upstream adjoints $\delta^{(\ell)} = \partial \mathcal{L} / \partial z^{(\ell)}$ backward from output to input via local Jacobian-vector products. It computes gradients for all $P$ parameters in roughly $2\times$ the forward FLOPs.

**Why/When:** Every gradient-based neural network training step executes one forward pass plus one backward pass, making backward cost and activation memory dominant system bottlenecks.

**Key eq:**

$$\delta^{(\ell)} = \left((W^{(\ell+1)})^\top \delta^{(\ell+1)}\right) \odot \phi'(z^{(\ell)}), \qquad \frac{\partial \mathcal{L}}{\partial W^{(\ell)}} = \delta^{(\ell)} (h^{(\ell-1)})^\top$$

**Example:**

```python
import torch
torch.manual_seed(0)
x = torch.tensor([1., -2.])
w1 = torch.tensor([[0.5, -0.3], [0.2, 0.4]], requires_grad=True)
w2 = torch.tensor([0.7, -0.5], requires_grad=True)
h = torch.relu(w1 @ x)
y = (w2 @ h).pow(2) * 0.5
y.backward()
print(round(y.item(), 4), [round(v, 4) for v in h.tolist()])         # 0.2964 [1.1, 0.0]
print([round(v, 4) for v in w2.grad.tolist()])                       # [0.847, 0.0]
print([[round(v + 0.0, 4) for v in r] for r in w1.grad.tolist()])    # [[0.539, -1.078], [0.0, 0.0]]
```

**Gotchas & Edge Cases:**

- **Activation memory scales linearly with depth and sequence length:** Forward must save intermediate activations ($h^{(\ell-1)}$, `z`, masks) for the backward VJP. For LLMs, activation memory easily dwarfs model weights unless you enable activation checkpointing (`torch.utils.checkpoint`), trading ~33% extra FLOPs for huge VRAM savings.
- **`.grad` accumulates instead of overwriting:** Calling `loss.backward()` adds into existing `.grad` buffers. Forgetting `optimizer.zero_grad(set_to_none=True)` sums gradients across steps silently; `set_to_none=True` (default since PyTorch 2.0) also saves memory writes and skips zero-init checks, so readers must handle `None`.
- **`backward()` fails on non-scalar outputs:** Calling `y.backward()` when `y.numel() > 1` raises `RuntimeError: grad can be implicitly created only for scalar outputs` unless you supply a matching `gradient=` vector (which performs the VJP `v^T J`).
- **Calling `backward()` twice frees the graph:** By default `retain_graph=False` destroys saved intermediates after the first backward call. Second-order gradients or multi-loss backprops need `retain_graph=True` or `create_graph=True`, both of which spike peak memory.
- **Non-differentiable ops & silent `torch.where` NaN grads:** `argmax`, rounding, and discrete sampling have zero gradient almost everywhere (requiring straight-through estimators or REINFORCE). Worse, `torch.where(x > 0, torch.log(x), 0)` still backpropagates `NaN` from the inactive branch — clamp the **input** (`x.clamp_min(1e-12)`) before the op.
- **`.detach()` stops gradients, `.data` is unsafe:** Detaching a tensor breaks graph tracking cleanly while sharing storage (beware subsequent in-place edits). Never mutate `.data` — it bypasses autograd version counters and silently produces wrong gradients.
- **Backward computes `2x` forward matmul FLOPs:** For $Y = XW$, backward requires both $dX = dY W^\top$ and $dW = X^\top dY$, yielding the classic $1 + 2 = 3$ rule ($6N$ FLOPs per token, $6ND$ total for dense training).
- **In-place ops break saved tensors:** Mutating a tensor required by a backward formula (`h += 1` after `relu`) triggers a version-counter error at backward time. Enable `torch.autograd.set_detect_anomaly(True)` only when debugging because it severely slows execution.

**See:** [Chain Rule and Computation Graphs](../00_math/calculus_autodiff.md#chain-rule-and-computation-graphs) · [Forward vs Reverse-Mode Autodiff](../00_math/calculus_autodiff.md#forward-vs-reverse-mode-autodiff) · [Jacobian and Matrix Calculus](../00_math/calculus_autodiff.md#jacobian-and-matrix-calculus) · [Vanishing and Exploding Gradients](training_dynamics.md#vanishing-and-exploding-gradients) · **Learn more:** [Wikipedia: Backpropagation](https://en.wikipedia.org/wiki/Backpropagation)

---

### Loss Functions in Deep Learning

**What:** Deep learning losses map model predictions and targets to a differentiable scalar encoding the maximum-likelihood or robust objective: cross-entropy for categorical logits, BCE-with-logits for independent binary labels, MSE for Gaussian regression, and Huber (smooth L1) for outlier-resistant regression.

**Why/When:** Loss choice determines gradient magnitude at confident errors, probability calibration, and numerical stability across classification, generation, and RL value fitting.

**Key eq:**

$$\mathcal{L}_{\mathrm{CE}} = -\log\frac{e^{z_y}}{\sum_k e^{z_k}}, \qquad \mathcal{L}_{\mathrm{BCE}} = -\bigl[y\log\sigma(z)+(1-y)\log(1-\sigma(z))\bigr]$$

**Example:**

```python
import torch, torch.nn.functional as F
logits = torch.tensor([[2.0, 0.5, -1.0], [0.1, 2.5, 0.2]])
targets = torch.tensor([0, 1])
ce = F.cross_entropy(logits, targets)
probs = torch.softmax(logits, dim=-1)
nll = -torch.log(probs[torch.arange(2), targets]).mean()
print(round(ce.item(), 4), round(nll.item(), 4))                            # 0.208 0.208
b_logits = torch.tensor([2.0, -3.0]); b_y = torch.tensor([1., 0.])
print(round(F.binary_cross_entropy_with_logits(b_logits, b_y).item(), 4))  # 0.0878
err = torch.tensor([0.5, 3.0]); z = torch.zeros_like(err)
print(round(F.mse_loss(err, z).item(), 4), round(F.huber_loss(err, z, delta=1.0).item(), 4)) # 4.625 1.3125
```

**Gotchas & Edge Cases:**

- **Double-softmax bug:** `nn.CrossEntropyLoss` and `F.cross_entropy` fuse `log_softmax` + `NLLLoss` and expect **raw logits**. Passing `softmax(logits)` compresses inputs to `[0, 1]`, stalling gradients and preventing the loss from approaching zero; use `NLLLoss` only with `log_softmax`.
- **`BCELoss(sigmoid(x))` overflows/NaNs:** Computing `log(sigmoid(-200.))` gives `-inf` in FP32. Always use `BCEWithLogitsLoss`, which applies the stable log-sum-exp formulation $\max(z, 0) - zy + \log(1 + e^{-\lvert z \rvert})$.
- **Class axis is `dim=1`, NOT `dim=-1`:** For 3D inputs `[B, T, V]`, `F.cross_entropy` requires `[B, V, T]` or flattened `[B*T, V]` with `[B*T]` int64 targets. Passing `[B, T, V]` raises a cryptic dimension error or — when `T == V` — silently computes loss over time!
- **All-`-100` batch returns `NaN`:** With `ignore_index=-100` and `reduction='mean'`, a microbatch where every token is masked divides `0 / 0 = NaN` in PyTorch. Guard with a valid-token count check or use `reduction='sum'` divided by global valid tokens (`>= 1`).
- **Shape mismatch in `MSELoss` / `BCEWithLogitsLoss`:** `BCEWithLogitsLoss` raises a target-size mismatch error on `[B, 1]` vs `[B]`, while `MSELoss` broadcasts `[B, 1]` against `[B]` into `[B, B]` with a `UserWarning` (neither fails silently). Always assert `pred.shape == target.shape`.
- **Target dtype requirements:** `CrossEntropyLoss` requires `torch.long` (`int64`) class indices (or matching float probabilities for soft labels). `BCEWithLogitsLoss` requires **float** targets of the same dtype as logits — passing `int64` crashes.
- **`SmoothL1Loss` vs `HuberLoss` scaling:** At `delta=beta`, `F.huber_loss` equals `beta * F.smooth_l1_loss` for the linear region when `beta != 1.0` because `HuberLoss` multiplies the linear tail by `delta` while `SmoothL1Loss` divides the quadratic region by `beta`. They agree only at `beta = delta = 1.0`.
- **FP32 loss accumulation in mixed precision:** Computing cross-entropy reductions in FP16/BF16 loses precision across large vocabularies (`V >= 128k`) and long contexts. Cast final logits to FP32 before `log_softmax` / `cross_entropy`.

**See:** [Cross-Entropy](../00_math/information_theory.md#cross-entropy) · [Log-Space Arithmetic and Log-Sum-Exp](../00_math/calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) · [Log Loss and Multi-Class Scoring](../01_classic_ml/metrics.md#log-loss-and-multi-class-scoring) · [Label Smoothing and Mixup](regularization_norm.md#label-smoothing-and-mixup) · [Language Modeling Head](../03_transformers/prediction_heads.md#language-modeling-head) · **Learn more:** [CS231n Neural Networks 1](https://cs231n.github.io/neural-networks-1/)

---

### Universal Approximation and Depth

**What:** Universal approximation theorems show a single hidden layer with non-polynomial activations can approximate any continuous function on a compact domain to arbitrary error $\varepsilon$. However, shallow width can grow exponentially in dimension, whereas depth composes features hierarchically to build exponentially many linear regions per parameter.

**Why/When:** Explains why modern vision and language models favor deep residual stacks over ultra-wide 2-layer MLPs — and why expressivity alone says nothing about learnability or generalization.

**Key eq:**

$$\sup_{x \in K} \lvert f(x) - \hat{f}_m(x) \rvert \lt \varepsilon, \qquad R_{\mathrm{ReLU}}(L, w) = \Omega\left(\left(\frac{w}{d}\right)^{d(L-1)} w^d\right)$$

**Example:**

```python
import torch
x = torch.linspace(-1, 1, 5).unsqueeze(1)
# ReLU(x + 0.5) - 2 ReLU(x) + ReLU(x - 0.5) builds a tent (bump)
f = torch.relu(x + 0.5) - 2 * torch.relu(x) + torch.relu(x - 0.5)
print([round(v, 4) for v in f.squeeze(-1).tolist()])  # [0.0, 0.0, 0.5, 0.0, 0.0]
# Depth k composes linear regions exponentially: sawtooth g(t) = 1 - |2t - 1|
t = torch.linspace(0, 1, 9)
g = lambda u: 1.0 - torch.abs(2.0 * u - 1.0)
print([round(v, 4) for v in g(t).tolist()])           # [0.0, 0.25, 0.5, 0.75, 1.0, 0.75, 0.5, 0.25, 0.0]
print([round(v, 4) for v in g(g(t)).tolist()])        # [0.0, 0.5, 1.0, 0.5, 0.0, 0.5, 1.0, 0.5, 0.0]
```

**Gotchas & Edge Cases:**

- **Approximation $\neq$ optimization $\neq$ generalization:** Universal approximation is an *existence* statement — it does not guarantee SGD finds the weights, nor that the fitted function generalizes outside the training points.
- **Compact domain only:** Error guarantees hold only inside a bounded compact set $K \subset \mathbb{R}^d$. MLPs extrapolate poorly outside training support (ReLU nets become piecewise affine; periodic or polynomial tasks fail abruptly out of range).
- **Polynomial activations fail the theorem:** A network whose activation is a degree-$k$ polynomial can only represent polynomials of degree at most $k^L$; it can never uniformly approximate non-polynomial targets like $\sin(x)$ over an interval with fixed depth.
- **Width vs depth bottleneck in narrow ReLU nets:** A ReLU MLP whose width $w \le d$ in an intermediate layer cannot approximate arbitrary continuous functions (it lacks room to preserve the input manifold). Minimum width for $L^p$ universality scales as $d + 1$ for ReLU.
- **Deep plain networks lose trainability:** Depth buys exponential linear regions theoretically, yet without residual connections, normalization, and proper init, very deep networks suffer vanishing/exploding gradients or rank collapse, performing worse than shallower ones.
- **Transformers have separate sequence-length limits:** Standard self-attention is a universal approximator of continuous sequence-to-sequence functions, yet fixed-precision single-layer transformers struggle with global parity, counting, or exact long-range indexing (see [Attention Pathologies](../03_transformers/attention.md#attention-pathologies)).

**See:** [Perceptron and MLP](#perceptron-and-mlp) · [Double Descent and Interpolation](training_dynamics.md#double-descent-and-interpolation) · [Residual Connections and Highway Paths](training_dynamics.md#residual-connections-and-highway-paths) · [Bias-Variance and Model Complexity](../01_classic_ml/ml_fundamentals.md#bias-variance-and-model-complexity) · **Learn more:** [Wikipedia: Universal approximation theorem](https://en.wikipedia.org/wiki/Universal_approximation_theorem)

---

### Weight Tying and Parameter Sharing

**What:** Parameter sharing reuses the same weight tensor across multiple positions or modules — convolutions across space, RNN cells across time, attention heads across tokens, and tied input/output embeddings across vocabulary lookup and logit projection. It cuts memory and enforces equivariance or symmetry priors.

**Why/When:** Weight tying saves $V \cdot d$ parameters in small-to-medium LLMs (e.g., GPT-2, Gemma, Qwen-small), though frontier large-vocab models often untie embeddings and LM heads for optimization flexibility.

**Key eq:**

$$W_{\mathrm{out}} = W_{\mathrm{emb}}^\top \implies z_t = W_{\mathrm{emb}}\, h_t, \qquad \frac{\partial \mathcal{L}}{\partial W_{\mathrm{emb}}} = g_{\mathrm{in}} + g_{\mathrm{out}}$$

**Example:**

```python
import torch, torch.nn as nn
torch.manual_seed(0)
V, d = 1000, 64
emb = nn.Embedding(V, d); head = nn.Linear(d, V, bias=False)
print(sum(p.numel() for p in [emb.weight, head.weight]))   # 128000
head.weight = emb.weight
mod = nn.ModuleDict({'emb': emb, 'head': head})
print(sum(p.numel() for p in mod.parameters()))            # 64000
print(head.weight is emb.weight, head.weight.data_ptr() == emb.weight.data_ptr())  # True True
logits = head(emb(torch.tensor([[1, 2]])))
print(tuple(logits.shape), torch.allclose(logits[0, 0, 1], emb.weight[1].pow(2).sum())) # (1, 2, 1000) True
```

**Gotchas & Edge Cases:**

- **Naive param counting double-counts tied tensors:** Summing `[p.numel() for m in model.modules() for p in m.parameters(recurse=False)]` counts tied embeddings twice. Always iterate `model.parameters()`, which deduplicates by tensor identity.
- **Weight decay / optimizer group bugs on tied weights:** Passing duplicate references into two different AdamW parameter groups either raises `ValueError: some parameters appear in more than one parameter group` or — if cloned/mistied — silently drifts the two copies apart. Always apply tying *before* constructing the optimizer.
- **`torch.save` / `safetensors` serialization trap:** `safetensors` forbids two keys pointing to the exact same storage unless explicitly configured (`save_model` handles shared tensors by dropping the alias). Loading a checkpoint without re-calling `model.tie_weights()` leaves the LM head randomly initialized!
- **Copy instead of alias (`head.weight.data.copy_(...)`):** Copying initializes both tensors identically but leaves them **untied**; they diverge on the first optimizer step and waste $V \cdot d$ memory. True tying assigns `head.weight = emb.weight` so `data_ptr()` matches.
- **Gradients sum from both uses:** With tied input/output embeddings, every backward step adds the sparse lookup gradient (only tokens present in the batch) and the dense LM-head gradient (all $V$ rows). This interacts with embedding scaling ($\sqrt{d}$) and rare-token drift.
- **Pipeline parallelism complication:** Splitting a model across pipeline stages places `emb` on stage 0 and `lm_head` on stage $P-1$, requiring an extra all-reduce on tied gradients across the first and last GPUs every step. Many giant models untie to avoid this communication.
- **Noisy self-similarity bias at init:** With tied weights, input token $i$'s embedding dot-products with its own output vector ($\Vert e_i \Vert^2 > 0$), slightly favoring repeating the input token early in training unless initialized appropriately (`std ~ 0.02` or scaled by $1/\sqrt{d}$).

**See:** [Token Embeddings and Weight Tying](../03_transformers/embeddings_positional.md#token-embeddings-and-weight-tying) · [Language Modeling Head](../03_transformers/prediction_heads.md#language-modeling-head) · [AdamW and Decoupled Weight Decay](optimizers.md#adamw-and-decoupled-weight-decay) · [Vanilla RNN and BPTT](rnn_lstm.md#vanilla-rnn-and-bptt) · **Learn more:** [torch.nn.Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html)
