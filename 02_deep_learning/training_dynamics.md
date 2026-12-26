# Training Dynamics
> Scope: weight initialisation, gradient flow through depth, residual paths, batch-size and learning-rate scaling, double descent and grokking with PyTorch 2.10 defaults · **Related:** [README.md](README.md) · [nn_basics.md](nn_basics.md) · [optimizers.md](optimizers.md) · [regularization_norm.md](regularization_norm.md) · [rnn_lstm.md](rnn_lstm.md) · **Source:** HG Part I + broader DL

### Xavier and He Initialization

**What:** Initialisation chooses weight variance so activations and gradients keep a stable scale across layers. Xavier/Glorot uses $\mathrm{Var}(w)=2/(n_{\mathrm{in}}+n_{\mathrm{out}})$ for linear/tanh units; He/Kaiming uses $\mathrm{Var}(w)=2/n_{\mathrm{in}}$, with the factor 2 compensating for ReLU zeroing half the pre-activations.

**Why/When:** Every network trained from scratch; wrong scale gives vanishing or exploding signals in the first forward pass, before any learning.

**Key eq:**

$$\text{Xavier uniform: } w\sim\mathcal U(-a,a),\ a=\sqrt{\tfrac{6}{n_{\mathrm{in}}+n_{\mathrm{out}}}}\qquad \text{He normal: } w\sim\mathcal N\big(0,\tfrac{2}{n_{\mathrm{in}}}\big)$$

**Example:**

```python
import torch
torch.manual_seed(0)
def depth_rms(init, n=10, d=256):
    x = torch.randn(512, d)
    for _ in range(n):
        w = torch.empty(d, d); init(w); x = torch.relu(x @ w.T)
    return float(f"{x.pow(2).mean().sqrt().item():.2g}")
he = lambda w: torch.nn.init.kaiming_normal_(w, nonlinearity='relu')
lecun = lambda w: torch.nn.init.normal_(w, std=(1 / 256) ** 0.5)
print(depth_rms(he), depth_rms(lecun))  # 0.8 0.035
```

**Gotchas & Edge Cases:**

- **Variance 1/fan_in under ReLU decays by $2^{-n/2}$:** the example shows He holding RMS near 1 over 10 ReLU layers while a $\text{variance-}1/n_{\mathrm{in}}$ init (LeCun, ignoring the ReLU factor 2) decays to 0.035, close to $2^{-5}$. Match the init to the activation, not the layer shape.
- **`nn.Linear` default is not He:** it uses `kaiming_uniform_(a=sqrt(5))`, i.e. $\mathcal U(\pm1/\sqrt{n_{\mathrm{in}}})$ with variance $1/(3n_{\mathrm{in}})$, three times smaller than LeCun and six times smaller than He. A deep ReLU stack on defaults shrinks signals about $6^{-n/2}$ unless normalisation or residuals rescale them.
- **`fan_in` vs `fan_out` axes:** weight shape is `[out, in]`, so `fan_in = weight.size(1)`; conv weights `[C_out, C_in, kH, kW]` give `fan_in = C_in*kH*kW` (27 for a 3-to-8 channel 3x3 conv, 72 for `fan_out`). `kaiming_normal_(mode='fan_in')` preserves forward variance and `mode='fan_out'` preserves backward variance; they differ whenever the layer is not square.
- **Default `nonlinearity` is `'leaky_relu'` with `a=0`:** gain $\sqrt2$, identical to ReLU, but GELU, SiLU and tanh are not covered by `calculate_gain` the same way (tanh gain $5/3$); for GELU/SwiGLU nets people use $\mathcal N(0,0.02)$ or muP rather than a closed-form gain.
- **`trunc_normal_` shrinks the std:** `trunc_normal_(std=1, a=-2, b=2)` has empirical std about 0.88, not 1, because tails are removed; set `std` slightly higher or accept the lower scale.
- **Transformer conventions:** GPT-2 style uses $\mathcal N(0,0.02)$ for all weights, scales residual output projections by $1/\sqrt{2L}$ and zero-initialises biases and sometimes the final projection; `nn.Embedding` defaults to $\mathcal N(0,1)$, much larger than the Linear weights it feeds, which is why tied embedding/LM-head weights need an explicit init.
- **Normalisation layers change the story:** BatchNorm/LayerNorm gains start at 1 and make the output scale-invariant to the incoming weight scale, so the init mainly sets the *effective* learning rate; zero-init of the last BN gain in each residual block is a known trick.
- **Biases and symmetry:** zero biases are fine, but constant (e.g. all-zero) weights give identical neurons that receive identical gradients forever; random weights are mandatory, and orthogonal init is common for recurrent matrices.
- **Distributed identity:** every DDP rank must start from the same weights (`DistributedDataParallel` broadcasts rank 0 at wrap time) and meta-device or `to_empty` construction re-runs init only if you call `reset_parameters()` or your own init pass.

**See:** [Vanishing and Exploding Gradients](#vanishing-and-exploding-gradients) · [Activation Functions](nn_basics.md#activation-functions) · [Perceptron and MLP](nn_basics.md#perceptron-and-mlp) · [Batch Normalization](regularization_norm.md#batch-normalization) · [Expectation, Variance, and Covariance](../00_math/probability_stats.md#expectation-variance-and-covariance) · [Residual Stream and Layer Scaling](../03_transformers/transformer_block.md#residual-stream-and-layer-scaling) · **Learn more:** [torch.nn.init](https://docs.pytorch.org/docs/stable/nn.init.html) · [CS231n initialization](https://cs231n.github.io/neural-networks-2/)

---

### Vanishing and Exploding Gradients

**What:** Backpropagation multiplies one Jacobian per layer (or per time step), so the gradient reaching early layers scales like a product of $L$ factors. If the typical factor is below 1 the gradient vanishes exponentially, and above 1 it explodes.

**Why/When:** Deep sigmoid/tanh MLPs, long RNNs, post-norm transformers at depth; diagnoses "early layers do not learn" and sudden NaN losses.

**Key eq:**

$$\frac{\partial \mathcal L}{\partial h_1}=J_2^\top J_3^\top\cdots J_L^\top \frac{\partial \mathcal L}{\partial h_L},\qquad \Vert\cdot\Vert\lesssim\prod_\ell\Vert J_\ell\Vert,\qquad \sigma'(z)\le\tfrac14\ \text{(sigmoid)}$$

**Example:**

```python
import torch
def chain_grad(w, n=50):
    x = torch.tensor(1.0, requires_grad=True); y = x
    for _ in range(n): y = w * y
    y.backward(); return x.grad.item()
print([f"{chain_grad(w):.3e}" for w in (0.9, 1.0, 1.1)])  # ['5.154e-03', '1.000e+00', '1.174e+02']
x = torch.zeros(1, requires_grad=True); y = x
for _ in range(10): y = torch.sigmoid(y)
y.backward()
print(f"{x.grad.item():.3e}", f"{0.25 ** 10:.3e}")  # 3.875e-07 9.537e-07
```

**Gotchas & Edge Cases:**

- **Exponential in depth:** a per-layer gain of 0.9 or 1.1 over 50 layers is already a factor $5\times10^{-3}$ or $117$ (first line above), so "slightly off" scales matter more than the layer type. The gradient is $w^{50}$ exactly in this scalar chain.
- **Sigmoid caps at 1/4:** ten stacked sigmoids give at most $0.25^{10}\approx9.5\times10^{-7}$ and here $3.9\times10^{-7}$, which is why sigmoid/tanh deep nets stalled before ReLU, careful init, normalisation and residuals. Tanh peaks at 1 only near 0 and saturates for large inputs.
- **ReLU is not immune:** its derivative is exactly 0 for negative inputs, so dead units pass no gradient; the Jacobian product can also blow up if weights are large. Leaky ReLU/GELU soften dead-unit failures but not exploding products.
- **RNN version is a power of the recurrent matrix:** gradients through time scale like $W_{hh}^{ t}$ (the $t$-th power), governed by the spectral radius (above 1 explodes, below 1 vanishes, sigmoid/tanh derivatives shrink it further). LSTM/GRU gates give an additive path, and clipping only helps the exploding side; see [Vanilla RNN and BPTT](rnn_lstm.md#vanilla-rnn-and-bptt) and [LSTM](rnn_lstm.md#lstm).
- **Clipping fixes explosion, not vanishing:** `clip_grad_norm_` bounds the step but cannot restore a gradient that has already underflowed; it is also not a substitute for a good init. See [Gradient Clipping and Mixed Precision](optimizers.md#gradient-clipping-and-mixed-precision).
- **Underflow is not vanishing:** FP16 flushes gradients below about $6\times10^{-8}$ to zero while FP32 would still carry a tiny but useful signal, so mixed-precision "vanishing" is often fixed by loss scaling rather than architecture.
- **Diagnose per layer:** log `p.grad.norm()` grouped by depth after the first few steps; a monotone decay or growth of several orders of magnitude from last to first layer is the signature. A flat profile with a global loss plateau is a different problem (LR, data, saddle).
- **Attention saturation:** softmax with very large logits has Jacobian near zero for non-argmax entries, which stalls learning of those queries and keys; QK-norm, logit soft-capping and $1/\sqrt{d_k}$ scaling target this. See [Attention Pathologies](../03_transformers/attention.md#attention-pathologies).
- **Normalisation does not guarantee depth stability:** post-norm transformers still need warmup and small learning rates at depth because every residual hop passes through a LayerNorm Jacobian, shrinking early-layer gradients relative to output layers near init; pre-norm moves the identity path outside the norms.

**See:** [Xavier and He Initialization](#xavier-and-he-initialization) · [Residual Connections and Highway Paths](#residual-connections-and-highway-paths) · [Chain Rule and Computation Graphs](../00_math/calculus_autodiff.md#chain-rule-and-computation-graphs) · [Jacobian and Matrix Calculus](../00_math/calculus_autodiff.md#jacobian-and-matrix-calculus) · [Backpropagation in Neural Nets](nn_basics.md#backpropagation-in-neural-nets) · [Pre-Norm vs Post-Norm](../03_transformers/transformer_block.md#pre-norm-vs-post-norm) · **Learn more:** [Vanishing gradient problem](https://en.wikipedia.org/wiki/Vanishing_gradient_problem) · [d2l numerical stability](https://d2l.ai/chapter_multilayer-perceptrons/numerical-stability-and-init.html)

---

### Residual Connections and Highway Paths

**What:** A residual block computes $y=x+F(x)$ so the Jacobian is $I+\partial F/\partial x$, and the identity term gives gradients a direct path through depth. Highway networks gate the path, $y=T(x)\odot H(x)+(1-T(x))\odot x$, learning how much to transform versus carry.

**Why/When:** ResNets, transformers (the residual stream) and almost every network deeper than about 10 layers.

**Key eq:**

$$y=x+F(x),\quad \frac{\partial y}{\partial x}=I+\frac{\partial F}{\partial x},\qquad x_L=x_0+\sum_{\ell=1}^{L}F_\ell(x_{\ell-1})\qquad\text{Highway: } y=T\odot H+(1-T)\odot x$$

**Example:**

```python
import torch
def grad(res, a, n=50):
    x = torch.tensor(1.0, requires_grad=True); y = x
    for _ in range(n): y = (y + a * y) if res else (a * y)
    y.backward(); return f"{x.grad.item():.3e}"
print(grad(False, 0.5), grad(True, 0.02), grad(True, 0.5))  # 8.882e-16 2.692e+00 6.376e+08
```

**Gotchas & Edge Cases:**

- **Small residual branch keeps the gradient near 1:** a plain 50-layer chain with gain 0.5 gives $8.9\times10^{-16}$, while the residual chain with branch gain 0.02 gives $1.02^{50}\approx2.69$. The identity path is what matters, not the branch quality.
- **Residual branch with large gain explodes:** with branch gain 0.5 the product $1.5^{50}\approx6.4\times10^{8}$ explodes; the stream variance also grows linearly with depth when each branch adds unit-variance noise. Scale branch outputs by $1/\sqrt L$ or $1/\sqrt{2L}$, or zero-init the last layer in each block (Fixup, ReZero, SkipInit, LayerScale, zero-gamma in the final BN).
- **Shape mismatch needs a projection:** `x + F(x)` requires equal shapes; downsampling blocks use a $1\times1$ strided conv (or avg-pool then linear) on the shortcut, and that shortcut is itself a source of non-identity path.
- **In-place add breaks autograd:** `x += f(x)` modifies a tensor that `f` saved for backward and raises "one of the variables needed for gradient computation has been modified by an inplace operation"; write `x = x + f(x)`.
- **Ensemble-of-paths view:** an $L$-block residual net contains $2^L$ paths of mixed depth, and gradient is dominated by shorter ones; deleting a single block at test time barely hurts, unlike deleting a layer in a plain net. Stochastic depth (DropPath) turns this into a regulariser; see [Dropout and DropPath](regularization_norm.md#dropout-and-droppath).
- **Highway gate initialisation:** initialise the transform-gate bias negative (e.g. $-1$ to $-3$) so $T\approx0$ and the layer starts as a carry; a zero bias starts at 50% transform and removes the easy-gradient property. GRU/LSTM gates are the same idea in time.
- **Residual stream precision:** the stream is a running sum of many branch outputs; BF16 accumulation of small terms into a large-magnitude stream loses them, so keep the stream (or its accumulation) in FP32 for very deep models.
- **Where the norm sits matters:** pre-norm (`x + F(Norm(x))`) preserves a clean identity path and trains deep stacks stably; post-norm (`Norm(x + F(x))`) puts a normalisation on the shortcut and needs warmup. See [Pre-Norm vs Post-Norm](../03_transformers/transformer_block.md#pre-norm-vs-post-norm).
- **Residual does not fix everything:** the residual norm still grows with depth in pre-norm transformers (the final norm rescales), so representations in late layers have larger magnitude; this is why final-layer norm and depth-aware init exist.

**See:** [Vanishing and Exploding Gradients](#vanishing-and-exploding-gradients) · [Residual Stream and Layer Scaling](../03_transformers/transformer_block.md#residual-stream-and-layer-scaling) · [GRU](rnn_lstm.md#gru) · [Layer Normalization](regularization_norm.md#layer-normalization) · [Chain Rule and Computation Graphs](../00_math/calculus_autodiff.md#chain-rule-and-computation-graphs) · **Learn more:** [Residual neural network](https://en.wikipedia.org/wiki/Residual_neural_network)

---

### Batch Size, LR Scaling, and Gradient Accumulation

**What:** Larger batches give lower-variance gradients, so the learning rate can rise: SGD scales roughly linearly with batch size (with warmup), Adam-style optimizers roughly with $\sqrt B$. Gradient accumulation sums gradients over $k$ micro-batches before one optimizer step, emulating a batch $k$ times larger.

**Why/When:** Fitting a large effective batch in limited memory, and retuning the learning rate whenever data-parallel width or tokens per step changes.

**Key eq:**

$$\eta'=\eta \frac{B'}{B}\ \text{(SGD)},\quad \eta'=\eta\sqrt{\tfrac{B'}{B}}\ \text{(Adam)},\qquad \nabla\mathcal L\approx\frac1k\sum_{i=1}^{k}\nabla\mathcal L_{\mathrm{micro},i},\qquad B_{\mathrm{noise}}=\frac{\mathrm{tr} \Sigma}{\Vert G\Vert^2}$$

**Example:**

```python
import torch
w = torch.tensor(1.0, requires_grad=True); x = torch.tensor([1., 2., 3., 4.])
full = ((w * x) ** 2).mean(); g_full, = torch.autograd.grad(full, w)
g = torch.zeros(())
for mb in (x[:2], x[2:]):
    gi, = torch.autograd.grad(((w * mb) ** 2).mean() / 2, w); g += gi
print(torch.allclose(g, g_full))  # True
tok = [torch.tensor([2.0]), torch.tensor([1.0, 1.0, 1.0])]   # micro-batches with 1 and 3 valid tokens
print(sum(t.mean() for t in tok).item() / 2)  # 1.5
print(torch.cat(tok).mean().item())  # 1.25
```

**Gotchas & Edge Cases:**

- **Divide the loss by $k$:** `.backward()` sums gradients, so accumulate `loss / accum_steps` (first line above); forgetting this scales the effective learning rate by $k$ and, with Adam, is partly hidden by normalisation, which makes the bug survive for days.
- **Unequal micro-batches need token weighting:** averaging per-micro-batch means (1.5) differs from the global token mean (1.25) when valid-token counts differ, e.g. padded sequences or `ignore_index` labels. Sum losses and divide by the global valid-token count.
- **Linear scaling needs warmup and has a ceiling:** the linear rule (Goyal et al.) holds up to roughly the critical batch size $B_{\mathrm{noise}}$; beyond it extra batch yields diminishing returns and the optimal learning rate saturates. The sqrt rule for Adam is a heuristic, so validate with a short sweep.
- **Count steps, tokens and samples consistently:** effective batch in tokens is `micro_batch * seq_len * accum_steps * world_size`; the LR schedule and warmup should be defined in optimizer steps (see [Learning Rate Warmup and Schedules](optimizers.md#learning-rate-warmup-and-schedules)), and weight-decay timescale in steps scales with $1/(\eta\lambda_{\mathrm{wd}})$.
- **BatchNorm sees the micro-batch:** statistics are computed per micro-batch (and per device), not over the accumulated batch, so accumulation is not equivalent for BN models; use GroupNorm/LayerNorm or `SyncBatchNorm`. See [Batch Normalization](regularization_norm.md#batch-normalization).
- **DDP communicates every backward:** use `model.no_sync()` for the first $k-1$ micro-batches (or FSDP's equivalent) to avoid redundant all-reduces; otherwise correctness is fine but throughput drops.
- **Dropout and randomness differ:** accumulated micro-batches draw different dropout masks than one large batch would, so equivalence is statistical, not bitwise; shuffling order and seeds also change the result at the last digits.
- **Large-batch generalisation gap:** very large batches can converge to sharper minima and need more regularisation, longer warmup or a LARS/LAMB-style layer-wise rate; the gap often vanishes with tuned schedules, so test before assuming.
- **Gradient noise scale is measurable:** estimate $\mathrm{tr} \Sigma/\Vert G\Vert^2$ from gradient norms at two batch sizes; a small value means increasing batch adds little, a large value means you are noise-limited and can scale up.

**See:** [SGD and Momentum](optimizers.md#sgd-and-momentum) · [Adam](optimizers.md#adam) · [AdamW and Decoupled Weight Decay](optimizers.md#adamw-and-decoupled-weight-decay) · [Expectation, Variance, and Covariance](../00_math/probability_stats.md#expectation-variance-and-covariance) · [LLN, CLT, and Confidence Intervals](../00_math/probability_stats.md#lln-clt-and-confidence-intervals) · [Loss Functions in Deep Learning](nn_basics.md#loss-functions-in-deep-learning)

---

### Double Descent and Interpolation

**What:** Test error vs model capacity is not always U-shaped: it rises to a peak near the interpolation threshold, where the model first fits the training set exactly, then falls again as capacity grows because minimum-norm interpolators generalise well. The same shape appears across epochs and dataset size.

**Why/When:** Explains why heavily overparameterised deep networks and random-feature models generalise; guides capacity choice and when early stopping helps.

**Key eq:**

$$\hat\beta=X^{+}y=\arg\min\Vert\beta\Vert_2\ \ \text{s.t. }X\beta=y\ \ (p\ge n),\qquad \text{test error peaks at }p\approx n$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(0)
n, N, d = 20, 400, 100
Xall = rng.normal(size=(n + N, d)); wt = rng.normal(size=d) / d ** 0.5
y = Xall @ wt + 0.5 * rng.normal(size=n + N)
def test_mse(p):
    A = Xall[:, :p]; beta = np.linalg.pinv(A[:n]) @ y[:n]
    return round(float(np.mean((A[n:] @ beta - y[n:]) ** 2)), 2)
print([(p, test_mse(p)) for p in (5, 10, 20, 40, 100)])  # [(5, 1.36), (10, 2.57), (20, 84.41), (40, 1.63), (100, 1.16)]
```

**Gotchas & Edge Cases:**

- **Peak sits at $p\approx n$:** the 20-sample fit with 20 features has test MSE 84.4, far above both the 10-feature (2.57) and the 100-feature (1.16) fits, because the design matrix is near-singular and noise is amplified by tiny singular values. Adding data moves the peak right (sample-wise double descent).
- **Needs noise to be dramatic:** label noise (here $\sigma=0.5$) inflates the peak; noise-free targets give a much smaller bump. The effect is a variance spike, consistent with the classical bias-variance decomposition rather than a violation of it; see [Bias-Variance Tradeoff](../00_math/probability_stats.md#bias-variance-tradeoff) and [Bias-Variance and Model Complexity](../01_classic_ml/ml_fundamentals.md#bias-variance-and-model-complexity).
- **Interpolation is min-norm, not arbitrary:** past the threshold `pinv`/`lstsq` select the minimum $\ell_2$-norm solution, which acts as implicit regularisation; fitting the same data with SGD from small init reaches a similar solution, which is an implicit bias of gradient descent. See [Linear Systems, Least Squares, and Pseudoinverse](../00_math/linear_algebra.md#linear-systems-least-squares-and-pseudoinverse).
- **Ridge removes the peak:** an explicit penalty $\lambda>0$ (optimally tuned) smooths the curve to be monotone or U-shaped; a tiny $\lambda$ behaves like the min-norm limit. See [Ridge Regression](../01_classic_ml/linear_models.md#ridge-regression).
- **Epoch-wise double descent:** deep nets with label noise can show test error rising then falling during training as the model first fits clean then noisy labels; early stopping at the first minimum avoids the second descent but also forgoes it, so do not read it as a universal rule.
- **The peak location is not simply parameter count:** it depends on the effective complexity (features, data augmentation, regularisation, training time), so a deep net's peak is not at $p=n$ parameters; in practice augmentation and weight decay move or flatten it.
- **Numerical conditioning:** near $p=n$ the condition number explodes and float32 `pinv` is noisy; use float64 (as NumPy does here), an explicit `rcond`, or `torch.linalg.lstsq(driver='gelsd')` for the SVD-based minimum-norm solution.
- **Do not confuse with train/val gap:** classical overfitting (val error rising) can be followed by recovery with more capacity; monitoring only "bigger model overfits more" misses the second descent, and conversely "bigger is always better" ignores the peak when data are scarce and noisy.
- **Test-set reuse:** selecting a model by the lowest test error across many capacities reintroduces leakage; use a validation set. See [Overfitting, Underfitting, and Capacity](../01_classic_ml/ml_fundamentals.md#overfitting-underfitting-and-capacity).

**See:** [Bias-Variance and Model Complexity](../01_classic_ml/ml_fundamentals.md#bias-variance-and-model-complexity) · [Regularization and L1 vs L2](../01_classic_ml/ml_fundamentals.md#regularization-and-l1-vs-l2) · [Universal Approximation and Depth](nn_basics.md#universal-approximation-and-depth) · [Data Augmentation and Early Stopping](regularization_norm.md#data-augmentation-and-early-stopping) · [SVD and Low-Rank Approximation](../00_math/linear_algebra.md#svd-and-low-rank-approximation) · **Learn more:** [Double descent](https://en.wikipedia.org/wiki/Double_descent)

---

### Grokking and Loss Landscape Geometry

**What:** Grokking is delayed generalisation: a small network on an algorithmic dataset memorises the training set quickly, then after many more steps test accuracy jumps as a compact generalising solution forms, often helped by weight decay. Loss-landscape geometry (sharpness, flat basins, connected minima) is the lens used to compare such solutions.

**Why/When:** Explains late generalisation under long training and why "train loss is flat" is not "learning has stopped"; sharpness and mode-connectivity ideas drive SAM, model merging and weight averaging.

**Key eq:**

$$\lambda_{\max}\big(\nabla^2\mathcal L(\theta)\big)\ \ (\text{sharpness}),\qquad \text{edge of stability: }\ \lambda_{\max}\approx\frac{2}{\eta}\ \ \text{(full-batch GD)}$$

**Example:**

```python
import torch
def sharp(w1, w2):
    L = lambda a, b: (a * b - 1.0) ** 2                        # f(x) = w2 * w1 * x, x = 1, target 1
    H = torch.autograd.functional.hessian(L, (torch.tensor(w1), torch.tensor(w2)))
    M = torch.tensor([[H[0][0], H[0][1]], [H[1][0], H[1][1]]]).reshape(2, 2)
    return round(torch.linalg.eigvalsh(M)[-1].item(), 2)
print(sharp(1.0, 1.0), sharp(10.0, 0.1))  # 4.0 200.02
```

**Gotchas & Edge Cases:**

- **Sharpness is not reparameterisation-invariant:** both points above compute exactly the same function ($w_1w_2=1$, zero loss) yet have $\lambda_{\max}$ of 4 and 200; rescaling weights across a ReLU or LayerNorm boundary changes Hessian eigenvalues, so "flat minima generalise" needs scale-normalised measures (e.g. adaptive sharpness) or filter normalisation in plots.
- **Weight decay drives the transition:** in the original modular-arithmetic setting, removing weight decay can delay or prevent grokking, and the generalising circuit has smaller weight norm than the memorising one; training loss alone shows nothing happening while a progress measure (weight norm, Fourier features) moves.
- **Dataset size and fraction matter:** grokking is strongest with small training fractions and algorithmic data; with more data the gap shrinks to ordinary generalisation, and with too little data the model never generalises. It is an artefact-prone phenomenon that depends on init scale, optimizer and the learning-rate schedule.
- **Do not stop early on a plateau:** if validation accuracy sits at chance while training accuracy is 100%, continuing for 10x to 100x more steps may change the outcome; conversely do not assume every long plateau ends in a jump.
- **Edge of stability:** under full-batch GD with step $\eta$, sharpness rises until about $2/\eta$ and then hovers, and loss decreases non-monotonically; with Adam the analogue is a preconditioned sharpness. Learning-rate decay lets sharpness rise again.
- **Mode connectivity:** two independently trained networks are usually not connected by a straight line without a loss barrier, but often are by a curved path or after permuting hidden units; averaging weights (SWA, model soups, merging) works only inside a shared basin, e.g. fine-tunes of the same pretrained model.
- **Estimating $\lambda_{\max}$:** use power iteration with Hessian-vector products (`torch.autograd.grad` twice) rather than materialising the Hessian; values depend on batch, dtype and train/eval mode (dropout off for a stable estimate).
- **Plots can mislead:** 1D/2D loss-surface slices through random directions look smoother or flatter than the true landscape; normalise each direction to the weight norm and avoid conclusions from a single plot.
- **Memorisation versus generalisation circuits:** models can implement both and weight decay selects the cheaper one; this relates to superposition and to double descent as an implicit-norm story, but there is no single accepted theory.

**See:** [Double Descent and Interpolation](#double-descent-and-interpolation) · [Hessian, Curvature, and Saddle Points](../00_math/calculus_autodiff.md#hessian-curvature-and-saddle-points) · [Eigenvalues and Eigendecomposition](../00_math/linear_algebra.md#eigenvalues-and-eigendecomposition) · [AdamW and Decoupled Weight Decay](optimizers.md#adamw-and-decoupled-weight-decay) · [Data Augmentation and Early Stopping](regularization_norm.md#data-augmentation-and-early-stopping) · **Learn more:** [CS231n data, init and loss](https://cs231n.github.io/neural-networks-2/)
