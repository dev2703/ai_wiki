# Calculus and Autodiff
> Scope: derivatives, Jacobians, backprop, curvature, convexity, constrained optimisation and log-space numerics behind training and RL · **Related:** [README.md](README.md) · [linear_algebra.md](linear_algebra.md) · [probability_stats.md](probability_stats.md) · [information_theory.md](information_theory.md) · **Source:** HG Appendix A + broader math

### Derivatives and Gradients

**What:** The derivative $f'(x)$ is the local slope of a scalar function; for $f:\mathbb{R}^n\to\mathbb{R}$ the gradient $\nabla f$ stacks the partial derivatives and points in the direction of steepest ascent. It has the same shape as $x$, and gradient descent steps along $-\nabla f$.

**Why/When:** Every training step computes $\nabla_\theta L$; learning rate $\eta$ scales the update $\theta\leftarrow\theta-\eta\nabla_\theta L$.

**Key eq:** $\nabla f=\left(\tfrac{\partial f}{\partial x_1},\dots,\tfrac{\partial f}{\partial x_n}\right)$ · $f(x+h)\approx f(x)+\nabla f(x)^\top h$ · $\theta\leftarrow\theta-\eta\nabla_\theta L$

**Example:**

```python
import math, torch
f = lambda x, y: x*x + 3*x*y                 # grad = (2x + 3y, 3x) -> (8, 3) at (1, 2)
x = torch.tensor(1., requires_grad=True); y = torch.tensor(2., requires_grad=True)
f(x, y).backward(); print(x.grad.item(), y.grad.item())          # 8.0 3.0
for h in (1e-1, 1e-5, 1e-8, 1e-12):          # finite-difference error for d/dx sin(x) at x = 1
    fwd = (math.sin(1 + h) - math.sin(1)) / h
    ctr = (math.sin(1 + h) - math.sin(1 - h)) / (2 * h)
    print(h, f"{fwd - math.cos(1):.1e}", f"{ctr - math.cos(1):.1e}")
# 0.1 -4.3e-02 -9.0e-04 | 1e-05 -4.2e-06 -1.1e-11 | 1e-08 -1.4e-08 -3.0e-09 | 1e-12 4.3e-05 -1.2e-05
```

**Gotchas & Edge Cases:**

- **Finite-difference step size:** truncation error shrinks with $h$ but round-off grows like $\varepsilon/h$. Central differences are best near $h\approx\varepsilon^{1/3}\approx6\times10^{-6}$ (error $10^{-11}$ above); at $h=10^{-12}$ cancellation dominates and the error rises to $10^{-5}$. Forward differences are most accurate near $\sqrt{\varepsilon}\approx10^{-8}$.
- **Gradient is a column of the input's shape:** `x.grad.shape == x.shape` always. In math it is a covector; the Jacobian of a scalar is the transposed row (see [Jacobian and Matrix Calculus](#jacobian-and-matrix-calculus)).
- **Not invariant to reparametrisation:** $-\nabla f$ is steepest descent only under the Euclidean metric; rescaling a parameter changes it (Adam's per-coordinate scaling and natural gradients change the metric). See [Fisher Information](information_theory.md#fisher-information).
- **Kinks and subgradients:** `relu` at 0 returns gradient 0 (not 0.5, not 1), `abs` at 0 returns 0, `sqrt` at 0 returns `inf`, and `torch.max` over ties splits the gradient evenly (`[0.5, 0.5]` for `[1., 1.]`). `clamp(x, max=1.)` at exactly 1 passes gradient 1.
- **Zero gradient from non-differentiable ops:** `round`, `argmax`, `floor` and comparisons have gradient 0 almost everywhere (`torch.round([0.5, 2.]).backward()` gives `[0., 0.]`); the straight-through estimator or the [Log-Derivative Trick](#log-derivative-trick) replaces them.
- **Loss reduction scales the gradient:** `sum` vs `mean` changes $\nabla L$ by the batch size $N$; with `sum`, learning-rate tuning transfers badly across batch sizes. Gradient accumulation must divide the loss by the number of micro-batches.
- **$\nabla f=0$ is not a minimum:** it also marks maxima and saddle points (see [Hessian, Curvature, and Saddle Points](#hessian-curvature-and-saddle-points)); conversely a minimiser of a non-smooth loss may have no gradient at all.
- **Clipping variants:** norm clipping rescales the whole vector and preserves direction; value clipping clamps coordinates and changes direction. A NaN gradient norm is the first symptom of overflow.
- **`.grad` hygiene:** `.grad` exists only on leaf tensors with `requires_grad=True` and accumulates across `backward()` calls; non-leaf tensors need `retain_grad()`.

**See:** [Directional Derivatives](#directional-derivatives) · [Jacobian and Matrix Calculus](#jacobian-and-matrix-calculus) · [Chain Rule and Computation Graphs](#chain-rule-and-computation-graphs) · [Vectors and Norms](linear_algebra.md#vectors-and-norms) · [Bias-Variance Tradeoff](probability_stats.md#bias-variance-tradeoff) · **Learn more:** [3Blue1Brown: Essence of Calculus](https://www.3blue1brown.com/?topic=calculus) · [PyTorch autograd notes](https://docs.pytorch.org/docs/stable/notes/autograd.html) · [Catastrophic cancellation (Wikipedia)](https://en.wikipedia.org/wiki/Catastrophic_cancellation)

---

### Directional Derivatives

**What:** The directional derivative $D_uf(x)$ is the rate of change of $f$ along a unit direction $u$. For a differentiable $f$ it equals $\nabla f\cdot u$, is largest along $\nabla f$ with value $\Vert\nabla f\Vert$, and is zero along level sets.

**Why/When:** Line searches, sharpness measurements, Hessian-vector products and forward-mode autodiff (JVP) all evaluate derivatives along a chosen direction.

**Key eq:** $D_uf(x)=\nabla f(x)^\top u$ · $\max_{\Vert u\Vert=1}D_uf=\Vert\nabla f\Vert$ · $\mathrm{JVP}=J(x)\,v$

**Example:**

```python
import numpy as np, torch
from torch.func import jvp
f = lambda p: p[0]**2 + 3*p[0]*p[1]                  # grad (8, 3) at (1, 2)
g = np.array([8., 3.]); u = np.array([3., 4.]) / 5   # unit direction
print(g @ u, np.linalg.norm(g).round(3))             # 7.2 8.544 (max possible rate = |grad|)
print(g @ np.array([3., 4.]))                        # 36.0   (5x too big: direction not unit)
p = torch.tensor([1., 2.])
print(round(jvp(f, (p,), (torch.tensor([.6, .8]),))[1].item(), 4))   # 7.2 (one forward-mode pass)
```

**Gotchas & Edge Cases:**

- **Direction must be unit length:** with $v=(3,4)$ the product is $36.0=5\times7.2$; $D_vf$ scales linearly with $\Vert v\Vert$ (JVP uses un-normalised tangents on purpose).
- **$\nabla f\cdot u$ needs differentiability:** directional derivatives can exist in every direction without $f$ being differentiable (they are then not linear in $u$). For $f(x)=\lvert x\rvert$ at 0, $D_uf=\lvert u\rvert$, which is not $f'\cdot u$.
- **One-sided at kinks:** ReLU nets have different left and right directional derivatives at kinks; autograd picks one convention (0 for relu), so finite-difference checks can disagree exactly at kinks.
- **Steepest direction depends on the norm:** under $\ell_2$ it is $-\nabla f$; under $\ell_\infty$ it is $-\mathrm{sign}(\nabla f)$ (signSGD, Adam-like behaviour); under the spectral norm for matrices it is the orthogonalised gradient $UV^\top$ (Muon). See [SVD and Low-Rank Approximation](linear_algebra.md#svd-and-low-rank-approximation).
- **Second directional derivative is curvature:** $u^\top H u$ is the curvature along $u$; it is bounded by $\lambda_{\min}$ and $\lambda_{\max}$ of the Hessian (see [Hessian, Curvature, and Saddle Points](#hessian-curvature-and-saddle-points)).
- **Orthogonal to level sets:** moving along a level set gives $D_uf=0$; a line search along a non-descent direction ($\nabla f\cdot u>0$) increases the loss for small steps.
- **JVP cost:** a Jacobian-vector product costs about one forward pass and no stored activations, which is why forward-mode suits few-input, many-output maps (see [Forward vs Reverse-Mode Autodiff](#forward-vs-reverse-mode-autodiff)).
- **Tangent vs gradient:** $u$ lives in the input space (a tangent vector), $\nabla f$ is a covector identified with a vector only through the inner product; mixing them under non-identity metrics is a classic bug.

**See:** [Derivatives and Gradients](#derivatives-and-gradients) · [Forward vs Reverse-Mode Autodiff](#forward-vs-reverse-mode-autodiff) · [Dot Product and Cosine Similarity](linear_algebra.md#dot-product-and-cosine-similarity) · [Eigenvalues and Eigendecomposition](linear_algebra.md#eigenvalues-and-eigendecomposition) · **Learn more:** [3Blue1Brown: Essence of Calculus](https://www.3blue1brown.com/?topic=calculus) · [JAX automatic differentiation](https://docs.jax.dev/en/latest/automatic-differentiation.html)

---

### Jacobian and Matrix Calculus

**What:** For $f:\mathbb{R}^n\to\mathbb{R}^m$, the Jacobian $J\in\mathbb{R}^{m\times n}$ holds $J_{ij}=\partial f_i/\partial x_j$ and is the best local linear approximation of $f$. Matrix calculus collects closed-form gradients such as $\nabla_x(a^\top x)=a$ so layer derivatives can be written without index sums.

**Why/When:** Backprop multiplies Jacobians layer by layer; softmax, normalisation and attention backward passes use these identities; flows need $\log\lvert\det J\rvert$.

**Key eq:** $J_{ij}=\tfrac{\partial f_i}{\partial x_j}$ · $\nabla_x(x^\top Ax)=(A+A^\top)x$ · $\tfrac{\partial\,\mathrm{softmax}(z)}{\partial z}=\mathrm{diag}(p)-pp^\top$ · $\tfrac{\partial L}{\partial W}=\delta\,x^\top$ for $y=Wx$

**Example:**

```python
import torch
from torch.autograd.functional import jacobian
W = torch.tensor([[1., 2, 3], [4, 5, 6]]); x = torch.tensor([1., .5, -1])
print(jacobian(lambda x: W @ x, x).shape)                       # torch.Size([2, 3])  [m, n]
z = torch.tensor([1., 2, 3]); p = torch.softmax(z, 0)
J = jacobian(lambda z: torch.softmax(z, 0), z)
print(p)                                                        # tensor([0.0900, 0.2447, 0.6652])
print(torch.allclose(J, torch.diag(p) - torch.outer(p, p)))     # True
print(J.sum(1).abs().max() < 1e-6, torch.linalg.matrix_rank(J)) # tensor(True) tensor(2)  singular
```

**Gotchas & Edge Cases:**

- **Layout convention:** numerator layout gives $J\in\mathbb{R}^{m\times n}$ (what `torch.autograd.functional.jacobian` returns, shape `out + in`), denominator layout gives its transpose; textbooks mix them, so transposes in a derived $\nabla_W L$ are the #1 source of sign and shape bugs. The gradient of a scalar has the shape of $x$.
- **$x^\top Ax$ is not $2Ax$:** the gradient is $(A+A^\top)x$; with `A = [[1, 2], [3, 4]]`, $x=(1,2)$ it is $(12,21)$, not $2Ax=(10,22)$. The shortcut holds only for symmetric $A$.
- **Softmax Jacobian is singular:** rows sum to 0 (probabilities sum to 1), rank $n-1$ (2 for $n=3$), so shifting all logits by a constant has no effect and the matrix is symmetric $\mathrm{diag}(p)-pp^\top$. For cross-entropy the composed gradient simplifies to $p-y$, so never materialise it. See [Softmax and Temperature](probability_stats.md#softmax-and-temperature).
- **Never build big Jacobians:** a $4096\to4096$ layer has $16.8$M entries (about 67 MB in float32) per token. Use Jacobian-vector products (JVP) and vector-Jacobian products (VJP) instead (see [Forward vs Reverse-Mode Autodiff](#forward-vs-reverse-mode-autodiff)).
- **Element-wise ops have diagonal Jacobians:** ReLU, GELU, `tanh` and scaling reduce backward to an element-wise product $\delta\odot f'(z)$; writing it as a full matmul is wasted compute.
- **Vec trick depends on memory order:** $\mathrm{vec}(AXB)=(B^\top\otimes A)\,\mathrm{vec}(X)$ for **column-major** vec; with NumPy's row-major `flatten()` the matrix is $A\otimes B^\top$ (both checked numerically). Mixing them gives a plausible but wrong Kronecker factor.
- **Linear-layer gradient shapes:** for `y = x @ W.T` with `W: [out, in]`, `W.grad = delta.T @ x` has shape `[out, in]`; batch and sequence axes are summed, and a missing sum or `mean` over the wrong axis rescales the update.
- **Change of variables:** densities transform with $\lvert\det J\rvert$, so $\log p_Y(y)=\log p_X(x)-\log\lvert\det J\rvert$; compute with `slogdet` or structure (triangular, coupling layers). See [Trace, Determinant, and Invertibility](linear_algebra.md#trace-determinant-and-invertibility).
- **Per-sample Jacobians:** Jacobians with a batch axis are block-diagonal if samples are independent; `jacobian` over a batch wastes $B\times$ compute, and BatchNorm breaks the independence.

**See:** [Chain Rule and Computation Graphs](#chain-rule-and-computation-graphs) · [Forward vs Reverse-Mode Autodiff](#forward-vs-reverse-mode-autodiff) · [Matrix Multiplication and Transpose](linear_algebra.md#matrix-multiplication-and-transpose) · [PMF, PDF, and CDF](probability_stats.md#pmf-pdf-and-cdf) · [Cross-Entropy](information_theory.md#cross-entropy) · **Learn more:** [The Matrix Calculus You Need For Deep Learning](https://explained.ai/matrix-calculus/) · [Matrix calculus (Wikipedia)](https://en.wikipedia.org/wiki/Matrix_calculus) · [The Matrix Cookbook](https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf)

---

### Chain Rule and Computation Graphs

**What:** The chain rule differentiates compositions: $\tfrac{d}{dx}f(g(x))=f'(g(x))\,g'(x)$. A computation graph records each primitive op, and backpropagation sweeps it in reverse, multiplying local derivatives and summing contributions over every path (fan-out) into each node.

**Why/When:** Backprop through any network, attention block or loss is the chain rule applied to a recorded graph; vanishing and exploding gradients are products of many local factors.

**Key eq:** $\tfrac{\partial L}{\partial x}=\tfrac{\partial L}{\partial y}\tfrac{\partial y}{\partial x}$ · $\bar x=\sum_{y\in\mathrm{children}(x)}\bar y\,\tfrac{\partial y}{\partial x}$ · $\bar x=J^\top\bar y$

**Example:**

```python
import torch
x, t = torch.tensor(2.), 0.5; w = torch.tensor(0.5, requires_grad=True)
z = w * x; a = torch.tanh(z); L = (a - t)**2          # forward pass
print(z.item(), round(a.item(), 4), round(L.item(), 4))      # 1.0 0.7616 0.0684
dL_da, da_dz, dz_dw = 2 * (a.detach() - t), 1 - a.detach()**2, x   # local derivatives
print(round(dL_da.item(), 4), round(da_dz.item(), 4))        # 0.5232 0.42
L.backward()                                                  # reverse sweep
print(round((dL_da * da_dz * dz_dw).item(), 4), round(w.grad.item(), 4))   # 0.4395 0.4395
```

**Gotchas & Edge Cases:**

- **Fan-out sums:** a tensor used twice receives the sum of both gradients: for $y=x^2+x$ at $x=3$, $dy/dx=2x+1=7$ (autograd returns 7.0). Re-using a layer (weight tying, recurrent weights) accumulates gradients from every use.
- **Vanishing and exploding products:** sigmoid has $\sigma'\le0.25$, so ten layers multiply the gradient by at most $0.25^{10}\approx9.5\times10^{-7}$; a factor of 0.9 per layer over 100 layers is $2.7\times10^{-5}$. Residual connections $y=x+f(x)$ give the Jacobian $I+J_f$, keeping an identity path.
- **`backward()` twice fails:** freed buffers raise "Trying to backward through the graph a second time"; `retain_graph=True` keeps them (and a second call then **accumulates** into `.grad`: $d(e^q)/dq$ at $q=1$ gives $5.4366=2e$ after two calls).
- **In-place edits break saved tensors:** `exp_()` on the output of `exp` raises "modified by an inplace operation" because backward needs the original output; the same applies to `relu_`, `x += y` on needed inputs and slice assignments. Out-of-place is the safe default.
- **`detach` vs `no_grad`:** `.detach()` cuts one tensor out of the graph (shares storage), `torch.no_grad()` stops recording in a block. Target networks and stop-gradient terms (RL value targets, EMA teachers) need `detach`.
- **Non-leaf and non-scalar:** `.grad` of a non-leaf is `None` (with a warning) unless `retain_grad()`; calling `backward()` on a non-scalar raises "grad can be implicitly created only for scalar outputs" and needs a `gradient=` argument.
- **`torch.where` leaks NaN gradients:** `torch.where(r > 0, torch.log(r), 0)` at `r = [0., 1.]` still gives grad `[nan, 1.]`; clamp the input first. See [Log-Space Arithmetic and Log-Sum-Exp](#log-space-arithmetic-and-log-sum-exp).
- **Only the executed path is differentiated:** Python control flow is recorded per run, so branches not taken have no gradient and data-dependent shapes can silently change the graph between steps.
- **Memory is activations:** reverse mode stores forward intermediates, so memory grows with depth and sequence; activation checkpointing recomputes them at the price of extra forward passes. Accumulating `total += loss` instead of `loss.item()` keeps every graph alive.

**See:** [Forward vs Reverse-Mode Autodiff](#forward-vs-reverse-mode-autodiff) · [Jacobian and Matrix Calculus](#jacobian-and-matrix-calculus) · [Derivatives and Gradients](#derivatives-and-gradients) · [Backpropagation in Neural Nets](../02_deep_learning/nn_basics.md#backpropagation-in-neural-nets) · [Matrix Multiplication and Transpose](linear_algebra.md#matrix-multiplication-and-transpose) · [Cross-Entropy](information_theory.md#cross-entropy) · **Learn more:** [CS231n backprop notes](https://cs231n.github.io/optimization-2/) · [PyTorch autograd notes](https://docs.pytorch.org/docs/stable/notes/autograd.html) · [Automatic differentiation (Wikipedia)](https://en.wikipedia.org/wiki/Automatic_differentiation)

---

### Forward vs Reverse-Mode Autodiff

**What:** Forward mode propagates a tangent vector and computes a Jacobian-vector product $Jv$, giving one Jacobian column per pass. Reverse mode propagates a cotangent backward and computes a vector-Jacobian product $u^\top J$, giving one row per pass. Both are exact, unlike numerical differentiation.

**Why/When:** A scalar loss with millions of parameters ($m=1$, $n$ large) needs one reverse pass for the full gradient, which is why backprop is reverse mode; forward mode and forward-over-reverse suit Hessian-vector products and few-input maps.

**Key eq:** $\mathrm{JVP}:\ v\mapsto Jv$ ($n$ passes for $J$) · $\mathrm{VJP}:\ u\mapsto u^\top J$ ($m$ passes for $J$) · $Hv=\nabla_x(\nabla f(x)^\top v)$

**Example:**

```python
import torch
from torch.func import jvp, vjp, jacfwd, jacrev
f = lambda x: torch.stack([x[0] * x[1], x[1] + x[2]])      # R^3 -> R^2
x = torch.tensor([2., 3., 5.])                              # J = [[x1, x0, 0], [0, 1, 1]]
print(jvp(f, (x,), (torch.tensor([1., 0, 0]),))[1])         # tensor([3., 0.])  column 0, 1 forward pass
print(vjp(f, x)[1](torch.tensor([1., 0]))[0])               # tensor([3., 2., 0.])  row 0, 1 backward pass
print(torch.equal(jacfwd(f)(x), jacrev(f)(x)))              # True  (3 JVPs vs 2 VJPs)
```

**Gotchas & Edge Cases:**

- **Choose by shape:** forward costs $\propto n$ passes, reverse $\propto m$; for a scalar loss reverse mode costs a small constant multiple of one forward pass regardless of $n$ (the "cheap gradient" principle), while forward mode would need $n$ passes.
- **Memory trade-off:** reverse mode stores the intermediates of the forward pass (activation memory), forward mode keeps constant extra memory; checkpointing trades recomputation for memory.
- **Hessian-vector products without a Hessian:** `torch.autograd.grad(g @ v, x)` on $g=\nabla f$ with `create_graph=True` gives $Hv$ in about two backward passes; a full $n\times n$ Hessian for a 7B-parameter model is impossible ($4.9\times10^{19}$ entries).
- **Hessian via composition:** `torch.func.hessian(f)` is forward-over-reverse (`jacfwd(jacrev(f))`); for $f=\sum x_i^3$ at $(1,2)$ it returns $\mathrm{diag}(6,12)$.
- **Not numerical or symbolic:** autodiff differentiates the executed program exactly (to floating-point), so `if` branches, loops and `torch.where` are differentiated along the taken path, and ops with no registered gradient (argmax, sampling) cut it.
- **`vjp` needs a cotangent:** for non-scalar outputs `backward()` needs `gradient=u`; forgetting that $u$ weights the output rows is how users accidentally compute a sum of gradients instead of a single row.
- **API differences:** `torch.autograd.functional.jacobian` loops (use `vectorize=True`); `torch.func` transforms (`jvp`, `vjp`, `jacfwd`, `jacrev`, `vmap`) are functional and require pure functions without in-place side effects.
- **Higher-order and double backward:** `create_graph=True` keeps the graph of the gradient computation; omitting it makes `g.requires_grad` false and the second derivative silently zero or an error. Per-sample gradients use `vmap(grad(...))`.
- **Numerical vs reverse mode check:** use `torch.autograd.gradcheck` in float64 to verify custom backward functions; float32 finite differences are too noisy.

**See:** [Chain Rule and Computation Graphs](#chain-rule-and-computation-graphs) · [Directional Derivatives](#directional-derivatives) · [Hessian, Curvature, and Saddle Points](#hessian-curvature-and-saddle-points) · [Backpropagation in Neural Nets](../02_deep_learning/nn_basics.md#backpropagation-in-neural-nets) · [Rank, Span, and Null Space](linear_algebra.md#rank-span-and-null-space) · [Monte Carlo and Importance Sampling](probability_stats.md#monte-carlo-and-importance-sampling) · **Learn more:** [JAX automatic differentiation](https://docs.jax.dev/en/latest/automatic-differentiation.html) · [Automatic differentiation (Wikipedia)](https://en.wikipedia.org/wiki/Automatic_differentiation) · [PyTorch autograd notes](https://docs.pytorch.org/docs/stable/notes/autograd.html)

---

### Hessian, Curvature, and Saddle Points

**What:** The Hessian $H=\nabla^2f$ holds second partial derivatives and describes local curvature: positive definite means a bowl (local minimum), negative definite a peak, indefinite a saddle. Where $\nabla f=0$, its eigenvalue signs classify the critical point.

**Why/When:** The largest Hessian eigenvalue sets the maximum stable learning rate; its condition number sets convergence speed; Newton, natural-gradient and Gauss–Newton methods precondition with it or its approximations.

**Key eq:** $H_{ij}=\tfrac{\partial^2f}{\partial x_i\partial x_j}$ · $f(x+h)\approx f+\nabla f^\top h+\tfrac12h^\top Hh$ · GD on a quadratic is stable iff $\eta<2/\lambda_{\max}(H)$

**Example:**

```python
import torch
H = torch.autograd.functional.hessian(lambda p: p[0]**2 - p[1]**2, torch.zeros(2))
print(H.tolist())                        # [[2.0, 0.0], [0.0, -2.0]]  indefinite -> saddle at origin
for eta in (0.09, 0.11):                 # f = 10 y^2, H = 20: GD gives y <- (1 - 20 eta) y
    y, traj = 1.0, []
    for _ in range(5): y -= eta * 20 * y; traj.append(round(y, 4))
    print(eta, traj)
# 0.09 [-0.8, 0.64, -0.512, 0.4096, -0.3277]   converges (|factor| 0.8)
# 0.11 [-1.2, 1.44, -1.728, 2.0736, -2.4883]   diverges  (|factor| 1.2)
```

**Gotchas & Edge Cases:**

- **Degenerate critical points:** $x^4$, $-x^4$ and $x^3$ all have $f'(0)=0$ and $f''(0)=0$ (checked with autograd), yet they are a minimum, a maximum and an inflection point. A zero Hessian eigenvalue makes the second-derivative test inconclusive.
- **Saddles dominate in high dimension:** for random-like landscapes most critical points have both positive and negative eigenvalues, so zero gradient norm is more often a saddle or flat plateau than a local minimum; SGD noise and momentum escape them, pure Newton is attracted to them.
- **Step-size stability:** for curvature $\lambda_H$, GD multiplies the error by $(1-\eta\lambda_H)$ per step: $\eta=0.09$ gives $-0.8$ (converges) and $\eta=0.11$ gives $-1.2$ (diverges, as printed), with $2/\lambda_H=0.1$ as the threshold. In deep nets, sharpness tends to rise toward $2/\eta$ (edge of stability) rather than staying below it.
- **Conditioning:** convergence of GD on a quadratic is geometric with rate $(\kappa-1)/(\kappa+1)$ at the optimal step $\eta=2/(\lambda_{\max}+\lambda_{\min})$, $\kappa=\lambda_{\max}/\lambda_{\min}$; ill-conditioned valleys zig-zag, which momentum and Adam's per-coordinate scaling ease.
- **Symmetry:** $H$ is symmetric when $f$ is $C^2$ (mixed partials commute); autograd Hessians of non-smooth nets are symmetric up to round-off, so symmetrise before `eigh`.
- **Piecewise-linear nets:** ReLU networks have zero Hessian within a linear region (curvature comes only from the loss and kinks), so Hessian-based sharpness for them is measured on the loss, not the logits.
- **Gauss–Newton and Fisher:** $H=J^\top H_{\mathrm{out}}J+\sum_ir_i\nabla^2f_i$; dropping the second term gives the PSD Gauss–Newton matrix, which equals the model Fisher everywhere for canonical-link exponential-family losses (softmax-CE, MSE), whereas the full Hessian matches it only near a well-specified optimum (see [Fisher Information](information_theory.md#fisher-information)).
- **Newton: solve, damp, never invert:** use `solve(H + λ_damp·I, g)`; with negative eigenvalues the Newton step heads for the saddle, and damping or trust regions fix it. Hessian trace and top eigenvalue come from Hutchinson and power iteration on HVPs.
- **Scale and precision:** a Hessian is $n\times n$; use HVPs ([Forward vs Reverse-Mode Autodiff](#forward-vs-reverse-mode-autodiff)) and float32+; bf16 HVPs are too noisy to estimate eigenvalues.

**See:** [Convexity and Global Optima](#convexity-and-global-optima) · [Taylor Expansion and Lipschitz Smoothness](#taylor-expansion-and-lipschitz-smoothness) · [Grokking and Loss Landscape Geometry](../02_deep_learning/training_dynamics.md#grokking-and-loss-landscape-geometry) · [Eigenvalues and Eigendecomposition](linear_algebra.md#eigenvalues-and-eigendecomposition) · [Special Matrices](linear_algebra.md#special-matrices) · [Fisher Information](information_theory.md#fisher-information) · **Learn more:** [Hessian matrix (Wikipedia)](https://en.wikipedia.org/wiki/Hessian_matrix) · [Convex Optimization (Boyd and Vandenberghe)](https://web.stanford.edu/~boyd/cvxbook/) · [3Blue1Brown: Essence of Calculus](https://www.3blue1brown.com/?topic=calculus)

---

### Convexity and Global Optima

**What:** A function is convex if the chord between any two points lies on or above the graph: $f(tx+(1-t)y)\le tf(x)+(1-t)f(y)$ for $t\in[0,1]$. For differentiable $f$ this means $H\succeq0$ everywhere. Every local minimum of a convex function is global, and strong convexity makes it unique.

**Why/When:** Linear and logistic regression, SVMs and cross-entropy in the logits are convex, so optimisation is reliable; neural-network losses are non-convex in the weights, which is why initialisation and optimiser choice matter.

**Key eq:** $f(y)\ge f(x)+\nabla f(x)^\top(y-x)$ · $\nabla^2f\succeq0$ (convex), $\succeq\mu I$ (strongly convex) · $f(\mathbb{E}X)\le\mathbb{E}f(X)$

**Example:**

```python
f = lambda x: x**4 - 2*x**2                        # two minima at +-1
print(f(-1), f(1), f(0), (f(-1) + f(1)) / 2)        # -1 -1 0 -1.0
print(f(0) <= (f(-1) + f(1)) / 2)                   # False -> chord below graph: not convex
g = lambda x: x**2
print(g(2), (g(1) + g(3)) / 2, g(2) <= (g(1) + g(3)) / 2)   # 4 5.0 True  (convex)
```

**Gotchas & Edge Cases:**

- **Local = global only for convex:** a convex problem can still have many global minimisers (flat floor, e.g. hinge or ReLU-type losses), so "unique minimum" needs strict or strong convexity.
- **Convex in what?** Logistic regression NLL is convex in $w$, softmax cross-entropy is convex in the logits, but neither is convex in the weights of a network producing those logits. Even a two-layer **linear** net $W_2W_1$ is non-convex with a saddle at 0.
- **Composition rules:** sums, non-negative scalings, pointwise maxima and convex-of-affine compositions preserve convexity; differences, products and maxima-of-concave do not. $\Vert x\Vert$ and $\Vert x\Vert^2$ are convex; $-\Vert x\Vert$ is concave, and **maximising** a convex function is hard.
- **Non-smooth convexity:** $\lvert x\rvert$ and ReLU are convex with a subdifferential $[-1,1]$ at 0; subgradient methods converge more slowly than for smooth $f$ ($O(1/\sqrt{k})$ vs $O(1/k)$ for GD on $L$-smooth convex functions with $\eta=1/L$).
- **Log-likelihood as concave maximisation:** exponential-family log-likelihoods are concave in the natural parameters, so MLE is a convex problem; mixtures, latent-variable models and deep nets are not. See [MLE and MAP](probability_stats.md#mle-and-map).
- **Jensen is convexity:** $f(\mathbb{E}X)\le\mathbb{E}f(X)$, the basis of ELBO, KL non-negativity and the $\mathbb{E}\log\le\log\mathbb{E}$ direction used constantly; see [Jensens Inequality and Concentration Bounds](probability_stats.md#jensens-inequality-and-concentration-bounds) and [KL Divergence](information_theory.md#kl-divergence).
- **Beyond convexity:** the Polyak–Łojasiewicz condition and overparameterisation give global linear convergence without convexity; KKT conditions are sufficient only for convex problems (see [Lagrange Multipliers and KKT](#lagrange-multipliers-and-kkt)).
- **Checking convexity numerically:** a Hessian test at sampled points can prove non-convexity (one negative eigenvalue) but never convexity; the chord test above is a counterexample finder only.
- **Weight decay shifts curvature:** adding $\tfrac{\lambda_{\mathrm{wd}}}{2}\Vert\theta\Vert^2$ adds $\lambda_{\mathrm{wd}}I$ to the Hessian, raising every eigenvalue by $\lambda_{\mathrm{wd}}$; the loss becomes convex only where its most negative curvature is above $-\lambda_{\mathrm{wd}}$, so deep nets stay non-convex at typical values.

**See:** [Hessian, Curvature, and Saddle Points](#hessian-curvature-and-saddle-points) · [Lagrange Multipliers and KKT](#lagrange-multipliers-and-kkt) · [Taylor Expansion and Lipschitz Smoothness](#taylor-expansion-and-lipschitz-smoothness) · [Special Matrices](linear_algebra.md#special-matrices) · [Jensens Inequality and Concentration Bounds](probability_stats.md#jensens-inequality-and-concentration-bounds) · **Learn more:** [Convex Optimization (Boyd and Vandenberghe)](https://web.stanford.edu/~boyd/cvxbook/) · [Hessian matrix (Wikipedia)](https://en.wikipedia.org/wiki/Hessian_matrix)

---

### Taylor Expansion and Lipschitz Smoothness

**What:** Taylor's theorem approximates $f$ near $x$ by a polynomial in $h$: $f(x+h)=f+\nabla f^\top h+\tfrac12h^\top\nabla^2f\,h+O(\Vert h\Vert^3)$. A function is $L$-smooth if $\nabla f$ is $L$-Lipschitz, which gives a quadratic upper bound and the descent lemma that justifies step size $\eta\le1/L$.

**Why/When:** Gradient descent, Newton's method, PPO's first-order surrogate, trust regions and small-argument numerics ($\log(1+x)\approx x$) are Taylor arguments; Lipschitz constants bound weight changes and stability.

**Key eq:** $f(x+h)\le f(x)+\nabla f^\top h+\tfrac L2\Vert h\Vert^2$ · $f(x-\eta\nabla f)\le f(x)-\eta(1-\tfrac{L\eta}{2})\Vert\nabla f\Vert^2$ · $\Vert\nabla f(x)-\nabla f(y)\Vert\le L\Vert x-y\Vert$

**Example:**

```python
import math
h = 0.1
t2 = 1 + h + h**2 / 2                                        # 2nd-order Taylor of exp at 0
print(t2, round(math.exp(h), 5), f"{math.exp(h) - t2:.1e}")   # 1.105 1.10517 1.7e-04 (~h^3/6)
print(round(math.log(1.5), 3), round(sum((-1)**(k+1) * 1.5**k / k for k in range(1, 11)), 3))   # 0.405 -2.403 diverges, |x|>1
print(math.log(1 + 1e-17), math.log1p(1e-17))                # 0.0 1e-17
x, eta, L = 1., 0.5, 2.                                      # f(x) = x^2 has L = 2
print((x - eta * 2 * x)**2, x**2 - eta * (1 - L * eta / 2) * (2 * x)**2)   # 0.0 0.0  lemma is tight
```

**Gotchas & Edge Cases:**

- **Local validity only:** the series of $\ln(1+x)$ converges only for $\lvert x\rvert\le1$ (ten terms at $x=1.5$ give $-2.403$ vs the true $0.405$, forty terms $-1.6\times10^5$); more terms make it worse outside the radius.
- **Error orders:** the second-order Taylor error is $O(\Vert h\Vert^3)$ ($1.7\times10^{-4}\approx h^3/6$ above); a first-order approximation has error $O(\Vert h\Vert^2)$, which is why PPO clips the ratio $r=\pi_\theta/\pi_{\theta_{\mathrm{old}}}$ to stay near 1 ([TRPO and Proximal Policy Optimization](../06_rl/policy_gradients.md#trpo-and-proximal-policy-optimization)).
- **Two different Lipschitz constants:** Lipschitz in $f$ ($\lvert f(x)-f(y)\rvert\le K\Vert x-y\Vert$) bounds output change; Lipschitz in $\nabla f$ ($L$-smooth) bounds curvature and sets the step size. For twice-differentiable $f$, $L=\sup_x\Vert\nabla^2f(x)\Vert_2$.
- **Step-size rule:** descent holds for $\eta<2/L$; $\eta=1/L$ gives guaranteed decrease $\Vert\nabla f\Vert^2/(2L)$; the example is the tight case ($x=1$, $\eta=0.5$, $L=2$ lands exactly at 0). Above $2/L$ GD diverges.
- **ReLU nets are not $L$-smooth:** a kink makes the gradient discontinuous, so classic $L$-smooth rates do not apply; smooth activations (GELU, SiLU) are, but with constants that grow with width and depth.
- **Layer Lipschitz bound:** $\mathrm{Lip}(f)\le\prod_i\Vert W_i\Vert_2$ for 1-Lipschitz activations; it is loose by orders of magnitude for trained nets. Spectral normalisation and WGAN critics enforce 1-Lipschitz via $\sigma_{\max}$ (see [SVD and Low-Rank Approximation](linear_algebra.md#svd-and-low-rank-approximation)).
- **Small-argument numerics:** `log(1 + x)` and `exp(x) - 1` lose all digits near 0 (`log(1 + 1e-17)` prints `0.0`); `log1p`/`expm1` are exact. `1 - cos(x)` needs $2\sin^2(x/2)$.
- **Taylor in expectations:** $\mathbb{E}f(X)\approx f(\mu)+\tfrac12f''(\mu)\sigma^2$ (delta method) needs small variance; for heavy tails the higher terms dominate.
- **Trust regions:** TRPO-style constraints and clipped objectives bound how far the Taylor model may be trusted, linking the quadratic bound to a KL budget (see [KL Divergence](information_theory.md#kl-divergence)).

**See:** [Hessian, Curvature, and Saddle Points](#hessian-curvature-and-saddle-points) · [Convexity and Global Optima](#convexity-and-global-optima) · [Log-Space Arithmetic and Log-Sum-Exp](#log-space-arithmetic-and-log-sum-exp) · [Eigenvalues and Eigendecomposition](linear_algebra.md#eigenvalues-and-eigendecomposition) · [LLN, CLT, and Confidence Intervals](probability_stats.md#lln-clt-and-confidence-intervals) · **Learn more:** [Taylor's theorem (Wikipedia)](https://en.wikipedia.org/wiki/Taylor%27s_theorem) · [Lipschitz continuity (Wikipedia)](https://en.wikipedia.org/wiki/Lipschitz_continuity) · [Goldberg: Floating-Point Arithmetic](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html)

---

### Lagrange Multipliers and KKT

**What:** To minimise $f$ subject to $g(x)=0$, form $\mathcal{L}=f+\nu g$ and set $\nabla f=-\nu\nabla g$: the objective gradient must be normal to the constraint surface. KKT extends this to inequalities $h_i\le0$ with multipliers $\lambda_i\ge0$ and complementary slackness $\lambda_ih_i=0$.

**Why/When:** SVMs, max-entropy and softmax derivations, KL-regularised RLHF (the multiplier is the KL weight), projected optimisation and safe/constrained RL all rely on KKT.

**Key eq:** $\nabla f+\sum_i\lambda_i\nabla h_i+\sum_j\nu_j\nabla g_j=0$ · $h_i\le0,\ g_j=0,\ \lambda_i\ge0,\ \lambda_ih_i=0$ · $\tfrac{dp^{\ast}}{dc}=-\nu^{\ast}$ (for $g=c$)

**Example:**

```python
import numpy as np
# min x^2 + y^2  s.t. x + y = 1;   L = x^2 + y^2 + nu (x + y - 1)
K = np.array([[2., 0, 1], [0, 2, 1], [1, 1, 0]])   # d/dx, d/dy of L, then the constraint
print(np.linalg.solve(K, np.array([0., 0, 1])))     # [ 0.5  0.5 -1. ] -> x = y = 0.5, nu = -1
p = lambda c: c**2 / 2                              # optimal value with constraint x + y = c
print(p(1.), round((p(1.01) - p(1.)) / 0.01, 3))    # 0.5 1.005  slope ~ -nu = 1 (shadow price)
```

**Gotchas & Edge Cases:**

- **Sign conventions:** $\mathcal{L}=f+\nu g$ and $\mathcal{L}=f-\lambda g$ give opposite signs of the multiplier ($\nu=-1$ above, $\lambda=+1$ in the other form); equality multipliers have no sign restriction, inequality multipliers do ($\lambda\ge0$ for $h\le0$).
- **Multiplier is a sensitivity:** relaxing $x+y=c$ changes the optimum by $-\nu$ per unit (1.005 measured vs 1 exact); a multiplier of 0 means the constraint is inactive (complementary slackness).
- **Necessary, not sufficient:** KKT points need a constraint qualification (LICQ, Slater) to be necessary, and are sufficient only for convex problems; otherwise they include saddles and maxima. Redundant or degenerate constraints make $K$ singular.
- **KKT systems are indefinite:** the matrix $K$ is symmetric but has both positive and negative eigenvalues (a zero block on the diagonal), so Cholesky does not apply; use LU/`solve` or block elimination.
- **Primal-dual dynamics oscillate:** simultaneous gradient descent on $x$ and ascent on the multiplier circles the saddle point; use damping, augmented Lagrangians or optimistic updates. Penalty terms $\rho\Vert g\Vert^2$ approximate but never enforce the constraint exactly.
- **Closed-form RLHF policy:** $\max_\pi\mathbb{E}[r]-\beta_{\mathrm{KL}}D_{\mathrm{KL}}(\pi\Vert\pi_{\mathrm{ref}})$ has solution $\pi^{\ast}\propto\pi_{\mathrm{ref}}\exp(r/\beta_{\mathrm{KL}})$, and $\beta_{\mathrm{KL}}$ is the multiplier of the KL budget; the DPO derivation inverts this. See [KL Divergence](information_theory.md#kl-divergence) and [Direct Preference Optimization](../07_rl_for_llms/preference_optimization.md#direct-preference-optimization).
- **Max-entropy gives softmax:** maximising entropy subject to a fixed mean energy yields the Gibbs distribution $p_i\propto e^{-E_i/T}$ with the inverse temperature $1/T$ as the multiplier on the energy constraint; the simplex constraint contributes the normaliser. See [Softmax and Temperature](probability_stats.md#softmax-and-temperature) and [Shannon Entropy](information_theory.md#shannon-entropy).
- **Projection onto constraints:** for a linear equality constraint the projected-gradient step is the orthogonal projection onto the constraint's null space (see [Orthogonal Projections](linear_algebra.md#orthogonal-projections)); for $x\ge0$ it is a clamp.
- **Active-set bookkeeping:** which inequalities are active is combinatorial; solvers guess the active set, so verify $\lambda\ge0$ and primal feasibility after solving.

**See:** [Convexity and Global Optima](#convexity-and-global-optima) · [Derivatives and Gradients](#derivatives-and-gradients) · [Linear Systems, Least Squares, and Pseudoinverse](linear_algebra.md#linear-systems-least-squares-and-pseudoinverse) · [Dual Formulation and Support Vectors](../01_classic_ml/svm_kernels.md#dual-formulation-and-support-vectors) · [Shannon Entropy](information_theory.md#shannon-entropy) · [Cross-Entropy](information_theory.md#cross-entropy) · **Learn more:** [KKT conditions (Wikipedia)](https://en.wikipedia.org/wiki/Karush%E2%80%93Kuhn%E2%80%93Tucker_conditions) · [Convex Optimization (Boyd and Vandenberghe)](https://web.stanford.edu/~boyd/cvxbook/)

---

### Log-Space Arithmetic and Log-Sum-Exp

**What:** Working with log-probabilities turns products into sums and avoids underflow. Log-sum-exp computes $\log\sum_ie^{z_i}$ stably by factoring out the maximum $m$: $m+\log\sum_ie^{z_i-m}$. It is a smooth maximum, its gradient is the softmax, and $\log\mathrm{softmax}(z)=z-\mathrm{LSE}(z)$.

**Why/When:** Cross-entropy, log-softmax, sequence log-likelihoods, HMM/CTC forward algorithms and normalisers all need it; hand-written `log(sum(exp))` is a common NaN source.

**Key eq:** $\mathrm{LSE}(z)=m+\log\sum_ie^{z_i-m},\ m=\max_iz_i$ · $\nabla\mathrm{LSE}=\mathrm{softmax}(z)$ · $\max z\le\mathrm{LSE}(z)\le\max z+\log n$

**Example:**

```python
import numpy as np
z = np.array([1000., 1001, 1002])
with np.errstate(over='ignore'): print(np.log(np.sum(np.exp(z))))     # inf  (exp(1000) overflows)
m = z.max(); print((m + np.log(np.sum(np.exp(z - m)))).round(4))       # 1002.4076
zz = np.array([[0., 1, 2], [-1000, -1001, -1002]])                    # second row needs its own max
with np.errstate(all='ignore'):
    print(np.exp(zz - zz.max()).sum(1), np.exp(zz - zz.max(1, keepdims=True)).sum(1))
# [1.50321472 0.] [1.50321472 1.50321472]  global shift underflows row 2 -> log gives -inf
```

**Gotchas & Edge Cases:**

- **Float ranges:** float64 `exp` overflows above $\approx709.78$ and float32 above $\approx88.7$ (`exp(89)` is `inf`); float16 overflows at 11.1. Subtract the max before exponentiating, as in the example (1002.4076 $=1002+\log(1+e^{-1}+e^{-2})$).
- **Per-row max, not global max:** shifting by a batch-wide maximum underflows rows with much smaller logits (second row sums to 0 and `log(0)=-inf`); always reduce over the class axis only, with `keepdims=True`.
- **All $-\infty$ rows:** a fully masked row has $m=-\infty$ and $z-m=\mathrm{nan}$. `torch.logsumexp` returns `-inf` for it, but `torch.softmax` returns `nan`; guarantee at least one unmasked key or use `finfo.min`.
- **Use fused ops:** `log_softmax` stays finite where `log(softmax(z))` underflows to `-inf`; $\log\sigma(x)$ should be `F.logsigmoid` (`log(sigmoid(-200.))` is `-inf`, `logsigmoid(-200.)` is `-200`); `softplus` is $\log(1+e^x)$ (`log(1 + exp(100.))` is `inf`, `softplus(100.)` is `100.`; PyTorch reverts to the identity above `threshold=20`).
- **Probabilities vs log-probabilities:** $0.1^{1000}$ underflows to `0.0` in float64 while the log-sum is $-2302.585$; sequence likelihoods must be accumulated as sums of token log-probs, and compared in log space.
- **Mean of probabilities:** $\log\mathbb{E}[p]=\mathrm{LSE}(\log p)-\log N$ is not the mean of log-probs; importance weights and marginal likelihoods need LSE (see [Monte Carlo and Importance Sampling](probability_stats.md#monte-carlo-and-importance-sampling)).
- **Two-term case:** `logaddexp(a, b)` is the stable $\log(e^a+e^b)$; `np.logaddexp(-1000, -1001)` gives $-999.687$ whereas the naive form returns `-inf`.
- **Temperature limit:** $T\cdot\mathrm{LSE}(z/T)\to\max z$ as $T\to0$ ($[13.02,3.41,3.00,3.00]$ for $T=10,1,0.1,0.01$ on $z=(1,2,3)$), which is why LSE is a smooth max; see [Softmax and Temperature](probability_stats.md#softmax-and-temperature).
- **Low precision:** bf16 has only 7 explicit mantissa bits (about 3 significant digits): `logsumexp([1000., 1000.])` returns `1000.` instead of $1000.693$. Compute log-softmax and losses in float32.
- **Normaliser identity:** with $A=\mathrm{LSE}(z)$ the log-partition function, $\nabla A=\mathrm{softmax}(z)$ and $\nabla^2A=\mathrm{diag}(p)-pp^\top$, so $A$ is convex (see [Convexity and Global Optima](#convexity-and-global-optima)).

**See:** [Jacobian and Matrix Calculus](#jacobian-and-matrix-calculus) · [Convexity and Global Optima](#convexity-and-global-optima) · [Taylor Expansion and Lipschitz Smoothness](#taylor-expansion-and-lipschitz-smoothness) · [Logit Soft-Capping and z-Loss](../03_transformers/prediction_heads.md#logit-soft-capping-and-z-loss) · [Softmax and Temperature](probability_stats.md#softmax-and-temperature) · [Surprisal and Bits vs Nats](information_theory.md#surprisal-and-bits-vs-nats) · [Cross-Entropy](information_theory.md#cross-entropy) · **Learn more:** [LogSumExp (Wikipedia)](https://en.wikipedia.org/wiki/LogSumExp) · [PyTorch numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html) · [Goldberg: Floating-Point Arithmetic](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html)

---

### Log-Derivative Trick

**What:** To differentiate an expectation over a distribution you sample from, use $\nabla_\theta p_\theta=p_\theta\nabla_\theta\log p_\theta$. This turns $\nabla_\theta\mathbb{E}_{x\sim p_\theta}[f(x)]$ into $\mathbb{E}[f(x)\nabla_\theta\log p_\theta(x)]$, an expectation you can estimate by sampling without differentiating through $f$ or the sample.

**Why/When:** REINFORCE and policy gradients (including PPO, GRPO and RLHF) use it because sampling actions or tokens is non-differentiable; baselines reduce its variance.

**Key eq:** $\nabla_\theta\mathbb{E}_{p_\theta}[f]=\mathbb{E}_{p_\theta}[f(x)\,\nabla_\theta\log p_\theta(x)]$ · $\mathbb{E}_{p_\theta}[\nabla_\theta\log p_\theta]=0$ · $\hat g=(f-b)\nabla_\theta\log p_\theta$

**Example:**

```python
import numpy as np
s = 0.5                                   # x ~ Bernoulli(sigmoid(theta)), theta = 0 -> p = 0.5; f(x) = x
score = lambda x: x - s                   # d/dtheta log p(x) for this parametrisation
g = lambda x, b: (x - b) * score(x)       # one-sample estimate with baseline b
for b in (0.0, 0.5):                      # exact gradient is sigmoid'(0) = 0.25
    v = np.array([g(0, b), g(1, b)])      # x in {0, 1}, each with probability 0.5
    print(b, v.mean(), (v**2).mean() - v.mean()**2)    # 0.0 0.25 0.0625 | 0.5 0.25 0.0
print(0.5 * score(1) + 0.5 * score(0))    # 0.0  E[score] = 0
```

**Gotchas & Edge Cases:**

- **Score has zero mean:** $\mathbb{E}[\nabla\log p]=0$ (printed above), so subtracting any baseline $b$ that does **not** depend on the sampled action leaves the estimator unbiased; here $b=0.5$ cuts the variance from $0.0625$ to $0$. A baseline that depends on $x$ biases the gradient.
- **Unbiased but high variance:** variance grows with horizon and reward scale; normalise advantages and use value baselines or group baselines (GRPO). Reparameterisation ($x=\mu+\sigma\epsilon$) has lower variance but needs a differentiable sampler, which discrete tokens lack.
- **`sample()` is detached:** `Normal(mu, s).sample().requires_grad` is `False`; only `rsample()` (reparameterised) keeps the graph. For REINFORCE use `log_prob(action)` and treat the return/advantage as a constant (`.detach()`).
- **Sign:** you minimise $-\log\pi(a\mid s)\,A$; flipping the minus sign performs gradient descent on reward. Mean vs sum over tokens and time changes the effective learning rate.
- **Support and zeros:** $\nabla\log p=\nabla p/p$ is undefined where $p=0$; clamp or work in log space, and never form `p_new / p_old` for importance ratios, use `exp(logp_new - logp_old)` (see [Log-Space Arithmetic and Log-Sum-Exp](#log-space-arithmetic-and-log-sum-exp)).
- **Importance weighting:** off-policy reuse multiplies by $\pi_\theta/\pi_{\theta_{\mathrm{old}}}$, which is why PPO clips that ratio; weights with heavy tails explode variance (see [Monte Carlo and Importance Sampling](probability_stats.md#monte-carlo-and-importance-sampling)).
- **Fisher link:** $\mathrm{Cov}[\nabla\log p]=\mathbb{E}[\nabla\log p\,\nabla\log p^\top]$ is the Fisher information, so the variance of the estimator and the natural-gradient geometry share one object (see [Fisher Information](information_theory.md#fisher-information)).
- **Discrete relaxations are biased:** Gumbel-softmax and straight-through estimators trade bias for lower variance; the log-derivative estimator is the unbiased option for discrete choices.
- **Token-level LLM use:** the sequence score is the sum of per-token scores, obtained from `log_softmax(logits).gather(-1, token)`; masking padded positions before summing is essential.

**See:** [Chain Rule and Computation Graphs](#chain-rule-and-computation-graphs) · [Derivatives and Gradients](#derivatives-and-gradients) · [Log-Space Arithmetic and Log-Sum-Exp](#log-space-arithmetic-and-log-sum-exp) · [Monte Carlo and Importance Sampling](probability_stats.md#monte-carlo-and-importance-sampling) · [Expectation, Variance, and Covariance](probability_stats.md#expectation-variance-and-covariance) · [Fisher Information](information_theory.md#fisher-information) · **Learn more:** [PyTorch autograd notes](https://docs.pytorch.org/docs/stable/notes/autograd.html) · [JAX automatic differentiation](https://docs.jax.dev/en/latest/automatic-differentiation.html) · [CS231n backprop notes](https://cs231n.github.io/optimization-2/)
