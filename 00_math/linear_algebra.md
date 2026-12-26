# Linear Algebra
> Scope: vectors, matrices, decompositions, projections and tensor shape rules behind embeddings, attention and LoRA · **Related:** [README.md](README.md) · [calculus_autodiff.md](calculus_autodiff.md) · [probability_stats.md](probability_stats.md) · [information_theory.md](information_theory.md) · **Source:** HG Appendix A + broader math

### Vectors and Norms

**What:** A vector $x\in\mathbb{R}^n$ is an ordered list of numbers (a point or direction); a norm assigns it a size. $\ell_1$ sums absolute values, $\ell_2$ is Euclidean length, $\ell_\infty$ is the largest entry. Every norm satisfies the triangle inequality and $\Vert cx\Vert=\lvert c\rvert \Vert x\Vert$.

**Why/When:** Token embeddings, hidden states and gradients are vectors; $\ell_2$ drives weight decay, gradient clipping and RMSNorm, while $\ell_1$ induces sparsity.

**Key eq:** $\Vert x\Vert_1=\sum_i\lvert x_i\rvert$ · $\Vert x\Vert_2=\sqrt{x^\top x}$ · $\Vert x\Vert_\infty\le\Vert x\Vert_2\le\Vert x\Vert_1\le\sqrt{n} \Vert x\Vert_2$

**Example:**

```python
import numpy as np
x = np.array([3., -4., 0., 12.])
print(np.abs(x).sum(), np.linalg.norm(x), np.abs(x).max())  # 19.0 13.0 12.0
print(np.linalg.norm(x) / np.sqrt(x.size))                  # 6.5  (RMS, as in RMSNorm)
A = np.arange(6.).reshape(2, 3)
print(np.linalg.norm(A).round(3), np.linalg.norm(A, 2).round(3))   # 7.416 7.348 (Frobenius, spectral)
```

**Gotchas & Edge Cases:**

- **Matrix default is Frobenius:** `np.linalg.norm(A)` on a 2-D array is the Frobenius norm (7.416 above), not the spectral norm (`ord=2`, the largest singular value, 7.348). `torch.norm` is deprecated; use `torch.linalg.vector_norm` (flattens) or `torch.linalg.matrix_norm`.
- **Squares overflow before the root:** in float32, `[1e20, 1e20]` squares to $10^{40}>3.4\times10^{38}$, so both the naive formula and `Tensor.norm()` return `inf`. Rescale first: $m \Vert x/m\Vert$ with $m=\max\lvert x_i\rvert$.
- **Gradient at the origin:** `torch.zeros(3, requires_grad=True).norm().backward()` gives a zero gradient in PyTorch 2.10, while `torch.sqrt((z**2).sum())` gives `nan` ($0/0$). `F.normalize` clamps the denominator with `eps=1e-12`.
- **$\ell_0$ is not a norm:** the count of non-zeros fails homogeneity; $\ell_1$ is its convex surrogate. $\ell_1$ has subgradient $\mathrm{sign}(0)=0$ in autograd, so exact zeros are never reached by plain SGD (proximal or clipping steps are needed).
- **Squared vs unsquared:** weight decay uses $\lambda_{\mathrm{wd}}\Vert\theta\Vert_2^2$ (smooth at 0), while `clip_grad_norm_` clips the **global** unsquared $\ell_2$ norm across all parameters, not per tensor.
- **RMSNorm scale:** it divides by $\Vert x\Vert_2/\sqrt{n}$ (6.5 above for $n=4$), not by $\Vert x\Vert_2$ (13); forgetting $\sqrt{n}$ shrinks activations by $\sqrt{n}$. Epsilon placement is covered in [STYLE.md](../STYLE.md#notation--convention-collisions).
- **Norm equivalence hides constants:** the inequalities above carry $\sqrt{n}$, which is $\sqrt{4096}=64$ at typical hidden sizes, so "norm bounded in $\ell_1$" and "bounded in $\ell_2$" are very different budgets.
- **Distance concentration:** in high dimensions, distances between random points become nearly equal, so raw $\ell_2$ nearest-neighbour contrast shrinks; normalise or use cosine (see [Dot Product and Cosine Similarity](#dot-product-and-cosine-similarity)).

**See:** [Dot Product and Cosine Similarity](#dot-product-and-cosine-similarity) · [SVD and Low-Rank Approximation](#svd-and-low-rank-approximation) · [Derivatives and Gradients](calculus_autodiff.md#derivatives-and-gradients) · [Core ML Distributions](probability_stats.md#core-ml-distributions) · **Learn more:** [3Blue1Brown: Essence of Linear Algebra](https://www.3blue1brown.com/?topic=linear-algebra) · [PyTorch torch.linalg](https://docs.pytorch.org/docs/stable/linalg.html) · [Immersive Linear Algebra](https://immersivemath.com/ila/index.html)

---

### Dot Product and Cosine Similarity

**What:** The dot product $x^\top y=\sum_i x_iy_i$ measures alignment: positive for similar directions, zero for orthogonal, negative for opposed. Dividing by both lengths gives cosine similarity, the cosine of the angle between the vectors, which ignores magnitude and lies in $[-1,1]$.

**Why/When:** Attention scores $QK^\top/\sqrt{d_k}$ are all-pairs dot products; embedding retrieval (RAG, vector search) ranks by cosine or by dot product on normalised vectors.

**Key eq:** $x^\top y=\Vert x\Vert \Vert y\Vert\cos\theta$ · $\cos(x,y)=\dfrac{x^\top y}{\Vert x\Vert_2\Vert y\Vert_2}$ · $\Vert x-y\Vert^2=\Vert x\Vert^2+\Vert y\Vert^2-2x^\top y$

**Example:**

```python
import numpy as np
x, y = np.array([1., 2, 3]), np.array([4., 5, 6])
print(x @ y)                                              # 32.0
print((x @ y / (np.linalg.norm(x) * np.linalg.norm(y))).round(4))  # 0.9746
d = 64                                                    # q, k entries ~ N(0, 1), independent
print("Var(q.k) =", d, "-> std", np.sqrt(d))              # 64 -> 8.0 ; divide by sqrt(d_k)=8 to get std 1
c = lambda p, q: 1 - p @ q / np.linalg.norm(p) / np.linalg.norm(q)
a, b, e = np.array([1., 0]), np.array([1., 1]), np.array([0., 1])
print(c(a, e), round(c(a, b) + c(b, e), 3))               # 1.0 > 0.586: triangle inequality fails
```

**Gotchas & Edge Cases:**

- **Zero vector:** cosine is $0/0$ and returns `nan`; `F.cosine_similarity` clamps the denominator with `eps=1e-8`, which silently returns 0 for zero rows (not "undefined"). Mask empty or padded embeddings explicitly.
- **Cosine distance is not a metric:** the example gives $d(a,e)=1.0$ but $d(a,b)+d(b,e)=0.586$, so the triangle inequality fails; angular distance $\arccos(\cos)$ is a metric.
- **Unit vectors:** $\Vert x-y\Vert^2=2-2\cos$, so for normalised embeddings the nearest neighbour by $\ell_2$, by cosine and by dot product is the same; for unnormalised vectors the three rankings differ (dot product favours long vectors).
- **Variance grows with $d$:** for independent unit-variance entries $\mathrm{Var}(q^\top k)=d_k$, so logits grow like $\sqrt{d_k}$ and saturate softmax (near one-hot, vanishing gradients) unless scaled by $1/\sqrt{d_k}$; muP-style models use $1/d_k$ instead.
- **Cancellation near 1:** $1-\cos\theta$ for near-duplicate vectors returns exactly `0.0` in float64 at an angle of $10^{-9}$ (true value $\approx5\times10^{-19}$); use $2\sin^2(\theta/2)$ or $\Vert x-y\Vert^2/2$ on unit vectors.
- **API differences:** `torch.dot` takes only 1-D tensors of equal dtype; `np.dot` on 2-D arrays silently performs matmul; `np.vdot` flattens and conjugates; `x @ y` for 1-D inputs returns a scalar.
- **Low-precision accumulation:** a float16 dot product of two $\text{length-}10^5$ all-ones vectors returns `inf` on CPU (true sum $10^5>65504$); accumulate in float32 (see [STYLE.md](../STYLE.md#numerical--implementation-footguns)).
- **Anisotropy:** raw LM embeddings share a large common mean direction, so all cosines look uniformly high; centre (subtract the mean vector) first. Cosine of centred vectors equals the Pearson correlation.

**See:** [Vectors and Norms](#vectors-and-norms) · [Matrix Multiplication and Transpose](#matrix-multiplication-and-transpose) · [Orthogonal Projections](#orthogonal-projections) · [Softmax and Temperature](probability_stats.md#softmax-and-temperature) · [Expectation, Variance, and Covariance](probability_stats.md#expectation-variance-and-covariance) · **Learn more:** [Dot product (Wikipedia)](https://en.wikipedia.org/wiki/Dot_product) · [Stanford CS229 linear algebra review](https://cs229.stanford.edu/section/cs229-linalg.pdf)

---

### Matrix Multiplication and Transpose

**What:** $C=AB$ takes $A\in\mathbb{R}^{m\times k}$ and $B\in\mathbb{R}^{k\times n}$ to $C\in\mathbb{R}^{m\times n}$, where each entry is a row-times-column dot product. It composes linear maps, is associative, distributes over addition, and is not commutative. The transpose swaps rows and columns.

**Why/When:** Every dense layer $h=Wx+b$, every attention projection and every LoRA update is a matmul; GPU throughput is quoted in matmul FLOPs.

**Key eq:** $C_{ij}=\sum_{l}A_{il}B_{lj}$ · $(AB)^\top=B^\top A^\top$ · $(AB)^{-1}=B^{-1}A^{-1}$ · $\mathrm{FLOPs}\approx2mkn$

**Example:**

```python
import torch
x = torch.randn(2, 3, 4)              # [batch, seq, in]
W = torch.randn(5, 4)                 # nn.Linear stores [out, in]
b = torch.randn(5)
y = x @ W.T + b                       # [2,3,4] @ [4,5] -> [2,3,5]
print(y.shape, torch.allclose(y, torch.nn.functional.linear(x, W, b)))  # torch.Size([2, 3, 5]) True
A, B = torch.tensor([[1, 2], [3, 4]]), torch.tensor([[0, 1], [1, 0]])
print((A @ B).tolist(), (B @ A).tolist())   # [[2, 1], [4, 3]] [[3, 4], [1, 2]]  (AB != BA)
```

**Gotchas & Edge Cases:**

- **Order of evaluation changes cost, not value:** for $A\in\mathbb{R}^{1000\times10}$, $B\in\mathbb{R}^{10\times1000}$, $C\in\mathbb{R}^{1000\times1}$, $(AB)C$ costs $11{,}000{,}000$ multiplies while $A(BC)$ costs $20{,}000$. LoRA exploits this: apply $B(Ax)$, never form $BA$.
- **Floating-point is not associative:** `0.1 + 0.2 + 0.3` is `0.6000000000000001` but `0.1 + (0.2 + 0.3)` is `0.6`; different kernels, batch sizes and split-K schedules give slightly different outputs for the same matmul.
- **`*` vs `@`:** `*` is element-wise (with broadcasting) and silently runs on same-shaped matrices; `@` is the matrix product. A wrong operator on square matrices raises no error.
- **Transpose of >2-D tensors:** `x.T` on a 3-D+ tensor is deprecated in PyTorch; use `x.transpose(-2, -1)` or `x.mT`. The result is a non-contiguous view, so a following `.view` fails and needs `.contiguous()` or `.reshape`.
- **$QK^\top$ is not symmetric:** $Q=XW_Q$ and $K=XW_K$ use different weights, so the score matrix $S\ne S^\top$ and token $i$ attending to $j$ differs from $j$ attending to $i$; only $XX^\top$ (a Gram matrix) is symmetric.
- **Backward is two matmuls:** for $Y=AB$ with upstream gradient $G$, $\partial L/\partial A=GB^\top$ and $\partial L/\partial B=A^\top G$. For `y = x @ W.T`, `W.grad` has the same shape `[out, in]` as `W`; batch gradients sum over batch and sequence.
- **Batched and 1-D inputs:** `torch.matmul` broadcasts leading batch dims and treats a 1-D operand as a row or column (the extra dim is removed after); `torch.mm` does not broadcast. Shape bugs hide in `[B, d] @ [d]` returning `[B]`.
- **Integer and low-precision matmul:** int8 matmul can overflow without a wider accumulator; bf16/fp16 matmuls accumulate in fp32 on GPUs but TF32 (`allow_tf32`) cuts mantissa to 10 bits, which changes results run to run across hardware.

**See:** [Special Matrices](#special-matrices) · [Tensors, Broadcasting, and Einsum](#tensors-broadcasting-and-einsum) · [Rank, Span, and Null Space](#rank-span-and-null-space) · [Jacobian and Matrix Calculus](calculus_autodiff.md#jacobian-and-matrix-calculus) · **Learn more:** [Matrix multiplication (Wikipedia)](https://en.wikipedia.org/wiki/Matrix_multiplication) · [The Matrix Cookbook](https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf) · [MIT 18.06](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/)

---

### Special Matrices

**What:** Structured matrices with exploitable properties: identity $I$, diagonal (per-coordinate scaling), symmetric ($A=A^\top$), orthogonal ($Q^\top Q=I$, rotations and reflections preserving length), triangular, and positive semi-definite (PSD, $x^\top Ax\ge0$ with all eigenvalues $\ge0$).

**Why/When:** Covariances and Gram matrices $X^\top X$ are symmetric PSD; orthogonal matrices preserve norms (orthogonal init, RoPE rotations); triangular matrices give causal masks and Cholesky factors.

**Key eq:** $Q^\top Q=I\Rightarrow\Vert Qx\Vert=\Vert x\Vert$ · $A\succeq0\iff A=B^\top B$ · $P^2=P$ (projection)

**Example:**

```python
import numpy as np
X = np.array([[1., 2], [3, 4], [5, 6]])      # [3, 2]
G = X.T @ X                                  # Gram matrix [2, 2], symmetric
print(G.tolist(), np.linalg.eigvalsh(G).round(4))     # [[35.0, 44.0], [44.0, 56.0]] eigenvalues [0.2645 90.7355] -> PSD
Q, _ = np.linalg.qr(X)                       # Q: [3, 2] orthonormal columns
print(np.round(Q.T @ Q, 6) + 0.0)             # [[1. 0.] [0. 1.]]
print(np.round(Q @ Q.T, 3)[0])               # [ 0.833  0.333 -0.167]  (QQ^T != I for tall Q)
```

**Gotchas & Edge Cases:**

- **"Orthogonal" means orthonormal columns:** a tall $Q\in\mathbb{R}^{m\times r}$ has $Q^\top Q=I_r$ but $QQ^\top\ne I_m$ (it is a rank-r projection, see the last line above). Only square $Q$ satisfies both.
- **PSD needs symmetry in practice:** $x^\top Ax$ only sees the symmetric part $(A+A^\top)/2$, so a skew matrix like `[[0, 2], [-2, 0]]` has $x^\top Ax=0$ for every $x$ (passing the quadratic-form test) while its eigenvalues are $\pm2i$; eigenvalue checks, `cholesky` and the equivalence $A\succeq0\iff A=B^\top B$ assume symmetric $A$.
- **Singular Gram matrices:** $X^\top X\in\mathbb{R}^{d\times d}$ has rank at most $\min(N,d)$; with fewer samples than features (or duplicate/collinear features) it is singular, and the normal equations and covariance inverses break. Add ridge $\lambda_{\mathrm{ridge}}I$ or use `pinv`.
- **Round-off breaks PSD:** a float32 covariance can return eigenvalues like $-10^{-8}$, and `cholesky` then fails. Symmetrise with $(A+A^\top)/2$, add jitter $\epsilon I$, or clamp eigenvalues to $\ge0$.
- **`eigh` reads one triangle:** for `S = [[2, 1], [100, 3]]`, `eigh` (default lower triangle) returns eigenvalues $\approx-97.5,102.5$, `UPLO='U'` returns $\approx1.38,3.62$, and the true symmetrised matrix gives $\approx-48.0,53.0$; asymmetric input gives wrong answers with no error.
- **Never materialise `diag(d)`:** $\mathrm{diag}(d) x=d\odot x$ costs $O(n)$, while a dense diagonal costs $O(n^2)$ memory and $O(n^2)$ time (LayerNorm gains, Adam preconditioners, SSM state matrices).
- **Orthogonal is not "small":** $\Vert Qx\Vert=\Vert x\Vert$ keeps signal scale through depth, but products of non-orthogonal $W$ scale like $\sigma_{\max}^L$ (vanishing/exploding); orthogonal init and RoPE rely on this. $\det Q=\pm1$: $+1$ rotation, $-1$ reflection.
- **Oblique projections:** $P^2=P$ with $P\ne P^\top$ (e.g. `[[1, 1], [0, 0]]`) is idempotent but not an orthogonal projection, and does not minimise distance.
- **Causal masks:** build with `torch.tril`, and add $-\infty$ (or `finfo.min`) to masked logits rather than multiplying a lower-triangular 0/1 matrix after softmax, which breaks row normalisation.

**See:** [Orthogonal Projections](#orthogonal-projections) · [Eigenvalues and Eigendecomposition](#eigenvalues-and-eigendecomposition) · [Linear Systems, Least Squares, and Pseudoinverse](#linear-systems-least-squares-and-pseudoinverse) · [Hessian, Curvature, and Saddle Points](calculus_autodiff.md#hessian-curvature-and-saddle-points) · [Expectation, Variance, and Covariance](probability_stats.md#expectation-variance-and-covariance) · **Learn more:** [Stanford CS229 linear algebra review](https://cs229.stanford.edu/section/cs229-linalg.pdf) · [Immersive Linear Algebra](https://immersivemath.com/ila/index.html) · [PyTorch torch.linalg](https://docs.pytorch.org/docs/stable/linalg.html)

---

### Rank, Span, and Null Space

**What:** The span of vectors is everything reachable by linear combinations; rank is the dimension of the column space (equal to the row rank). The null space is the set of $x$ with $Ax=0$, and rank-nullity says $\mathrm{rank}(A)+\dim\mathrm{null}(A)=n$ for $A\in\mathbb{R}^{m\times n}$.

**Why/When:** LoRA constrains $\Delta W=BA$ to rank $r\ll d$; rank-deficient $X^\top X$ breaks regression; null-space directions of a Jacobian are parameter changes that leave outputs unchanged.

**Key eq:** $\mathrm{rank}(A)+\dim\mathrm{null}(A)=n$ · $\mathrm{rank}(AB)\le\min(\mathrm{rank}A,\mathrm{rank}B)$ · $\mathrm{rank}(A^\top A)=\mathrm{rank}(A)$

**Example:**

```python
import numpy as np
A = np.array([[1., 2, 3], [2, 4, 6], [1, 0, 1]])   # row 2 = 2 * row 1
U, s, Vh = np.linalg.svd(A)
print(np.linalg.matrix_rank(A), s.round(3))        # 2 [8.435 0.918 0.   ]
print(Vh[-1] / Vh[-1][0], A @ Vh[-1])              # [ 1.  1. -1.] -> null vector, A@v ~ 0
d, r = 4096, 8                                     # LoRA on a d x d weight
print(2 * d * r, d * d, 2 * d * r / d**2)          # 65536 16777216 0.00390625
```

**Gotchas & Edge Cases:**

- **Numerical rank has a tolerance:** `matrix_rank` counts singular values above $\sigma_{\max}\cdot\max(m,n)\cdot\varepsilon$. `[[1, 1], [1, 1+1e-7]]` has rank 2 in float64 but rank 1 in float32, so "full rank" depends on dtype.
- **Rank is fragile, conditioning is graded:** a matrix with a singular value $10^{-12}$ is full rank but behaves rank-deficient; use $\kappa$ or stable rank $\Vert A\Vert_F^2/\Vert A\Vert_2^2$ to describe effective rank.
- **Attention score bottleneck:** $QK^\top\in\mathbb{R}^{T\times T}$ has rank at most $d_k$ (per head), so a head cannot express an arbitrary $T\times T$ attention pattern when $T>d_k$.
- **LoRA rank:** $\mathrm{rank}(BA)\le r$ even when $B$ and $A$ are full rank; at init $B=0$ so $\Delta W=0$ (rank 0) by design. The merge $W+\tfrac{\alpha}{r}BA$ stays dense and full rank.
- **Row rank equals column rank:** this is a theorem, not a convention; but `rank` of a stacked batch `[B*T, d]` is bounded by $\min(BT,d)$, so activation matrices of few tokens are always rank-deficient.
- **Random vs trained matrices:** a random Gaussian matrix is full rank with probability 1, whereas trained weight deltas often have a few dominant singular values (the empirical basis for LoRA), so "low intrinsic rank" is an empirical, not guaranteed, property.
- **Products of full-rank matrices:** $\mathrm{rank}(AB)$ can drop below both factors (e.g. $A$ with $\ker A\cap\mathrm{im}B\ne\lbrace0\rbrace$); depth in a linear network cannot increase rank beyond the narrowest layer.
- **Null space = non-identifiability:** if $Jv=0$, moving parameters along $v$ leaves outputs unchanged; rescaling symmetries ($W_1\to cW_1$, $W_2\to W_2/c$) make flat loss directions exact, not a sign of convergence failure.
- **Use SVD or QR for the null space:** the last rows of $V^\top$ (singular value $\approx0$) give an orthonormal null basis; do not solve $Ax=0$ with `solve` or `inv`.

**See:** [SVD and Low-Rank Approximation](#svd-and-low-rank-approximation) · [Trace, Determinant, and Invertibility](#trace-determinant-and-invertibility) · [Linear Systems, Least Squares, and Pseudoinverse](#linear-systems-least-squares-and-pseudoinverse) · [Jacobian and Matrix Calculus](calculus_autodiff.md#jacobian-and-matrix-calculus) · [Fisher Information](information_theory.md#fisher-information) · **Learn more:** [MIT 18.06](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) · [3Blue1Brown: Essence of Linear Algebra](https://www.3blue1brown.com/?topic=linear-algebra) · [Condition number (Wikipedia)](https://en.wikipedia.org/wiki/Condition_number)

---

### Trace, Determinant, and Invertibility

**What:** The trace is the sum of diagonal entries (equal to the sum of eigenvalues); the determinant is the signed volume scaling of the map (the product of eigenvalues). A square matrix is invertible iff $\det\ne0$ iff it has full rank iff no eigenvalue is zero.

**Why/When:** $\log\det\Sigma$ appears in Gaussian log-likelihoods and normalising flows; trace identities simplify gradients and Hutchinson estimators; invertibility decides whether a linear system has a unique solution.

**Key eq:** $\mathrm{tr}(A)=\sum_i\lambda_i$ · $\det A=\prod_i\lambda_i$ · $\mathrm{tr}(AB)=\mathrm{tr}(BA)$ · $\det(AB)=\det A\det B$

**Example:**

```python
import numpy as np
A = np.array([[2., 1], [1, 3]])
w = np.linalg.eigvalsh(A)
print(np.trace(A), round(np.linalg.det(A), 6), w.round(3), w.sum(), w.prod())   # 5.0 5.0 [1.382 3.618] 5.0 5.0
P, Q = np.arange(6.).reshape(2, 3), np.arange(6.).reshape(3, 2) + 1
print(np.trace(P @ Q), np.trace(Q @ P), (P * Q.T).sum())              # 65.0 65.0 65.0
print(np.linalg.det(0.1 * np.eye(400)), np.linalg.slogdet(0.1 * np.eye(400))[1].round(2))  # 0.0 -921.03
```

**Gotchas & Edge Cases:**

- **`det` underflows and overflows:** $\det(0.1 I_{400})=10^{-400}$ prints `0.0`, and $\det(10^{-3}I_{200})$ is also `0.0`, yet that matrix has $\kappa=1$ (perfectly conditioned). Always use `slogdet` (returns sign and $\log\lvert\det\rvert$, here $-921.03$) or Cholesky: $\log\det\Sigma=2\sum_i\log L_{ii}$.
- **Small determinant does not mean near-singular:** conditioning is $\kappa=\sigma_{\max}/\sigma_{\min}$, not $\det$; scaling a matrix changes $\det$ by $c^n$ but leaves $\kappa$ unchanged.
- **Nearly singular matrices invert silently:** `np.linalg.inv([[1,2,3],[4,5,6],[7,8,9]])` raises no error in float64: $\det\approx-9.5\times10^{-16}$, $\kappa\approx5\times10^{16}$, and the entries are $\sim10^{16}$. Only exact zero pivots raise `LinAlgError`.
- **`logdet` of negative determinant:** `torch.logdet` returns `nan` for $\det<0$, while `slogdet` returns `sign=-1, logabsdet=0.0` for `diag(1, -1)`. For SPD covariances a `nan` means the matrix is not PD.
- **Cyclic trace only:** $\mathrm{tr}(ABC)=\mathrm{tr}(BCA)$ but generally $\ne\mathrm{tr}(ACB)$. Compute $\mathrm{tr}(AB)$ as `(A * B.T).sum()` in $O(mn)$ instead of forming the $O(mnk)$ product.
- **Trace of huge matrices:** Hutchinson's estimator $\mathbb{E}[z^\top Az]=\mathrm{tr}(A)$ with $z$ Rademacher needs only matrix-vector products, which is how Hessian traces are estimated for large models.
- **Inverse of product reverses order:** $(AB)^{-1}=B^{-1}A^{-1}$; $(A+B)^{-1}\ne A^{-1}+B^{-1}$. Low-rank updates use the Woodbury identity to invert an $r\times r$ system instead of $d\times d$.
- **Jacobian determinants:** flows need $\log\lvert\det J\rvert$ for the change of variables; triangular Jacobians make it a sum of log diagonals ($O(d)$ instead of ${O(d^3)}$).

**See:** [Eigenvalues and Eigendecomposition](#eigenvalues-and-eigendecomposition) · [Rank, Span, and Null Space](#rank-span-and-null-space) · [Linear Systems, Least Squares, and Pseudoinverse](#linear-systems-least-squares-and-pseudoinverse) · [Jacobian and Matrix Calculus](calculus_autodiff.md#jacobian-and-matrix-calculus) · [Differential Entropy](information_theory.md#differential-entropy) · **Learn more:** [Condition number (Wikipedia)](https://en.wikipedia.org/wiki/Condition_number) · [The Matrix Cookbook](https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf) · [PyTorch torch.linalg](https://docs.pytorch.org/docs/stable/linalg.html)

---

### Eigenvalues and Eigendecomposition

**What:** An eigenvector $v\ne0$ of a square matrix $A$ is only scaled by it: $Av=\lambda v$. A symmetric $A$ has real eigenvalues and orthonormal eigenvectors, so $A=Q\Lambda Q^\top$ and powers become $A^k=Q\Lambda^kQ^\top$. Non-symmetric matrices can have complex eigenvalues or be defective.

**Why/When:** Hessian eigenvalues set the stable learning rate and curvature; covariance eigenvectors give PCA; the spectral radius of a recurrent weight decides vanishing or exploding gradients.

**Key eq:** $Av=\lambda v$ · $A=Q\Lambda Q^\top$ (symmetric) · $A^k=Q\Lambda^kQ^\top$ · $\rho(A)=\max_i\lvert\lambda_i\rvert$

**Example:**

```python
import numpy as np
A = np.array([[2., 1], [1, 2]])
w, V = np.linalg.eigh(A)                       # ascending eigenvalues, orthonormal columns
print(w, V.round(3).tolist())                  # [1. 3.] [[-0.707, 0.707], [0.707, 0.707]]
print(np.linalg.eig(np.array([[0., -1], [1, 0]]))[0])   # [0.+1.j 0.-1.j]  rotation: complex
print(np.linalg.eig(np.array([[1., 1], [0, 1]]))[1].round(6))   # [[1. -1.] [0. 0.]] parallel columns: defective
print(f"{0.9**100:.2e} {1.1**100:.1f}")          # 2.66e-05 13780.6  (spectral radius < 1 vs > 1)
```

**Gotchas & Edge Cases:**

- **`eig` vs `eigh`:** use `eigh` for symmetric/Hermitian input: it returns real eigenvalues in **ascending** order with orthonormal vectors, and reads only one triangle (see [Special Matrices](#special-matrices)). `eig` returns unordered, possibly complex results (a 90° rotation has eigenvalues $\pm i$).
- **Defective matrices:** `[[1, 1], [0, 1]]` has the repeated eigenvalue 1 but only one independent eigenvector (the two returned columns are parallel), so it cannot be diagonalised and $V^{-1}$ does not exist.
- **Eigenvectors are only defined up to sign:** and up to any rotation inside a repeated eigenspace; never compare them across runs, libraries or batches element-wise, and fix a sign convention before caching PCA components.
- **Eigenvalues are not singular values:** for non-normal $A$, `[[0, 1000], [0, 0]]` has eigenvalues $0,0$ but singular value 1000; $\rho(A)<1$ still allows huge transient growth $\Vert A^k\Vert$ before decay, so use $\sigma_{\max}$ for worst-case amplification.
- **RNN / SSM stability:** repeated multiplication by $W$ scales a component by $\lambda^t$ (0.9 gives $2.7\times10^{-5}$ after 100 steps, 1.1 gives $1.4\times10^{4}$), which is the vanishing/exploding gradient mechanism; SSMs constrain eigenvalues of the state matrix to the unit disk.
- **Curvature and step size:** gradient descent on a quadratic is stable iff $\eta<2/\lambda_{\max}(H)$; empirically sharpness often rises to $\approx2/\eta$ (edge of stability). See [Hessian, Curvature, and Saddle Points](calculus_autodiff.md#hessian-curvature-and-saddle-points).
- **Gradients through `eigh` blow up:** the backward pass contains $1/(\lambda_i-\lambda_j)$, so near-repeated eigenvalues give `inf`/`nan` gradients; avoid differentiating through decompositions of matrices with clustered spectra.
- **PCA numerics:** eigendecomposing a float32 covariance squares the dynamic range of the data and can return tiny negative eigenvalues; SVD of the centred data matrix is more accurate. Forgetting to centre makes the first component point at the mean.
- **Power iteration rate:** converges to the top eigenvector at rate $\lvert\lambda_2/\lambda_1\rvert$ per step, so near-ties converge very slowly (used for spectral norm, PageRank, sharpness estimates).

**See:** [SVD and Low-Rank Approximation](#svd-and-low-rank-approximation) · [Special Matrices](#special-matrices) · [Trace, Determinant, and Invertibility](#trace-determinant-and-invertibility) · [Hessian, Curvature, and Saddle Points](calculus_autodiff.md#hessian-curvature-and-saddle-points) · [Expectation, Variance, and Covariance](probability_stats.md#expectation-variance-and-covariance) · **Learn more:** [Eigenvalues and eigenvectors (Wikipedia)](https://en.wikipedia.org/wiki/Eigenvalues_and_eigenvectors) · [3Blue1Brown: Essence of Linear Algebra](https://www.3blue1brown.com/?topic=linear-algebra) · [MIT 18.06](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/)

---

### SVD and Low-Rank Approximation

**What:** Any matrix factors as $A=U\Sigma V^\top$ with orthogonal $U,V$ and non-negative singular values $\sigma_1\ge\sigma_2\ge\dots$ on the diagonal of $\Sigma$. Keeping the top $k$ terms gives the best rank-k approximation in both Frobenius and spectral norm (Eckart–Young).

**Why/When:** LoRA assumes weight updates have low intrinsic rank; SVD underlies PCA, model compression, pseudoinverses and spectral-norm control (Muon, spectral normalisation).

**Key eq:** $A=\sum_i\sigma_iu_iv_i^\top$ · $\Vert A-A_k\Vert_2=\sigma_{k+1}$ · $\Vert A-A_k\Vert_F=\sqrt{\sum_{i>k}\sigma_i^2}$ · $\sigma_i^2=\lambda_i(A^\top A)$

**Example:**

```python
import numpy as np
A = np.array([[3., 2, 2], [2, 3, -2]])
U, s, Vh = np.linalg.svd(A)                     # numpy returns Vh = V^T
print(s, U.shape, Vh.shape)                     # [5. 3.] (2, 2) (3, 3)
A1 = s[0] * np.outer(U[:, 0], Vh[0])            # best rank-1 approximation
print(A1.round(3).tolist())                     # [[2.5, 2.5, -0.0], [2.5, 2.5, -0.0]]
print(np.linalg.norm(A - A1, 'fro'), np.linalg.norm(A - A1, 2))   # 3.0 3.0 (= sigma_2)
print(round(np.linalg.norm(A, 'fro'), 3), np.linalg.norm(A, 'nuc'))   # 5.831 8.0 (sqrt(34), sigma_1+sigma_2)
```

**Gotchas & Edge Cases:**

- **Returns `Vh`, not `V`:** `np.linalg.svd` and `torch.linalg.svd` return $V^\top$; the deprecated `torch.svd` returns $V$. Reconstruct with `U @ diag(s) @ Vh`, and pass `full_matrices=False` for the thin SVD.
- **`full_matrices=True` is a memory trap:** for a tall `[100000, 64]` matrix the full $U$ is $10^5\times10^5$, which is 40 GB in float32. The thin SVD stores only `[100000, 64]`.
- **Do not use $A^\top A$ for small singular values:** it squares $\kappa$. For `[[1, 1], [1, 1+1e-9]]`, SVD returns $\sigma_2\approx5.0\times10^{-10}$ while $\sqrt{\lambda(A^\top A)}$ returns exactly $0$ (below float64 resolution relative to $\sigma_1^2$).
- **Signs and repeated values:** each pair $(u_i,v_i)$ is defined only up to a joint sign flip, and singular vectors are arbitrary within repeated $\sigma$; gradients through SVD are unstable when singular values cluster (same $1/(\sigma_i^2-\sigma_j^2)$ term as `eigh`).
- **Eckart–Young is for $\ell_2$/Frobenius only:** truncated SVD is not optimal for weighted losses, missing entries, or task loss; activation-aware compression (weight scaled by input statistics) beats plain SVD of $W$.
- **Storage break-even:** a rank-k factorisation stores $k(m+n)$ numbers vs $mn$, so it only saves memory when $k\lt mn/(m+n)$ (2048 for a $4096\times4096$ matrix); LoRA's gain comes from training $r\ll$ this bound.
- **PCA via SVD needs centring:** SVD of uncentred $X$ makes the first component approximate the mean direction; subtract column means first, and divide by $N-1$ vs $N$ consistently when converting $\sigma^2$ to variance.
- **Norms from singular values:** $\Vert A\Vert_2=\sigma_1$, $\Vert A\Vert_F^2=\sum\sigma_i^2$, nuclear norm $=\sum\sigma_i$ (the convex surrogate for rank); the Lipschitz constant of $x\mapsto Wx$ is $\sigma_1(W)$, not $\Vert W\Vert_F$.
- **Cost:** full SVD is $O(\min(mn^2,m^2n))$; for large matrices use randomised SVD (`torch.svd_lowrank`) or power iteration for just $\sigma_1$.

**See:** [Eigenvalues and Eigendecomposition](#eigenvalues-and-eigendecomposition) · [Rank, Span, and Null Space](#rank-span-and-null-space) · [Linear Systems, Least Squares, and Pseudoinverse](#linear-systems-least-squares-and-pseudoinverse) · [PCA](../01_classic_ml/dim_reduction.md#pca) · [Muon](../02_deep_learning/optimizers.md#muon) · [Taylor Expansion and Lipschitz Smoothness](calculus_autodiff.md#taylor-expansion-and-lipschitz-smoothness) · [Expectation, Variance, and Covariance](probability_stats.md#expectation-variance-and-covariance) · [LoRA Formulation and Scaling](../04_llm_training/peft.md#lora-formulation-and-scaling) · [Low-Rank Factorization and SVD Compression](../04_llm_training/compression.md#low-rank-factorization-and-svd-compression) · **Learn more:** [Singular value decomposition (Wikipedia)](https://en.wikipedia.org/wiki/Singular_value_decomposition) · [PyTorch torch.linalg](https://docs.pytorch.org/docs/stable/linalg.html) · [3Blue1Brown: Essence of Linear Algebra](https://www.3blue1brown.com/?topic=linear-algebra)

---

### Linear Systems, Least Squares, and Pseudoinverse

**What:** Solving $Ax=b$ when $A$ is square and invertible gives a unique $x$. For tall $A$ (more equations than unknowns) least squares minimises $\Vert Ax-b\Vert_2$; for wide or rank-deficient $A$ the pseudoinverse $A^{+}$ returns the minimum-norm solution.

**Why/When:** Linear regression, ridge regression, Gauss–Newton steps and closed-form LoRA/projection fits are least-squares problems; $A^{+}$ and ridge regularisation tame rank deficiency.

**Key eq:** $A^\top Ax=A^\top b$ (normal equations) · $x=A^{+}b=V\Sigma^{+}U^\top b$ · $x_{\mathrm{ridge}}=(A^\top A+\lambda_{\mathrm{ridge}}I)^{-1}A^\top b$

**Example:**

```python
import numpy as np
A = np.array([[1., 0], [1, 1], [1, 2]]); b = np.array([1., 2, 2])   # fit y = c0 + c1 t
print(np.linalg.solve(A.T @ A, A.T @ b).round(4))          # [1.1667 0.5]  normal equations
x, res, rank, sv = np.linalg.lstsq(A, b, rcond=None)
print(x.round(4), res.round(4), rank)                     # [1.1667 0.5] [0.1667] 2
Vd = np.vander(np.linspace(0, 1, 8), 6)                   # [8, 6] Vandermonde
print(round(np.linalg.cond(Vd), 2), round(np.linalg.cond(Vd.T @ Vd)))   # 3404.58 11591197  (~ cond^2)
```

**Gotchas & Edge Cases:**

- **Never `inv(A) @ b`:** it is slower and less accurate than `solve`. On the $12\times12$ Hilbert matrix ($\kappa\approx1.7\times10^{16}$) with true $x=\mathbf{1}$, `solve` is off by up to 0.22 but `inv(A) @ b` by up to 12.6.
- **Normal equations square the condition number:** $\kappa(A^\top A)=\kappa(A)^2$ (3405 becomes $1.16\times10^7$ above), costing twice the digits. Prefer `lstsq` (SVD/QR-based) or QR; Cholesky of $A^\top A$ is fine only for well-conditioned, small problems.
- **`lstsq` returns empty residuals:** when $\mathrm{rank}\lt n$ or $m\le n$, the residual array is `[]` (checked above for rank-1 and for a wide $2\times3$ system); compute $\Vert Ax-b\Vert^2$ yourself. `rank` and singular values are returned for diagnosis.
- **Underdetermined means infinitely many solutions:** `pinv(A) @ b` and `lstsq` pick the minimum $\ell_2$-norm one; adding any null-space vector gives another exact solution, so "the" solution depends on the solver (gradient descent from zero init also converges to the min-norm one).
- **Rank cutoff:** `pinv` and `lstsq` drop singular values below a relative threshold (`rcond`/`rtol`); a hard cut makes the solution jump discontinuously, whereas ridge shrinks smoothly by $\sigma^2/(\sigma^2+\lambda_{\mathrm{ridge}})$ (0.990 for $\sigma=10$, 0.0099 for $\sigma=0.1$ at $\lambda_{\mathrm{ridge}}=1$).
- **GPU driver assumes full rank:** `torch.linalg.lstsq` defaults to driver `gelsy` on CPU but `gels` on CUDA, and `gels` assumes full-rank $A$; use `gelsd`/`pinv` on rank-deficient problems.
- **$A^{+}$ is not an inverse:** $(AB)^{+}\ne B^{+}A^{+}$ in general, and $AA^{+}$ is the orthogonal projector onto $\mathrm{col}(A)$ (see [Orthogonal Projections](#orthogonal-projections)).
- **Ridge is MAP:** $\lambda_{\mathrm{ridge}}I$ equals a zero-mean Gaussian prior on weights, and $\lambda_{\mathrm{ridge}}$ scales with sample count when the loss is a mean vs a sum. Use it as jitter ($10^{-6}I$) for ill-conditioned Gram matrices.
- **Prefer structured solvers:** `cho_solve` for SPD systems, one factorisation for many right-hand sides (`solve(A, B)` with `B` of shape `[n, k]`), and `scipy`-style triangular solves for $L$-factors; each is cheaper and more accurate than forming an inverse.

**See:** [SVD and Low-Rank Approximation](#svd-and-low-rank-approximation) · [Orthogonal Projections](#orthogonal-projections) · [Trace, Determinant, and Invertibility](#trace-determinant-and-invertibility) · [Ordinary Least Squares](../01_classic_ml/linear_models.md#ordinary-least-squares) · [Lagrange Multipliers and KKT](calculus_autodiff.md#lagrange-multipliers-and-kkt) · [MLE and MAP](probability_stats.md#mle-and-map) · **Learn more:** [Moore–Penrose inverse (Wikipedia)](https://en.wikipedia.org/wiki/Moore%E2%80%93Penrose_inverse) · [Condition number (Wikipedia)](https://en.wikipedia.org/wiki/Condition_number) · [PyTorch torch.linalg](https://docs.pytorch.org/docs/stable/linalg.html)

---

### Orthogonal Projections

**What:** The orthogonal projection of $b$ onto a subspace is the closest point of that subspace to $b$; the residual is perpendicular to the subspace. Onto $\mathrm{col}(A)$ it is $P=A(A^\top A)^{-1}A^\top$, which is symmetric and idempotent ($P^2=P$).

**Why/When:** Least-squares fitted values are $Pb$ (the hat matrix); LayerNorm's mean-centering projects onto the complement of $\mathbf{1}$; PCGrad and Gram–Schmidt remove one gradient or feature direction from another.

**Key eq:** $p=\dfrac{a^\top b}{a^\top a} a$ · $P=A(A^\top A)^{-1}A^\top=QQ^\top$ · $P^2=P=P^\top$ · $\mathrm{tr}(P)=\mathrm{rank}(P)$

**Example:**

```python
import numpy as np
a, b = np.array([1., 1, 0]), np.array([1., 2, 3])
p = (a @ b) / (a @ a) * a
print(p, b - p, (b - p) @ a)                           # [1.5 1.5 0. ] [-0.5  0.5  3. ] 0.0
A = np.array([[1., 0], [1, 1], [1, 2]]); P = A @ np.linalg.inv(A.T @ A) @ A.T
print(np.trace(P).round(6), np.allclose(P @ P, P), np.linalg.eigvalsh(P).round(6) + 0.0)   # 2.0 True [0. 1. 1.]
print((P @ np.array([1., 2, 2])).round(4))             # [1.1667 1.6667 2.1667]  fitted values
g1, g2 = np.array([1., 0]), np.array([-1., 1])         # PCGrad: g1.g2 = -1 < 0
print(g1 - (g1 @ g2) / (g2 @ g2) * g2)                 # [0.5 0.5]  conflict removed
```

**Gotchas & Edge Cases:**

- **Orthogonal vs oblique:** $P^2=P$ alone is only an oblique projection; the orthogonal one also needs $P=P^\top$ (the oblique matrix `[[1, 1], [0, 0]]` is idempotent but not symmetric and does not minimise distance).
- **Do not form $P$ or invert $A^\top A$:** $P$ is $n\times n$ (huge for $n$ samples) and $(A^\top A)^{-1}$ squares $\kappa$. Use `Q, _ = qr(A)` and $Pb=Q(Q^\top b)$, or `lstsq`.
- **Rank-deficient $A$:** if the columns are dependent, $A^\top A$ is singular; use $P=AA^{+}$ (pinv) or QR with pivoting. The trace still equals $\mathrm{rank}(A)$, not the number of columns.
- **Classical Gram–Schmidt loses orthogonality:** in floating point $Q^\top Q$ drifts from $I$ when columns are nearly dependent; use modified Gram–Schmidt or Householder QR (`np.linalg.qr`). Also zero or tiny $a$ gives $0/0$ in $a^\top b/a^\top a$.
- **Complement projector:** $I-P$ projects onto the orthogonal complement; $x-\bar x\mathbf{1}$ (LayerNorm's centring: $[1,2,4]\to[-1.333,-0.333,1.667]$) is $(I-\tfrac1n\mathbf{1}\mathbf{1}^\top)x$, a $\text{rank-}(n-1)$ projection that annihilates constant shifts.
- **Leverage:** $\mathrm{tr}(P)$ equals the number of fitted parameters (2 above), and the diagonal $P_{ii}\in[0,1]$ measures how much sample $i$ pulls its own fit; sample points with $P_{ii}\to1$ are interpolated.
- **Floating-point idempotence:** `P @ P == P` fails exactly even when `allclose` passes; test with tolerance, and re-orthogonalise after many iterations.
- **Projection is not clipping:** projected gradient onto a subspace is linear and preserves direction structure, whereas projection onto a ball or box is non-linear (norm clipping); do not confuse `clip_grad_norm_` with a subspace projection.
- **PCGrad variants:** the conflict test $g_i\cdot g_j<0$ and the update order matter (random order per step); applying it to flattened full-model gradients is memory-heavy at $O(\text{tasks}\times\text{params})$.

**See:** [Linear Systems, Least Squares, and Pseudoinverse](#linear-systems-least-squares-and-pseudoinverse) · [Dot Product and Cosine Similarity](#dot-product-and-cosine-similarity) · [Special Matrices](#special-matrices) · [Lagrange Multipliers and KKT](calculus_autodiff.md#lagrange-multipliers-and-kkt) · [Bias-Variance Tradeoff](probability_stats.md#bias-variance-tradeoff) · **Learn more:** [Orthogonal projection (Wikipedia)](https://en.wikipedia.org/wiki/Orthogonal_projection) · [MIT 18.06](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) · [Immersive Linear Algebra](https://immersivemath.com/ila/index.html)

---

### Tensors, Broadcasting, and Einsum

**What:** A tensor is an $n$-dimensional array. Broadcasting aligns shapes from the **trailing** dimension and stretches size-1 (or missing) dimensions without copying. `einsum` expresses contractions by index labels: repeated indices are multiplied, and indices missing from the output are summed.

**Why/When:** Activations are `[batch, seq, hidden]`, attention scores `[batch, heads, seq, seq]`; bias adds, masks, per-head projections and attention are all broadcasting or einsum.

**Key eq:** $S_{bhqk}=\sum_dQ_{bhqd}K_{bhkd}$ · shapes align right-to-left: each pair equal or 1

**Example:**

```python
import torch
q = torch.randn(2, 4, 5, 8); k = torch.randn(2, 4, 5, 8)    # [B, H, T, d]
s = torch.einsum('bhqd,bhkd->bhqk', q, k)
print(s.shape, torch.allclose(s, q @ k.transpose(-1, -2)))  # torch.Size([2, 4, 5, 5]) True
print((torch.zeros(3) - torch.zeros(3, 1)).shape)           # torch.Size([3, 3])  [N] - [N,1] -> [N,N]
print((torch.zeros(3, 4) + torch.zeros(3, 3, 4)).shape)     # torch.Size([3, 3, 4])  runs, no error
x = torch.arange(16.).reshape(4, 4)
print(torch.equal(x - x.mean(-1), x - x.mean(-1, keepdim=True)))   # False: square shape hides the bug
```

**Gotchas & Edge Cases:**

- **`[N]` against `[N, 1]` yields `[N, N]`:** a loss like `(pred - target)**2` with `pred: [N]`, `target: [N, 1]` averages over all pairs and still trains, just wrongly. Assert shapes and call `squeeze`/`unsqueeze` deliberately.
- **Reduction without `keepdim`:** `x - x.mean(-1)` on a square `[4, 4]` tensor runs and subtracts the wrong axis (the last line above prints `False`); on `[B, T, d]` with $B\ne T$ it fails or silently misaligns. Pass `dim=` and `keepdim=True`.
- **Silent mis-broadcast when sizes coincide:** `[3, 4] + [3, 3, 4]` broadcasts happily, but `[2, 4] + [2, 3, 4]` raises an error only because $2\ne3$. Add the batch axis explicitly with `x[:, None, :]`.
- **Implicit einsum output order:** without `->`, NumPy sorts output indices alphabetically, so `np.einsum('ba', X)` returns the transpose (shape `(3, 2)` for a `(2, 3)` input); indices omitted from `->` are summed (`'ij->'` gives 6.0 on a `(2, 3)` ones array). Always write the explicit output.
- **Wrong label order passes shape checks:** if two axes happen to have equal size, mixing `'bhqd,bhkd'` letters compiles and returns a plausible, wrong tensor. Name every axis, and test one entry against a loop.
- **Head split order:** splitting a hidden size of 8 as `.view(B, T, H, D).transpose(1, 2)` vs `.view(B, T, D, H).permute(0, 1, 3, 2)` both succeed with shape `[B, H, T, D]` but assign different elements to heads (`[[0,1,2,3],[4,5,6,7]]` vs `[[0,2,4,6],[1,3,5,7]]`). Use `view(B, T, H, D).transpose(1, 2)`, never a bare `reshape` to the transposed layout.
- **`view`, `reshape`, `permute`:** `view` needs compatible strides (fails after `transpose`), `reshape` may copy, and neither permutes axes; only `permute`/`transpose` do.
- **`expand` copies nothing:** `torch.zeros(1, 3).expand(1000, 3)` has stride `(0, 1)`, so writing in place is an error or aliases every row; call `.clone()` before mutating.
- **Broadcast intermediates can be huge:** `a[:, :, None, :] - b[:, None, :, :]` materialises `[B, T, T, d]`; prefer `einsum`/`cdist`/the $\Vert x\Vert^2+\Vert y\Vert^2-2x^\top y$ expansion. For contractions with many operands, `optimize=True` in `np.einsum` picks a cheaper order.

**See:** [Matrix Multiplication and Transpose](#matrix-multiplication-and-transpose) · [Rank, Span, and Null Space](#rank-span-and-null-space) · [Jacobian and Matrix Calculus](calculus_autodiff.md#jacobian-and-matrix-calculus) · [Softmax and Temperature](probability_stats.md#softmax-and-temperature) · [Multi-Head Attention](../03_transformers/attention.md#multi-head-attention) · **Learn more:** [NumPy einsum](https://numpy.org/doc/stable/reference/generated/numpy.einsum.html) · [NumPy broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) · [PyTorch broadcasting](https://docs.pytorch.org/docs/stable/notes/broadcasting.html)
