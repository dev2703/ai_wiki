# State Space Model Foundations
> Scope: continuous-time linear SSMs, ZOH and bilinear discretization, recurrent vs convolutional views, HiPPO memory, S4 and S4D parameterizations · **Related:** [mamba.md](mamba.md) · [linear_rnns_hybrids.md](linear_rnns_hybrids.md) · [rnn_lstm.md](../02_deep_learning/rnn_lstm.md) · [linear_algebra.md](../00_math/linear_algebra.md)

### Continuous-Time Linear State Space Models

**What:** A linear state space model (SSM) summarizes an input signal $x(t)$ in a state vector $h(t) \in \mathbb{R}^N$ that follows a linear differential equation. The output is a linear readout of the state. Eigenvalues of $A$ set how fast each part of the memory decays and oscillates.

**Why/When:** The starting point of S4, S4D, S5 and Mamba. The same equations describe filters, control systems and Kalman-filter dynamics.

**Key eq:** State matrix $A \in \mathbb{R}^{N \times N}$, input $B \in \mathbb{R}^{N \times 1}$, readout $C \in \mathbb{R}^{1 \times N}$, feedthrough $D$, eigenvalues $\lambda_i$ of $A$:

$$
\frac{dh}{dt} = A h(t) + B x(t), \qquad y(t) = C h(t) + D x(t)
$$

$$
y(t) = \int_0^t C e^{(t-s)A} B x(s) \ ds + D x(t) \quad (h(0) = 0), \qquad \mathrm{stable} \iff \mathrm{Re}(\lambda_i) \lt 0 \ \ \forall i
$$

**Example:**

```python
import numpy as np
A, B, C = np.array([[0., 1.], [-4., -0.4]]), np.array([[0.], [1.]]), np.array([[1., 0.]])  # damped spring
lam, V = np.linalg.eig(A)
tau = -1 / lam.real.max()                                          # slowest memory time constant
print(np.round(lam.real, 2).tolist(), np.round(np.abs(lam.imag), 2).tolist(), round(tau, 2))  # [-0.2, -0.2] [1.99, 1.99] 5.0
expA = lambda t: (V * np.exp(lam * t) @ np.linalg.inv(V)).real     # matrix exponential, not elementwise exp
print([round((C @ expA(t) @ B).item(), 3) for t in (0, 1, 5, 20)])  # [0.0, 0.376, -0.093, 0.008]
print(round((-C @ np.linalg.solve(A, B)).item(), 3))               # 0.25
T = np.array([[2., 1.], [1., 1.]]); Ti = np.linalg.inv(T)          # change of state basis: same system
print(np.allclose(C @ Ti @ np.linalg.solve(T @ A @ Ti, T @ B), C @ np.linalg.solve(A, B)))  # True
```

**Gotchas & Edge Cases:**

- **Letters differ between fields:** S4 and most control texts write the state as $x$ and the input as $u$. Mamba and this module use $h$ for the state and $x$ for the input. Check which one a formula means before copying it into code.
- **The sign of $A$ decides everything:** $e^{\lambda t}$ forgets only if $\mathrm{Re}(\lambda) \lt 0$. A mode with $\mathrm{Re}(\lambda) = +0.2$ grows by $e$ every 5 time units instead of shrinking.
- **Long memory and vanishing gradients share one cause:** a mode keeps $e^{-t/\tau_i}$ of its content, with $\tau_i = -1/\mathrm{Re}(\lambda_i)$. At $\tau_i = 5$ only 1.8% is left after 20 time units, and the gradient to that input shrinks by the same factor.
- **The impulse response can be negative:** complex eigenvalues oscillate, so the example weights the input from 5 time units ago by $-0.093$. An SSM kernel is not an attention distribution: weights need not be positive or sum to 1.
- **$e^{tA}$ is a matrix exponential:** `np.exp(t * A)` and `torch.exp(t * A)` act on each entry and are correct only for the diagonal vector of a diagonal $A$. Use `torch.linalg.matrix_exp` for a dense one.
- **$(A, B, C)$ is not unique:** any invertible $T$ gives the same map from $(T A T^{-1}, T B, C T^{-1})$. Do not interpret single entries of a dense $A$, and do not average the state matrices of independently trained models.
- **Diagonal is almost, but not fully, general:** nearly every matrix is diagonalizable over $\mathbb{C}$, but a Jordan block such as `[[-1, 1], [0, -1]]` is not and has a $t e^{-t}$ response. Diagonalizable matrices close to a defective one are badly conditioned.
- **The steady-state gain needs an invertible $A$:** for constant input the output settles at $(D - C A^{-1} B) x$, here 0.25. A pure integrator with $\lambda = 0$ has no steady state and grows without bound.
- **$D$ is a skip connection, not a bias:** it multiplies the current input. Papers often drop it from the equations, but the reference Mamba block (as of 2026-12) keeps a learned $D$ initialized to ones.
- **Stacking needs nonlinearities:** two linear SSMs in series are one larger linear SSM. Expressivity comes from the activations, gates and channel mixing between layers. Classic S4 also runs one single-input system per channel, so without a mixing layer channels never interact.

**See:** [Discretization with Zero-Order Hold and Bilinear Transform](#discretization-with-zero-order-hold-and-bilinear-transform) · [Eigenvalues and Eigendecomposition](../00_math/linear_algebra.md#eigenvalues-and-eigendecomposition) · [Vanishing and Exploding Gradients](../02_deep_learning/training_dynamics.md#vanishing-and-exploding-gradients) · **Learn more:** [S4](https://arxiv.org/abs/2111.00396) · [The Annotated S4](https://srush.github.io/annotated-s4/)

---

### Discretization with Zero-Order Hold and Bilinear Transform

**What:** Discretization turns the differential equation into a per-token recurrence with step size $\Delta$. Zero-order hold (ZOH) solves the equation exactly while assuming the input stays constant during each step. The bilinear (Tustin) transform uses the trapezoidal rule, which replaces the matrix exponential with a linear solve.

**Why/When:** Every SSM layer needs it. S4 uses bilinear, DSS and Mamba use ZOH for $\bar A$, and S4D works with either.

**Key eq:** Recurrence $h_t = \bar A h_{t-1} + \bar B x_t$ with $y_t = C h_t$:

```math
\begin{aligned}
\mathrm{ZOH:} \quad & \bar A = e^{\Delta A}, & \bar B &= A^{-1}(e^{\Delta A} - I) B \\
\mathrm{Bilinear:} \quad & \bar A = \left(I - \tfrac{\Delta}{2} A\right)^{-1} \left(I + \tfrac{\Delta}{2} A\right), & \bar B &= \left(I - \tfrac{\Delta}{2} A\right)^{-1} \Delta B
\end{aligned}
```

**Example:**

```python
import numpy as np
lam = -1.0                                                     # scalar A = -1, B = 1
def disc(d):
    zoh, bil, euler = np.exp(d * lam), (1 + d * lam / 2) / (1 - d * lam / 2), 1 + d * lam
    b_zoh, b_bil = np.expm1(d * lam) / lam, d / (1 - d * lam / 2)
    return [round(float(v), 4) for v in (zoh, bil, euler, b_zoh, b_bil)]
print(disc(0.1))                                               # [0.9048, 0.9048, 0.9, 0.0952, 0.0952]
print(disc(1.0))                                               # [0.3679, 0.3333, 0.0, 0.6321, 0.6667]
print(disc(4.0))                                               # [0.0183, -0.3333, -3.0, 0.9817, 1.3333]
s = np.float32(-1e-6)                                          # tiny step in FP32: subtraction loses digits
print(round(float((np.exp(s) - np.float32(1)) / s), 4), round(float(np.expm1(s) / s), 4))  # 1.0133 1.0
```

**Gotchas & Edge Cases:**

- **Never mix the two rules:** each $\bar B$ belongs to its own $\bar A$. Both matched pairs have steady-state gain 1 here, but the ZOH $\bar A$ with the bilinear $\bar B$ at $\Delta = 4$ has gain 1.358.
- **Bilinear flips sign at large steps:** for real $\lambda \lt 0$ the pole is negative once $\Delta \lvert \lambda \rvert \gt 2$, here $-0.3333$ at $\Delta = 4$. The state then alternates sign each step. As $\Delta \lvert \lambda \rvert$ grows the pole approaches $-1$ (it is $-0.961$ at 100), so a huge step rings, while under ZOH it resets the state.
- **Forward Euler can explode:** $I + \Delta A$ is unstable for real modes once $\Delta \lvert \lambda \rvert \gt 2$ (pole $-3$ at $\Delta = 4$). ZOH and bilinear map every stable $A$ to a stable $\bar A$ for any $\Delta \gt 0$.
- **Use `expm1` for $\bar B$:** $e^{\Delta \lambda} - 1$ cancels at small steps. In FP32 at $\Delta \lvert \lambda \rvert = 10^{-6}$ the naive form is 1.3% off, and in BF16 the numerator can round to exactly 0.
- **The ZOH formula fails for singular $A$:** the limit exists, but $A^{-1}$ does not. Exponentiate the block matrix `[[A, B], [0, 0]] * dt` and read $\bar A$ and $\bar B$ from the top row. For a diagonal $\lambda = 0$, use $\bar B = \Delta B$.
- **"Exact" means exact for a held input:** ZOH is exact only if $x$ is piecewise constant. Tokens have no signal between samples, so for language $\Delta$ is best read as a learned forget gate.
- **Bilinear warps frequency:** a mode at $\omega$ rotates by $2 \arctan(\omega \Delta / 2)$ per step instead of $\omega \Delta$. For $\omega = 2$ and $\Delta = 1$ that is 1.571 rad instead of 2.
- **Textbook Tustin also changes $C$ and $D$:** S4 keeps $\bar C = C$ and puts the whole input term in $\bar B$. Control libraries usually return the full four-matrix version, so their output does not match an S4 implementation term by term.
- **Rescale $\Delta$ when the sampling rate changes:** at half the sampling frequency, double $\Delta$. S4 reached 96.3% on Speech Commands at half frequency this way without retraining. Weights learned on discrete tokens have no such time axis.
- **The choice is usually minor for accuracy:** the S4D ablations found little difference between the two rules. Pick by structure: ZOH is cheap for diagonal $A$, while bilinear needs only a solve and suits S4's low-rank form.

**See:** [Mamba Training Stability, Initialization, and Discretization Tricks](mamba.md#mamba-training-stability-initialization-and-discretization-tricks) · [Linear Systems, Least Squares, and Pseudoinverse](../00_math/linear_algebra.md#linear-systems-least-squares-and-pseudoinverse) · [Structured State Spaces with S4 and S4D](#structured-state-spaces-with-s4-and-s4d) · **Learn more:** [Zero-order hold](https://en.wikipedia.org/wiki/Zero-order_hold) · [Bilinear transform](https://en.wikipedia.org/wiki/Bilinear_transform) · [S4D](https://arxiv.org/abs/2206.11893)

---

### Recurrent vs Convolutional Duality

**What:** A discrete SSM with fixed parameters can run in two equivalent ways. The recurrence updates a constant-size state one token at a time. Unrolling it gives a causal convolution with one long kernel, which an FFT applies to the whole sequence at once.

**Why/When:** S4-style models train with the convolution and generate with the recurrence. Input-dependent models such as Mamba lose the convolution and use a scan instead.

**Key eq:** Zero initial state, sequence length $L$, kernel $K$:

$$
h_t = \bar A h_{t-1} + \bar B x_t, \qquad y_t = C h_t = \sum_{j=0}^{t} K_j x_{t-j}, \qquad K_j = C \bar A^{j} \bar B
$$

$$
y = \mathrm{iFFT}\left(\mathrm{FFT}_{n}(K) \odot \mathrm{FFT}_{n}(x)\right)_{0:L}, \qquad n \ge 2L - 1
$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(0); L, N = 1024, 4
A = np.exp(-np.array([0.001, 0.01, 0.1, 1.0])); B, C, x = np.ones(N), rng.normal(size=N), rng.normal(size=L)
h, rec = np.zeros(N), []
for u in x: h = A * h + B * u; rec.append(C @ h)              # recurrence: O(N) memory
K = (A ** np.arange(L)[:, None] * B) @ C                      # kernel K_j = C A^j B, shape [L]
fft = lambda n: np.fft.irfft(np.fft.rfft(K, n) * np.fft.rfft(x, n), n)[:L]
print(bool(np.abs(fft(2 * L) - rec).max() < 1e-10))           # True
print(round(float(np.abs(fft(L) - rec).max()), 2))            # 4.3
```

**Gotchas & Edge Cases:**

- **Missing zero padding leaks the future:** an FFT of length $L$ computes a circular convolution, so late tokens wrap around into early outputs. The example's worst error is 4.3. Pad to at least $2L - 1$, or $2L$ in practice.
- **`F.conv1d` is cross-correlation:** PyTorch does not flip the kernel. Pass `K.flip(-1)` with left padding $L - 1$. Skipping the flip gives a wrong result (maximum error 4.51 on this data) with the right shape.
- **Time-invariance is required:** the kernel exists only if $\bar A, \bar B, C$ are the same at every step. Once $\Delta_t$ depends on the token, each output has its own weights and the FFT shortcut is gone.
- **Index conventions shift by one:** here $h_t$ already includes $x_t$, so $K_0 = C \bar B$. Many textbooks use $h_{t+1} = \bar A h_t + \bar B x_t$, where the first kernel entry is $D$ and $C \bar B$ comes one step later. Mixing them delays the output by one token or leaks the target.
- **The convolution returns no state:** to generate after a prompt processed by FFT, you still need $h_L$. Run the recurrence or a scan over the prompt, or compute the final state separately.
- **A nonzero initial state adds a term:** the kernel form assumes $h_{-1} = 0$. For chunked inputs add $C \bar A^{t+1} h_{-1}$, or context from earlier chunks is dropped silently.
- **Do not decode with the convolution:** recomputing or extending a length $L$ convolution costs work that grows with the context for each token. The recurrence costs a fixed amount per token.
- **Building the kernel can dominate:** repeated multiplication by a dense $\bar A$ costs $O(N^2 L)$. S4 uses a Cauchy kernel and S4D a Vandermonde product to avoid it.
- **Truncation is not always negligible:** a pole at 0.999 has decayed to 7.6e-8 after 16,384 steps, but only to 0.36 after 1,024. Slow modes still carry weight at the end of a short kernel.
- **Run the FFT in FP32:** with FP32 inputs the example's maximum error is about 1e-6. BF16 has no FFT support in PyTorch, and FP16 works only on some GPUs with power-of-2 lengths. Disable autocast around this block.

**See:** [Hardware-Aware Parallel Associative Scan](mamba.md#hardware-aware-parallel-associative-scan) · [Vanilla RNN and BPTT](../02_deep_learning/rnn_lstm.md#vanilla-rnn-and-bptt) · [Special Matrices](../00_math/linear_algebra.md#special-matrices) · **Learn more:** [S4](https://arxiv.org/abs/2111.00396) · [The Annotated S4](https://srush.github.io/annotated-s4/) · [S5](https://arxiv.org/abs/2208.04933)

---

### HiPPO Matrix and Long-Range Memory Initialization

**What:** HiPPO derives state matrices whose state holds the coefficients of the best polynomial approximation of the input history. The scaled Legendre version (LegS) weights all past time equally. S4 uses the LegS matrix, without its time scaling, to initialize a learnable SSM.

**Why/When:** Initialization of S4, S4D, DSS and S5, and the clearest example of a fixed-size state that provably summarizes a growing history.

**Key eq:** Indices $n, k = 0, \dots, N - 1$, with the sign convention of the HiPPO paper:

```math
A_{nk} = \begin{cases} \sqrt{(2n+1)(2k+1)} & n \gt k \\ n + 1 & n = k \\ 0 & n \lt k \end{cases}, \qquad B_n = \sqrt{2n + 1}
```

$$
\mathrm{LegS:} \ \frac{dc}{dt} = -\frac{1}{t} A c + \frac{1}{t} B f(t), \qquad \mathrm{S4 \ init:} \ \frac{dh}{dt} = -A h + B x(t)
$$

**Example:**

```python
import numpy as np
from numpy.polynomial.legendre import legval
f = lambda s: np.sin(6 * s) + s                                 # history on [0, 1], fed online
def rmse(N, L=2000):
    r, I = np.sqrt(2 * np.arange(N) + 1), np.eye(N)
    A, c = np.tril(np.outer(r, r), -1) + np.diag(np.arange(N) + 1), np.zeros(N)
    for k in range(1, L + 1):                                   # bilinear step; dt / t = 1 / k
        c = np.linalg.solve(I + A / (2 * k), (I - A / (2 * k)) @ c + r * f(k / L) / k)
    s = np.linspace(0, 1, 201)
    return round(float(np.sqrt(np.mean((legval(2 * s - 1, c * r) - f(s)) ** 2))), 4)
print([(N, rmse(N)) for N in (2, 4, 8, 16)])                    # [(2, 0.4174), (4, 0.0602), (8, 0.0006), (16, 0.0006)]
```

**Gotchas & Edge Cases:**

- **The minus sign moves between papers:** HiPPO defines $A$ with positive entries and writes $-\frac{1}{t} A c$. S4 folds the minus into the matrix. Using the positive matrix directly as $\frac{dh}{dt} = A h$ gives growth rates of $1, 2, \dots, N$.
- **S4 does not implement LegS:** dropping $1/t$ makes the system time-invariant and changes what it remembers. Its basis functions become $\sqrt{2n+1} \ e^{-t} P_n(2e^{-t} - 1)$ with $P_n$ the Legendre polynomials. That is exponentially fading memory, not uniform weight over all history.
- **LegS has no step size:** its discrete update depends only on $1/k$, so stretching the input in time does not change the coefficients. The sliding-window variant LegT has a window length to tune, and S4 has $\Delta$.
- **Start the counter at 1:** the update divides by $k$. Zero-based loops divide by zero, and resuming a stream with $k$ reset to 1 lets the next few samples swamp the stored history. Save $k$ together with the state.
- **More states do not fix step error:** the error stops at 0.0006 for $N \ge 8$ because 2,000 discretization steps are the limit. At $N = 16$ it falls to 6e-5 with 20,000 steps.
- **Sharp events are blurred:** for a step function the RMSE is still 0.071 at $N = 32$ and 0.051 at $N = 64$, with maximum error near 0.5 at the jump. A polynomial summary is not verbatim recall of a token.
- **Explicit Euler is fragile here:** the eigenvalues of $-A$ are $-1, \dots, -N$, so the time-invariant system needs $\Delta \lt 2/N$ under forward Euler. Use ZOH or bilinear.
- **Do not diagonalize it directly:** the matrix is far from normal and its eigenvectors are exponentially ill-conditioned in $N$. The [S4 card](#structured-state-spaces-with-s4-and-s4d) shows the fix.
- **It is an initialization, and it matters:** in S4's sequential CIFAR-10 ablation all trained initializations reached perfect training accuracy, but validation accuracy differed by over 15%. Reusing the structure with random values did not recover the gain.
- **Selective models need it less:** Mamba's ablation got perplexity 8.71 from the simple real diagonal $-(n+1)$ and 9.16 from a complex S4D-style one. HiPPO results on signals do not carry over to language automatically.

**See:** [Structured State Spaces with S4 and S4D](#structured-state-spaces-with-s4-and-s4d) · [Xavier and He Initialization](../02_deep_learning/training_dynamics.md#xavier-and-he-initialization) · [Orthogonal Projections](../00_math/linear_algebra.md#orthogonal-projections) · **Learn more:** [HiPPO](https://arxiv.org/abs/2008.07669) · [S4](https://arxiv.org/abs/2111.00396)

---

### Structured State Spaces with S4 and S4D

**What:** S4 makes HiPPO-initialized SSMs fast by writing $A$ as a normal matrix plus a rank-1 term, which a unitary change of basis turns into diagonal plus rank-1. S4D drops the rank-1 term and keeps only a complex diagonal. Both train through the convolution kernel.

**Why/When:** Long signals such as audio, sensor data and the Long Range Arena, and the parameterization that DSS, S5 and Mamba simplify further.

**Key eq:** Here $A$ already includes the minus sign, and $\lambda_n$ are the diagonal entries kept from $N/2$ conjugate pairs:

$$
A = S - P P^\top, \quad P_n = \sqrt{n + \tfrac{1}{2}}, \quad S + S^\top = -I, \qquad K_j = 2 \ \mathrm{Re} \sum_{n=0}^{N/2-1} C_n \bar B_n e^{j \Delta \lambda_n} \ (\mathrm{S4D, \ ZOH})
$$

$$
\mathrm{S4D \ Lin:} \ \lambda_n = -\tfrac{1}{2} + i \pi n, \qquad \mathrm{S4D \ Inv:} \ \lambda_n = -\tfrac{1}{2} + i \frac{N}{\pi} \left(\frac{N}{2n + 1} - 1\right)
$$

**Example:**

```python
import numpy as np
def split(N):
    r = np.sqrt(2 * np.arange(N) + 1)
    A = -(np.tril(np.outer(r, r), -1) + np.diag(np.arange(N) + 1.0))    # HiPPO, minus sign included
    S = A + np.outer(r, r) / 2                                          # add P P^T with P = r / sqrt(2)
    lam, U = np.linalg.eig(S); W = np.linalg.eig(A)[1]
    skew = bool(np.allclose(S + S.T, -np.eye(N)))                       # -I/2 plus skew part, so S is normal
    return f"{skew} {lam.real.mean():.2f} {lam.imag.max():.1f} | cond {np.linalg.cond(U):.1f} vs {np.linalg.cond(W):.0e}"
print(split(8))                                                         # True -0.50 19.9 | cond 1.0 vs 8e+04
print(split(16))                                                        # True -0.50 81.0 | cond 1.0 vs 8e+10
```

**Gotchas & Edge Cases:**

- **The rank-1 correction is what makes it stable:** the eigenvectors of $A$ itself have condition number 8e+04 at $N = 8$ and 8e+10 at $N = 16$, already useless in FP32. Those of $S$ have condition number 1.0. Diagonalize $S$, not $A$.
- **$S$ and $A$ have different eigenvalues:** $A$ has $-1, \dots, -N$, while every eigenvalue of $S$ has real part exactly $-1/2$ and a spread of frequencies. S4D uses the second set.
- **S4D is an approximation, not a rewrite:** removing $P P^\top$ changes the kernel at finite $N$ and matches S4's basis only as $N \to \infty$. In practice the accuracy is close and the code is a few lines.
- **Keep the real part negative by construction:** unconstrained training can push $\mathrm{Re}(\lambda_n)$ above 0, and the kernel then blows up. Use $\mathrm{Re}(\lambda_n) = -e^{a_n}$ or another map to negative values. For S4 the low-rank factors must also be tied, $P P^\ast$ rather than separate $P Q^\ast$.
- **Conjugate pairs need the factor 2:** implementations store $N/2$ complex modes and return $2 \ \mathrm{Re}(\cdot)$. Forgetting it halves the kernel, and `N=64` may mean 64 real or 32 complex states depending on the code.
- **High modes alias:** S4D-Lin has frequency $\pi n$, so modes with $n \Delta \gt 1$ exceed the Nyquist limit. At $\Delta = 0.1$ that is every mode above $n = 10$.
- **A materialized Vandermonde matrix is large:** 32 modes, length 16,384 and 256 channels in complex64 take 1.0 GiB. Use a chunked or custom kernel, or recompute it in the backward pass.
- **Complex parameters need special handling:** BF16 has no complex type, so keep this block in FP32 (complex64). Check that weight decay, clipping and optimizers treat real and imaginary parts as intended.
- **SSM parameters want a smaller learning rate:** S4 capped the starting rate for $\Lambda, P, B, C, \Delta$ at 0.001 on Long Range Arena. One rate for all parameters is a common reason a reimplementation underperforms.
- **Quote the right Path-X number:** S4's introduction says 88% and its results table lists 96.35% for the updated model. Long Range Arena scores also do not predict language-model quality.

**See:** [HiPPO Matrix and Long-Range Memory Initialization](#hippo-matrix-and-long-range-memory-initialization) · [Recurrent vs Convolutional Duality](#recurrent-vs-convolutional-duality) · [Input-Dependent Selection in Mamba](mamba.md#input-dependent-selection-in-mamba) · **Learn more:** [S4](https://arxiv.org/abs/2111.00396) · [S4D](https://arxiv.org/abs/2206.11893) · [DSS](https://arxiv.org/abs/2203.14343) · [S5](https://arxiv.org/abs/2208.04933)
