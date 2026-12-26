# Normalizing Flows and Energy-Based Models
> Scope: change of variables, coupling flows (RealNVP, Glow), continuous flows with Hutchinson trace, energy-based models and partition functions, contrastive divergence and score matching · **Related:** [README.md](README.md) · [diffusion.md](diffusion.md) · [flow_matching.md](flow_matching.md) · [autoencoders_vae.md](autoencoders_vae.md) · [gans.md](gans.md)

### Change of Variables and Normalizing Flows

**What:** A normalizing flow is an invertible, differentiable map between data $x$ and a simple base variable $z$. The change-of-variables formula gives the exact density of $x$: the base density at $z$ times a Jacobian determinant that accounts for how the map stretches volume. Layers compose by adding log-determinants.

**Why/When:** Exact likelihood and density estimation, flexible VAE posteriors, simulation-based inference, and the mathematical base for continuous flows and flow matching.

**Key eq:** Density direction $z = f(x)$, sampling direction $x = g(z) = f^{-1}(z)$, dimension $D$, layers $f = f_L \circ \dots \circ f_1$ with $h_0 = x$:

$$
\log p_X(x) = \log p_Z(f(x)) + \log \left\lvert \det \frac{\partial f(x)}{\partial x} \right\rvert = \log p_Z(z) - \log \left\lvert \det \frac{\partial g(z)}{\partial z} \right\rvert
$$

$$
\log \left\lvert \det \frac{\partial f}{\partial x} \right\rvert = \sum_{l=1}^{L} \log \left\lvert \det \frac{\partial h_l}{\partial h_{l-1}} \right\rvert, \qquad \mathrm{bits/dim} = \frac{-\log p_X(x)}{D \log 2}
$$

**Example:**

```python
import math, torch
from torch.distributions import MultivariateNormal as MVN
A, b, I = torch.tensor([[2.0, 0.0], [1.0, 0.5]]), torch.tensor([1.0, -1.0]), torch.eye(2)
x = torch.tensor([2.0, 0.5])                                   # sampling direction: x = A z + b
z = torch.linalg.solve(A, x - b)                               # density direction: z = f(x)
base, logdet = MVN(torch.zeros(2), I).log_prob(z), torch.linalg.slogdet(A)[1]   # log|det dx/dz|
print(round(MVN(b, A @ A.T).log_prob(x).item(), 4), round((base - logdet).item(), 4))  # -3.9629 -3.9629
A[1, 1] = 3.0; z = torch.linalg.solve(A, x - b); base = MVN(torch.zeros(2), I).log_prob(z)
ld = torch.linalg.slogdet(A)[1]
print([round(v.item(), 4) for v in (MVN(b, A @ A.T).log_prob(x), base - ld, base + ld)])  # [-3.8102, -3.8102, -0.2267]
bpd = lambda nll_nats, dims, levels=256: nll_nats / (dims * math.log(2)) + math.log2(levels)
print(bpd(0.0, 3072), round(bpd(-9581.0, 3072), 2))  # 8.0 3.5
```

**Gotchas & Edge Cases:**

- **The sign depends on the direction:** add the log-determinant of data to noise, subtract that of noise to data. With the wrong sign the example reports -0.2267 instead of -3.8102, a better-looking number that rewards the model for expanding volume without limit.
- **Test with a map whose determinant is not 1:** the first matrix has determinant 1, so either sign passes the check. Compare against a known Gaussian with a non-unit determinant.
- **Never compute `det` and then `log`:** for a 200×200 matrix $0.5 I$, `det` underflows to 0.0 in FP32, while `slogdet` returns -138.63. Prefer layers whose log-determinant is a plain sum.
- **Dequantize integer data:** a continuous density on discrete pixels can place infinite spikes on the 256 levels. Add uniform noise in $[0, 1)$ to raw pixels, which makes the result a lower bound on a discrete likelihood.
- **Rescaling pixels costs 8 bits:** a uniform density on data scaled to $[0, 1]$ has log density 0 but is 8.0 bits/dim for 256 levels. Forgetting this offset gives impossibly good or negative scores.
- **Positive log density is normal:** 3.5 bits/dim on a 3072-dimensional image corresponds to a log density of about +9581 nats on $[0, 1]$ data. Densities, unlike probabilities, can exceed 1.
- **Preprocessing has a Jacobian too:** RealNVP models logits of slightly shrunk pixels ($\alpha_{\mathrm{logit}} = 0.05$) and includes that transform in the reported bits/dim. Leaving it out makes models incomparable.
- **Dimension cannot change:** $z$ has as many entries as $x$, so there is no compression. Data on a lower-dimensional manifold has no density in the full space, and the likelihood diverges as the flow squeezes onto it.
- **Topology is preserved:** a smooth invertible map cannot split one Gaussian into two disconnected pieces. Flows leave thin bridges of density between modes and need extreme Jacobians to thin them.
- **High likelihood is not in-distribution:** image flows trained on CIFAR-10 are known to assign higher likelihood to SVHN. Do not use raw log-likelihood as an anomaly score without a reference model.

**See:** [Trace, Determinant, and Invertibility](../00_math/linear_algebra.md#trace-determinant-and-invertibility) · [Jacobian and Matrix Calculus](../00_math/calculus_autodiff.md#jacobian-and-matrix-calculus) · [Differential Entropy](../00_math/information_theory.md#differential-entropy) · [Coupling Layers, RealNVP, and Glow](#coupling-layers-realnvp-and-glow) · **Learn more:** [Flow-based Deep Generative Models (Lil'Log)](https://lilianweng.github.io/posts/2018-10-13-flow-models/) · [Density Estimation using Real NVP](https://arxiv.org/abs/1605.08803) · [Do Deep Generative Models Know What They Don't Know? (arXiv:1810.09136)](https://arxiv.org/abs/1810.09136)

---

### Coupling Layers, RealNVP, and Glow

**What:** A coupling layer leaves half the variables unchanged and uses them to predict a scale and shift for the other half. The Jacobian is triangular, so its log-determinant is a sum, and the inverse needs no network inversion. RealNVP alternates the halves; Glow adds actnorm and learned invertible 1×1 convolutions.

**Why/When:** Flows that need fast exact likelihood and fast one-pass sampling, and invertible blocks in memory-saving networks.

**Key eq:** Split $x = (x_a, x_b)$, networks $s$ and $t$, and a Glow 1×1 convolution with $c \times c$ matrix $W$ on an $h \times w$ grid:

$$
y_a = x_a, \qquad y_b = x_b \odot e^{s(x_a)} + t(x_a), \qquad x_b = (y_b - t(y_a)) \odot e^{-s(y_a)}
$$

$$
\log \left\lvert \det \frac{\partial y}{\partial x} \right\rvert = \sum_j s_j(x_a), \qquad \log \left\lvert \det \frac{\partial \mathrm{conv}_{1 \times 1}}{\partial x} \right\rvert = h w \log \lvert \det W \rvert
$$

**Example:**

```python
import torch
torch.manual_seed(0); H, U = torch.randn(2, 8), torch.randn(8, 4)
net = lambda a: (torch.tanh(a @ H) @ U).chunk(2, -1)            # arbitrary network, never inverted
def fwd(x): a, b = x.chunk(2, -1); s, t = net(a); s = 2 * torch.tanh(s); return torch.cat([a, b * s.exp() + t], -1), s.sum(-1)
def inv(y): a, b = y.chunk(2, -1); s, t = net(a); s = 2 * torch.tanh(s); return torch.cat([a, (b - t) * (-s).exp()], -1)
x = torch.randn(4); y, ld = fwd(x)
J = torch.autograd.functional.jacobian(lambda v: fwd(v)[0], x)
print(round(ld.item(), 4), round(torch.linalg.slogdet(J)[1].item(), 4), J[:2, 2:].abs().max().item())  # 0.71 0.71 0.0
print((inv(y) - x).abs().max().item() < 1e-6, torch.equal(y[:2], x[:2]))  # True True
W = torch.linalg.qr(torch.randn(3, 3))[0] * 1.1; h, w = 4, 4    # Glow 1x1 conv on a [3, 4, 4] tensor
K = torch.kron(W.contiguous(), torch.eye(h * w))
print(round((h * w * torch.linalg.slogdet(W)[1]).item(), 4), round(torch.linalg.slogdet(K)[1].item(), 4))  # 4.5749 4.5749
```

**Gotchas & Edge Cases:**

- **One layer changes only half the variables:** the first half passes through untouched, as the example confirms. Swap, permute or mix channels between layers, or part of the input never gets transformed.
- **Keep the spatial factor:** the 1×1 convolution contributes $h w \log \lvert \det W \rvert$, not one log-determinant. Dropping the factor of 16 in the example changes the bits/dim but raises no error.
- **Bound the scale:** an unbounded $e^{s}$ overflows quickly. Even with $s$ limited to $\pm 2$, 32 layers with alternating halves update each value 16 times and can scale it by $e^{32}$, about $7.9 \times 10^{13}$. Use `tanh` with a learned factor, or a sigmoid.
- **Glow's code differs from its formula:** the released code uses `sigmoid(h + 2)` for the scale instead of an exponential, and shifts before scaling. That scale is always below 1, so expansion must come from actnorm and the 1×1 convolutions.
- **Exact inverses are not exact in floating point:** with $s = -10$ the FP32 round trip has a maximum error of a few thousandths, because the shift swamps the scaled value. BF16 already loses roughly 0.05 to 0.1 at $s = -2$, so keep coupling arithmetic and log-determinants in FP32.
- **The inner network must be deterministic:** dropout or BatchNorm batch statistics make $s$ and $t$ differ between forward and inverse. RealNVP's own batch norm is a flow layer with its own log-determinant term.
- **Actnorm initializes from data:** the first batch sets scale and bias. Run it on a real batch, sync it across devices, and mark it as done when loading a checkpoint so it is not repeated.
- **A learned $W$ can approach singular:** Glow starts from a random rotation with log-determinant 0 and can use an LU form that makes the determinant cost $O(c)$. Without it, watch for a very negative `slogdet`.
- **Zero-initialize the last layer:** starting $s$ and $t$ at 0 makes each coupling an identity. Random outputs in dozens of layers usually diverge in the first steps.
- **Samples are often drawn at reduced temperature:** Glow uses about 0.7 for its figures. Likelihood is computed at temperature 1, so good pictures and good bits/dim describe different settings.

**See:** [Change of Variables and Normalizing Flows](#change-of-variables-and-normalizing-flows) · [Special Matrices](../00_math/linear_algebra.md#special-matrices) · [Batch Normalization](../02_deep_learning/regularization_norm.md#batch-normalization) · [Residual Connections and Highway Paths](../02_deep_learning/training_dynamics.md#residual-connections-and-highway-paths) · **Learn more:** [Density Estimation using Real NVP](https://arxiv.org/abs/1605.08803) · [Glow](https://arxiv.org/abs/1807.03039)

---

### Continuous Normalizing Flows and Hutchinson Trace

**What:** A continuous normalizing flow (CNF) moves samples along an ODE with a learned velocity $v_\theta(z, t)$. The log-density then changes by the negative trace of the velocity Jacobian, so no determinant or special architecture is needed. Hutchinson's estimator replaces the trace with one random vector-Jacobian product.

**Why/When:** FFJORD-style likelihood training, and likelihood evaluation of diffusion and flow-matching models through their probability-flow ODE.

**Key eq:** Base sample at $t = 0$, data at $t = 1$, probe $\xi$ with zero mean and identity covariance:

$$
\frac{dz}{dt} = v_\theta(z, t), \qquad \log p_1(z(1)) = \log p_0(z(0)) - \int_0^1 \mathrm{Tr} \left( \frac{\partial v_\theta}{\partial z} \right) dt
$$

$$
\mathrm{Tr}(A) = \mathbb{E}_{\xi}[\xi^\top A \xi], \qquad \mathrm{Var}_{\mathrm{Rad}} = 2 \sum_{i \neq j} S_{ij}^2, \qquad \mathrm{Var}_{\mathrm{Gauss}} = 2 \Vert S \Vert_F^2, \qquad S = \frac{A + A^\top}{2}
$$

**Example:**

```python
import torch
torch.manual_seed(0)
A = torch.tensor([[-1.0, 2.0, 0.0], [0.0, 0.5, 1.0], [1.0, 0.0, -0.3]])      # dz/dt = A z on t in [0, 1]
print(round(A.trace().item(), 4), round(torch.linalg.slogdet(torch.matrix_exp(A))[1].item(), 4))  # -0.8 -0.8
n = 200_000
rad, gau = torch.randint(0, 2, (n, 3)) * 2.0 - 1, torch.randn(n, 3)          # both have identity covariance
est = [(v @ A * v).sum(1) for v in (rad, gau)]                              # v^T A v by one VJP each
print([(round(e.mean().item(), 2), round(e.var().item(), 1)) for e in est])  # [(-0.8, 6.0), (-0.79, 8.7)]
S = (A + A.T) / 2; off = S - torch.diag(S.diag())
print(round(2 * off.square().sum().item(), 2), round(2 * S.square().sum().item(), 2))  # 6.0 8.68
```

**Gotchas & Edge Cases:**

- **Expansion lowers density:** the minus sign belongs to integration from base to data. In the example the trace is -0.8, so volume shrinks and the log-density rises by 0.8. When you integrate from data back to noise, track the sign of $dt$ as well.
- **Know which end is data:** FFJORD and most flow-matching code put data at the end of time. DDPM-style diffusion puts data at $t = 0$, so the same integral has the opposite orientation.
- **Rademacher probes have lower variance:** 6.0 against 8.7 for Gaussian probes here, because the diagonal contributes nothing. If the Jacobian is diagonal, a single Rademacher probe is exact.
- **Fix the probe during one solve:** resampling $\xi$ at every step makes the ODE right-hand side random, so an adaptive solver sees noise as error and shrinks its steps. Draw a new probe for each solve.
- **Unbiased in log-density only:** exponentiating a noisy estimate is biased upward by Jensen. With one Rademacher probe on the example matrix, the mean of $e^{-\xi^\top A \xi}$ is about 8.8 against a true value of 2.23; with a Gaussian probe the expectation diverges here. Average in log space, and use many probes for reported likelihoods.
- **Function evaluations grow during training:** the dynamics get more complex and the solver takes more steps. FFJORD notes that this can become prohibitive, and that weight decay reduces it at a small cost in quality.
- **Solver tolerance is part of the model:** likelihoods from a loose tolerance are wrong, not just noisy. `torchdiffeq` defaults to `rtol=1e-7`, which is below FP32 machine epsilon (about 1.2e-7), so set a tolerance that matches your dtype.
- **The adjoint method is not free of error:** it saves memory by re-solving the state backward, but that trajectory can drift from the forward one. Backpropagate through a fixed-step solver when memory allows.
- **Use smooth activations:** training the likelihood differentiates the Jacobian again. With ReLU the trace is piecewise constant in $z$, so it jumps along the path and its gradient ignores how activation patterns move. Use `tanh`, `softplus` or SiLU.
- **Flow matching skips the trace in training:** it regresses the velocity directly without solving the ODE. The trace is then only needed when you evaluate likelihood.

**See:** [Conditional Flow Matching Objective](flow_matching.md#conditional-flow-matching-objective) · [Score-Based SDEs and Probability Flow ODE](diffusion.md#score-based-sdes-and-probability-flow-ode) · [Trace, Determinant, and Invertibility](../00_math/linear_algebra.md#trace-determinant-and-invertibility) · [Forward vs Reverse-Mode Autodiff](../00_math/calculus_autodiff.md#forward-vs-reverse-mode-autodiff) · **Learn more:** [FFJORD](https://arxiv.org/abs/1810.01367) · [Neural Ordinary Differential Equations](https://arxiv.org/abs/1806.07366)

---

### Energy-Based Models and Partition Functions

**What:** An energy-based model (EBM) assigns a scalar energy $E_\theta(x)$ to each input, and low energy means high probability. Any network with one output works, but turning energies into probabilities needs the partition function $Z_\theta$, an integral over all inputs that is intractable in high dimensions.

**Why/When:** Out-of-distribution scoring, composing constraints by adding energies, Boltzmann machines, and the origin of score-based generative models.

**Key eq:** Model, likelihood gradient, and one Langevin step with step size $\eta_L$ and $\xi_k \sim \mathcal{N}(0, I)$:

$$
p_\theta(x) = \frac{e^{-E_\theta(x)}}{Z_\theta}, \qquad Z_\theta = \int e^{-E_\theta(x)} dx, \qquad \nabla_\theta \log p_\theta(x) = -\nabla_\theta E_\theta(x) + \mathbb{E}_{x^{\prime} \sim p_\theta}[\nabla_\theta E_\theta(x^{\prime})]
$$

$$
\nabla_x \log p_\theta(x) = -\nabla_x E_\theta(x), \qquad x_{k+1} = x_k - \frac{\eta_L}{2} \nabla_x E_\theta(x_k) + \sqrt{\eta_L} \xi_k
$$

**Example:**

```python
import torch
torch.manual_seed(0); torch.set_default_dtype(torch.float64)
x = torch.linspace(-4, 4, 4001); dx = x[1] - x[0]; th = torch.tensor(1.0, requires_grad=True)
E = lambda y, t: t * (y**2 - 1) ** 2                              # double well, th acts as inverse temperature
logZ = torch.logsumexp(-E(x, th), 0) + dx.log(); p = (-E(x, th) - logZ).exp().detach() * dx
x0 = torch.tensor(0.5); g, = torch.autograd.grad(-E(x0, th) - logZ, th)
manual = -(x0**2 - 1) ** 2 + (p * (x**2 - 1) ** 2).sum()          # data term plus model expectation
print([round(v.item(), 4) for v in (logZ, g, manual)])  # [0.6799, -0.1452, -0.1452]
def ula(eta, noise, y=torch.zeros(50_000), n=400):                # E(y) = y^2 / 2, true variance 1
    for _ in range(n): y = y - eta / 2 * y + noise * torch.randn_like(y)
    return round(y.var().item(), 2)
print(ula(0.1, 0.1**0.5), ula(1.0, 1.0), ula(0.1, 0.1))  # 1.03 1.34 0.1
```

**Gotchas & Edge Cases:**

- **Dropping the second gradient term collapses the model:** lowering energy on data alone is solved by lowering it everywhere. The term from model samples pushes energy up where the model puts mass, and the grid example confirms that both terms together match autograd.
- **Energies have no absolute zero:** adding a constant to $E_\theta$ changes nothing. Raw energies cannot be compared across models or checkpoints, and they drift during training, so IGEBM adds a small L2 penalty on energy values.
- **$Z_\theta$ may not exist:** a bounded energy, such as one from a final `tanh`, integrates to infinity over all of $\mathbb{R}^D$. Restrict $x$ to a bounded box or add a confining term such as $\Vert x \Vert^2 / 2$.
- **Step size and noise are tied:** a gradient step of $\eta_L / 2$ needs noise with standard deviation $\sqrt{\eta_L}$. In the example, step 0.1 with noise 0.1 samples variance 0.1 instead of 1, which is the same as running at temperature 0.1. Some papers write step $\epsilon_L^2 / 2$ with noise $\epsilon_L$ instead, so check before mixing constants.
- **Practical EBMs often break that rule:** IGEBM uses step size 10 with noise 0.005. If that step is $\eta_L$, the matching noise would be about 3.16. Samples then come from a much colder distribution, so they are not draws from $p_\theta$.
- **Unadjusted Langevin is biased:** for a unit Gaussian the stationary variance is $1 / (1 - \eta_L / 4)$, so step 1.0 gives 1.33 in theory and 1.34 in the simulation above. Reduce the step size or add a Metropolis correction.
- **Chains do not mix between far modes:** short chains keep the mode of their starting point. A replay buffer with some fresh noise helps, but it does not certify coverage.
- **Avoid BatchNorm in the energy network:** it makes the energy of one sample depend on the others, and IGEBM reports that normalization layers in general hurt sampling. Spectral normalization on the weights is the usual choice.
- **Two gradients, two graphs:** sampling needs $\nabla_x E$ and training needs $\nabla_\theta E$. Detach the final samples and disable parameter gradients while sampling, or memory grows with the number of steps.
- **The logged loss is not a likelihood:** the difference between real and sampled energies omits $\log Z_\theta$ and hovers near 0 when training works. Track sample quality or an estimate of $\log Z_\theta$ instead.

**See:** [Log-Space Arithmetic and Log-Sum-Exp](../00_math/calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) · [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · [Monte Carlo and Importance Sampling](../00_math/probability_stats.md#monte-carlo-and-importance-sampling) · [Spectral Normalization and GAN Stabilization](gans.md#spectral-normalization-and-gan-stabilization) · **Learn more:** [Implicit Generation and Modeling with EBMs (IGEBM)](https://arxiv.org/abs/1903.08689) · [How to Train Your Energy-Based Models](https://arxiv.org/abs/2101.03288)

---

### Contrastive Divergence and Score Matching Foundations

**What:** Both methods train unnormalized models without computing the partition function. Contrastive divergence ($\mathrm{CD}_ k$) replaces model samples with $k$ MCMC steps started at the data. Score matching fits $s_\theta(x) = \nabla_x \log p(x)$, where the constant vanishes, and denoising score matching turns that into regression on added noise.

**Why/When:** Boltzmann machines and EBM training, and the direct foundation of diffusion models, whose noise prediction is a rescaled score.

**Key eq:** CD ascent direction on log-likelihood, with chain sample $x^{(k)}$ after $k$ steps; noisy input $\tilde x = x + \sigma \xi$ with $\xi \sim \mathcal{N}(0, I)$; the last relation links to noise prediction $\epsilon_\theta$ when $\tilde x$ has noise scale $\sigma$:

$$
\nabla_\theta^{\mathrm{CD}} = -\mathbb{E}_{p_d}[\nabla_\theta E_\theta(x)] + \mathbb{E}[\nabla_\theta E_\theta(x^{(k)})], \qquad \mathcal{J}_{\mathrm{SM}} = \mathbb{E}_{p_d} \left[ \frac{1}{2} \Vert s_\theta(x) \Vert_2^2 + \mathrm{Tr}(\nabla_x s_\theta(x)) \right]
$$

$$
\mathcal{J}_{\mathrm{DSM}} = \frac{1}{2} \mathbb{E}_{x, \tilde x} \left\Vert s_\theta(\tilde x, \sigma) + \frac{\tilde x - x}{\sigma^2} \right\Vert_2^2, \qquad s_\theta(\tilde x, \sigma) = -\frac{\epsilon_\theta(\tilde x, \sigma)}{\sigma}
$$

**Example:**

```python
import torch
torch.manual_seed(0); x = torch.randn(1_000_000)                  # data N(0, 1), true score is -x
def dsm(sig):                                                     # least-squares fit of s(x~) = a x~
    xt = x + sig * torch.randn_like(x); target = -(xt - x) / sig**2
    a = (xt * target).mean() / (xt**2).mean(); return round(a.item(), 2), round((a * xt - target).square().mean().item(), 1)
print([dsm(s) for s in (1.0, 0.5, 0.1)])  # [(-0.5, 0.5), (-0.8, 3.2), (-0.97, 99.0)]
print([round(-1 / (1 + s**2), 2) for s in (1.0, 0.5, 0.1)])  # [-0.5, -0.8, -0.99]
th, rho = 2.0, 0.9                                                # E = th x^2 / 2; exact kernel, stationary var 1/th
def cd(k, y=x):
    for _ in range(k): y = rho * y + ((1 - rho**2) / th) ** 0.5 * torch.randn_like(y)
    return round((-(x**2).mean() / 2 + (y**2).mean() / 2).item(), 3)
print([cd(k) for k in (1, 5, 50)], -0.5 + 0.5 / th)  # [-0.047, -0.163, -0.25] -0.25
```

**Gotchas & Edge Cases:**

- **Denoising learns the score of the noisy density:** for unit-variance data the optimum is $-\tilde x / (1 + \sigma^2)$, so the slope is -0.5 at $\sigma = 1$ and close to the clean value of -1 only when $\sigma$ is small.
- **Small noise makes the target explode:** the regression target has variance $1 / \sigma^2$. At $\sigma = 0.1$ even the best fit leaves an error of 99.0, and the slope is still off after a million samples (-0.97 against -0.99). Judge the loss against its floor (0.5, 3.2 and 99.0 here), not against zero.
- **Weight by the noise level:** NCSN multiplies each level's loss by $\sigma^2$, which makes all levels similar in size. Without it the smallest noise dominates training. This weighting turns the score loss into plain noise prediction.
- **CD-k is biased in general:** short chains stay near the data. In the Gaussian example the direction is right but CD-1 gives -0.047 against a true gradient of -0.25, and 50 steps recover it. In multimodal models the direction can be wrong too, because distant false modes are never visited.
- **CD never sees far-away mistakes:** chains start at data, so spurious low-energy regions elsewhere keep their probability. Persistent chains explore more, but they need small learning rates because the model moves while the chain runs.
- **Exact score matching needs a Jacobian trace:** that costs one backward pass per dimension. Sliced score matching uses random projections and estimates the clean score, at the price of second derivatives.
- **The score is undefined off the data manifold:** if data lie on a low-dimensional surface, the clean score does not exist in the surrounding space. NCSN reports a sliced loss on clean CIFAR-10 that fluctuates until tiny noise of standard deviation 0.01 is added.
- **Scores ignore mode weights:** between well-separated modes the score does not depend on their mixing proportions, so plain Langevin sampling gets the ratio wrong. Annealing from large to small noise reduces the problem.
- **Annealed sampling has its own constants:** NCSN uses 10 levels from 1 to 0.01, 100 steps each and base step 2e-5 scaled by $\sigma_i^2 / \sigma_L^2$. That is 1000 network calls, and the step at the largest level is 0.2.
- **A score network need not be a gradient:** a free-form $s_\theta$ usually has a nonzero curl, so no energy matches it exactly. Define $s_\theta = -\nabla_x E_\theta$ if you need densities or energy comparisons, and pay for double backward.

**See:** [Score-Based SDEs and Probability Flow ODE](diffusion.md#score-based-sdes-and-probability-flow-ode) · [Epsilon, x0, and v-Prediction Parameterizations](diffusion.md#epsilon-x0-and-v-prediction-parameterizations) · [Fisher Information](../00_math/information_theory.md#fisher-information) · [Energy-Based Models and Partition Functions](#energy-based-models-and-partition-functions) · **Learn more:** [Generative Modeling by Estimating Gradients (NCSN)](https://arxiv.org/abs/1907.05600) · [How to Train Your Energy-Based Models](https://arxiv.org/abs/2101.03288) · [Score-Based Generative Modeling (Yang Song)](https://yang-song.net/blog/2021/score/)
