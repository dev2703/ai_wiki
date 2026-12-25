# Flow Matching
> Scope: conditional flow matching, optimal-transport paths and rectified flow, equivalence with diffusion, time sampling and shifting, distillation and consistency models, discrete flow matching; state time runs from noise at $t = 0$ to data at $t = 1$, the reverse of [diffusion.md](diffusion.md) and SD3, and SD3's noise fraction is written $r = 1 - t$ · **Related:** [README.md](README.md) · [diffusion.md](diffusion.md) · [flows_ebms.md](flows_ebms.md) · [autoencoders_vae.md](autoencoders_vae.md)

### Conditional Flow Matching Objective

**What:** Flow matching trains a velocity field that carries noise to data along an ordinary differential equation (ODE). The true velocity is intractable, so conditional flow matching (CFM) regresses on the known velocity of a path between one noise sample and one data sample. Both losses have the same gradient, and training needs no ODE simulation.

**Why/When:** The training objective behind SD3-style image models, many video and audio generators, and continuous action heads in robotics.

**Key eq:** Noise $x_0 \sim \mathcal{N}(0, I)$ at $t = 0$, data $x_1$ at $t = 1$. In diffusion and SD3 notation $x_0$ is the data and the target has the opposite sign:

$$
x_t = (1 - t) x_0 + t x_1, \qquad L_{\mathrm{CFM}} = \mathbb{E}_{t, x_0, x_1} \Vert u_\theta(x_t, t) - (x_1 - x_0) \Vert^2
$$

$$
u^{\ast}(x, t) = \mathbb{E}[x_1 - x_0 \mid x_t = x], \qquad \nabla_\theta L_{\mathrm{CFM}} = \nabla_\theta L_{\mathrm{FM}}, \qquad \mathrm{sampling}: x_{t + h} = x_t + h u_\theta(x_t, t), \quad h \gt 0
$$

**Example:**

```python
import torch
g = torch.Generator().manual_seed(0); n, s2 = 1_000_000, 0.25
x0, x1 = torch.randn(n, generator=g), s2**0.5 * torch.randn(n, generator=g)  # t = 0 noise, t = 1 data N(0, 0.25)
c = lambda t: (t * s2 - (1 - t)) / (t * t * s2 + (1 - t)**2)                 # exact marginal velocity c(t) * x
def fit(t):                                                                  # least squares on the CFM target
    xt, u = (1 - t) * x0 + t * x1, x1 - x0
    k = (xt * u).sum() / (xt * xt).sum()
    return round(k.item(), 2), round(c(t), 2), round(((k * xt - u)**2).mean().item(), 2)  # slope, exact, loss
print(fit(0.25), fit(0.75))                                                  # (-1.19, -1.19, 0.43) (-0.31, -0.31, 1.23)
v, N = 1.0, 10000
for k in range(N): v *= (1 + c(k / N) / N)**2                                # variance under Euler, noise to data
print(round(v, 3))                                                           # 0.25
```

**Gotchas & Edge Cases:**

- **The best loss is not zero:** the fitted slope matches the exact field in the example, yet the loss stays at 0.43 and 1.23. That is the variance of $x_1 - x_0$ given $x_t$. Judge models by samples or by loss against a baseline at the same $t$, not by closeness to 0.
- **Sign and direction must agree:** data minus noise goes with increasing $t$ here. SD3 code uses noise minus data with $r$ decreasing from 1 to 0. Mixing one target with the other loop moves away from the data.
- **Time broadcasting can fail silently:** `t` of shape `[B]` times images of shape `[B, C, H, W]` broadcasts over width when $B = W$, and raises an error otherwise. Use `t.view(-1, 1, 1, 1)`.
- **Reuse the same noise:** the $x_0$ in $x_t$ and in the target must be one draw. Resampling it makes the target independent of the path noise, and the model learns the wrong field with a plausible loss.
- **Two endpoint conventions for the path:** Lipman et al. stop at a Gaussian of width $\sigma_{\min}$ around the data, with $x_t = (1 - (1 - \sigma_{\min}) t) x_0 + t x_1$ and target $x_1 - (1 - \sigma_{\min}) x_0$. Do not combine that path with the plain target.
- **Predict velocity, not data, near the end:** $u = (\hat x_1 - x) / (1 - t)$ divides by zero at $t = 1$. Data-prediction networks need a cutoff there, while a velocity network does not.
- **The first Euler step sees only the average:** at $t = 0$ the exact field is $\mathbb{E}[x_1] - x$, so one full step returns the data mean for every seed.
- **One time per example:** draw $t$ independently for each item, or stratify it over the batch. One shared $t$ per batch gives an unbiased but much noisier gradient.
- **Euler never evaluates the data end:** $N$ steps use $t = 0, 1/N, \dots, 1 - 1/N$. Calling the network at $t = 1$ is an off-by-one error, and it is the least trained point under many time samplers.
- **Likelihood is separate work:** the loss is not a bound on $\log p(x)$. Computing it needs the divergence of $u_\theta$ along the ODE, as in continuous normalizing flows.

**See:** [Continuous Normalizing Flows and Hutchinson Trace](flows_ebms.md#continuous-normalizing-flows-and-hutchinson-trace) · [Forward Noising and DDPM Reverse Process](diffusion.md#forward-noising-and-ddpm-reverse-process) · [Discrete Action Tokens vs Continuous Action Experts](../15_robotics_embodied/vla_models.md#discrete-action-tokens-vs-continuous-action-experts) · **Learn more:** [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) · [Stochastic Interpolants](https://arxiv.org/abs/2303.08797)

---

### Optimal Transport Paths and Rectified Flow

**What:** The straight path between a noise sample and a data sample is the cheapest route for that pair. The learned flow averages over all pairs crossing a point, so its trajectories still bend. Rectified flow retrains on the noise-sample pairs its own ODE produces, a step called reflow, which straightens trajectories.

**Why/When:** Choosing the interpolation path for a new model, and preparing a model for sampling in very few steps.

**Key eq:** Noise $z_0$ at $t = 0$, data at $t = 1$ (reverse the arrows for SD3 or diffusion time). $\Phi$ is the ODE solution map, and reflow replaces the independent pairing:

$$
(x_0, x_1) \sim p_{\mathrm{noise}} \times p_{\mathrm{data}} \quad \rightarrow \quad (z_0, \Phi_{0 \to 1}(z_0)), \qquad \mathbb{E} \Vert \Phi_{0 \to 1}(z_0) - z_0 \Vert^2 \le \mathbb{E} \Vert x_1 - x_0 \Vert^2
$$

$$
S = \int_0^1 \mathbb{E} \Vert (z_1 - z_0) - u(z_t, t) \Vert^2 dt, \qquad S = 0 \iff \mathrm{straight \ paths, \ exact \ in \ one \ Euler \ step}
$$

**Example:**

```python
import numpy as np
z = np.random.default_rng(0).standard_normal(200_000)          # t = 0 noise; data at t = 1 is -1 or +1
x1 = np.random.default_rng(1).choice([-1.0, 1.0], z.size)      # independent coupling
u = lambda x, t: (np.tanh(t * x / (1 - t)**2) - x) / (1 - t)   # exact velocity for that coupling
def euler(N):
    x = z.copy()
    for k in range(N): x = x + u(x, k / N) / N
    return x
print([round(float(np.abs(euler(N)).mean()), 3) for N in (1, 2, 8)])  # [0.0, 0.557, 0.999]
pair = euler(200)                                              # reflow coupling: noise with its own ODE output
print(round(float(((x1 - z)**2).mean()), 2), round(float(((pair - z)**2).mean()), 2))  # 2.0 0.4
print(float((np.sign(pair) == np.sign(z)).mean()))             # 1.0
```

**Gotchas & Edge Cases:**

- **Straight pairs do not give straight flows:** in the example every training path is a line and the target is $\pm 1$, yet one Euler step returns 0 for every seed. Two steps reach a mean magnitude of 0.557 and eight reach 0.999.
- **"OT path" is about one Gaussian at a time:** the straight path is the optimal transport map between the noise and a narrow Gaussian around one data point. The marginal flow over the whole dataset is generally not an optimal transport map.
- **Reflow lowers cost but does not promise the optimum:** it never increases convex transport costs, here 2.0 to 0.4. In one dimension the result is the monotone optimal map; in higher dimensions it can stop at a straight but non-optimal coupling.
- **Reflow trains on model samples:** the pairs are $(z_0, \Phi(z_0))$, so teacher errors and solver errors become the new data distribution. Generate them with many steps, and expect some loss at high step counts.
- **Straighter is not better at full simulation:** on CIFAR-10 with an adaptive solver, FID went from 2.58 (1-rectified) to 3.36 (2-rectified) and 3.96 (3-rectified). One reflow round is usually enough.
- **Do not break the pairing:** shuffling noise and samples independently in the data loader restores the original problem. Store the noise tensor or its seed with each sample. Adding real images with fresh noise has the same effect on that part of the batch.
- **Minibatch OT is an approximation:** matching noise to data within a batch straightens paths, but the pairing is biased at finite batch size and weakens in high dimension. With conditions, matching on the data alone skews the noise distribution per condition.
- **Trajectories cannot cross:** conditional lines cross freely, but solutions of one ODE with a smooth field do not. Where lines cross, the model learns the mean direction, and that is what bends the flow.
- **Guidance is baked in:** pairs generated with classifier-free guidance fix that scale in the reflowed model. Record it, and do not guide again at sampling time by default.

**See:** [JS Divergence, TV, and Wasserstein](../00_math/information_theory.md#js-divergence-tv-and-wasserstein) · [Distillation, Consistency Models, and Reflow](#distillation-consistency-models-and-reflow) · [Conditional Flow Matching Objective](#conditional-flow-matching-objective) · **Learn more:** [Rectified Flow](https://arxiv.org/abs/2209.03003) · [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)

---

### Flow Matching vs Diffusion Equivalence

**What:** With Gaussian noise drawn independently of the data, flow matching and diffusion describe the same family of noisy distributions. A change of time plus a rescaling of the state converts one into the other, and velocity, noise, data and score predictions are linear in each other. What differs is the loss weighting, time sampling and step grid.

**Why/When:** Running a flow checkpoint with a diffusion sampler or the reverse, reusing guidance code, and judging claims that one framework is better.

**Key eq:** Here noise is at $t = 0$ and data at $t = 1$. The diffusion side has $x_{\mathrm{vp}} = a x_{\mathrm{data}} + \sigma \epsilon$ with data at diffusion time 0:

$$
t = \frac{a}{a + \sigma}, \qquad x_t = \frac{x_{\mathrm{vp}}}{a + \sigma}, \qquad u = x_{\mathrm{data}} - \epsilon, \qquad \hat x_{\mathrm{data}} = x_t + (1 - t) u, \qquad \hat\epsilon = x_t - t u
$$

$$
\nabla_x \log p_t(x) = -\frac{x - t u}{1 - t}, \qquad \Vert \hat u - u \Vert^2 = \frac{\Vert \hat\epsilon - \epsilon \Vert^2}{t^2} = \frac{\Vert \hat x_{\mathrm{data}} - x_{\mathrm{data}} \Vert^2}{(1 - t)^2} = (a + \sigma)^2 \Vert \hat v - v \Vert^2
$$

**Example:**

```python
import numpy as np
xd, eps = np.array([1.5, -0.4]), np.array([0.2, 0.9])
net = lambda x, t: x * (0.25*t - (1 - t)) / (0.25*t*t + (1 - t)**2)      # flow velocity, exact for data N(0, 0.25)
(a, s), (A, S) = [(q**0.5, (1 - q)**0.5) for q in (0.1, 0.6)]            # DDIM jump, alpha_bar 0.1 -> 0.6
t, T = a / (a + s), A / (A + S)                                          # house time: 0 noise, 1 data
x = (a * xd + s * eps) / (a + s); u = net(x, t)
x_hat, e_hat = x + (1 - t) * u, x - t * u
ddim, euler = (A * x_hat + S * e_hat) / (A + S), x + (T - t) * u         # same update after rescaling
print(round(t, 4), round(T, 4), np.allclose(ddim, euler), euler.round(4).tolist())  # 0.25 0.5505 True [0.3374, 0.3695]
score = -e_hat / (1 - t)
print(np.allclose(score, -x / (0.25*t*t + (1 - t)**2)), np.allclose(u, (x + (1 - t) * score) / t))  # True True
```

**Gotchas & Edge Cases:**

- **DDIM is Euler on the flow ODE:** the example takes one step in each form and gets the same point after rescaling. The two samplers differ in practice only because they place their steps at different noise levels.
- **Rescale the state, not just the time:** $a + \sigma$ ranges from 1 to 1.414. Feeding $x_{\mathrm{vp}}$ into a flow model without dividing gives inputs up to 41% too large, worst at $\bar\alpha = 0.5$.
- **Three velocities, three signs:** this file uses data minus noise. SD3 uses noise minus data. Diffusion $v = a \epsilon - \sigma x_{\mathrm{data}}$ has unequal weights. Same shape, so a mismatch raises no error.
- **`x0` changes meaning:** it is data in diffusion code and noise in much flow-matching code. Name tensors `data` and `noise` at the boundary between libraries.
- **Same model class, different training emphasis:** uniform-time flow loss equals $\epsilon$ loss weighted by $1 / t^2$, and lies between 1 and 2 times the $v$ loss at each noise level. Compare methods with weighting and time density matched.
- **Division at the endpoints:** score from velocity divides by $1 - t$ and velocity from score divides by $t$. Convert through $\hat x_{\mathrm{data}}$ and $\hat\epsilon$, which need no division.
- **Nonzero terminal SNR does not reach the start:** the SD v1 schedule ends at $a = 0.068$, which maps to $t = 0.064$, not 0. A converted model has never seen the first 6% of the flow interval.
- **Equivalence needs independent Gaussian noise:** the score formula fails for non-Gaussian sources and after reflow or minibatch OT pairing, because noise and data are then dependent. The ODE still works; score-based SDE samplers do not.
- **Stochastic sampling is available:** $dx = [u + \frac{1}{2} g^2 \nabla_x \log p_t] dt + g dw$ with $dt \gt 0$ keeps the same marginals. The score sign is plus here and minus in the backward-time diffusion form.
- **Guidance carries over unchanged:** the conversions are affine at fixed $x_t$ and $t$, so guiding $u$ or $\hat\epsilon$ with one scale gives the same result.

**See:** [Epsilon, x0, and v-Prediction Parameterizations](diffusion.md#epsilon-x0-and-v-prediction-parameterizations) · [Score-Based SDEs and Probability Flow ODE](diffusion.md#score-based-sdes-and-probability-flow-ode) · [Classifier-Free Guidance and Guidance Schedules](diffusion.md#classifier-free-guidance-and-guidance-schedules) · **Learn more:** [Stochastic Interpolants](https://arxiv.org/abs/2303.08797) · [Scaling Rectified Flow Transformers (SD3)](https://arxiv.org/abs/2403.03206)

---

### Time Sampling, Logit-Normal Weighting, and Shifting

**What:** Training times need not be uniform. Logit-normal sampling passes a Gaussian through a sigmoid, which favors middle times where the prediction is hardest. Shifting moves training or sampling times toward noise, because larger images keep visible structure at noise levels that would hide it in small ones.

**Why/When:** Training or sampling high-resolution flow models, matching a published scheduler, and fixing weak global structure at low step counts.

**Key eq:** SD3 time is the noise fraction $r$ (data at $r = 0$, noise at $r = 1$); this file uses $t = 1 - r$ (noise at $t = 0$, data at $t = 1$). Shift factor $\kappa$, pixel or token counts $n \to m$:

$$
\mathrm{logit}(r) \sim \mathcal{N}(m_{\mathrm{ln}}, s_{\mathrm{ln}}^2), \qquad r' = \frac{\kappa r}{1 + (\kappa - 1) r}, \qquad t' = \frac{t}{t + \kappa (1 - t)}, \qquad \kappa = \sqrt{m / n}
$$

$$
\mathrm{logit}(r') = \mathrm{logit}(r) + \log \kappa, \qquad \log \mathrm{SNR}' = \log \mathrm{SNR} - 2 \log \kappa
$$

**Example:**

```python
import torch
g = torch.Generator().manual_seed(0)
r = torch.sigmoid(torch.randn(1_000_000, generator=g))         # SD3 noise fraction, logit-normal(0, 1)
share = lambda lo: round(((r > lo) & (r < lo + 0.2)).float().mean().item(), 2)
print(share(0.0), share(0.4), share(0.8))                      # 0.08 0.31 0.08
shift = lambda r, k: k * r / (1 + (k - 1) * r)                 # SD3 form: r = 1 is noise
house = lambda t, k: t / (t + k * (1 - t))                     # same map for t = 1 - r: t = 0 is noise
print(shift(0.5, 3), house(0.5, 3), round(torch.logit(shift(r, 3)).mean().item(), 2))  # 0.75 0.25 1.1
grid = torch.linspace(1, 0, 6)                                 # five sampling steps, noise to data
print([round(q, 3) for q in shift(grid, 3).tolist()])          # [1.0, 0.923, 0.818, 0.667, 0.429, 0.0]
print([round(q, 3) for q in house(1 - grid, 3).tolist()])      # [0.0, 0.077, 0.182, 0.333, 0.571, 1.0]
```

**Gotchas & Edge Cases:**

- **The sign of the location parameter flips:** in SD3 time a positive $m_{\mathrm{ln}}$ favors noise. In data-at-one time the same setting favors data. Copying `(mean, std)` between codebases without checking the endpoint inverts the bias.
- **The shift inverts too:** applying the $r$ formula with $\kappa = 3$ to $t$ sends 0.5 to 0.75, toward data, instead of 0.25. A quick test: after a shift, more grid points must lie near noise.
- **Shift and location are the same knob:** shifting logit-normal samples adds $\log \kappa$ to the mean, 1.1 for $\kappa = 3$. Using both a positive $m_{\mathrm{ln}}$ and a training shift applies the bias twice.
- **Sampling density is a loss weight:** drawing times from $\pi(t)$ equals uniform sampling with weight $\pi(t)$ in expectation. Adding an explicit weight as well multiplies them. Dividing by $\pi(t)$ cancels the change.
- **The ends are almost never trained:** under logit-normal(0, 1), a time within 0.01 of one endpoint has probability $2.2 \times 10^{-6}$. SD3 also tested a mode-based density that stays positive at both ends.
- **Shifted grids end with a large jump:** with five steps and $\kappa = 3$, the last step covers $r$ from 0.429 to 0, against 0.2 without the shift. Fine detail suffers first, so very high shifts need more steps.
- **The formula is a starting point:** it assumes constant images, which SD3 calls unrealistic. The paper settled on 3.0 at 1024×1024 through a human preference study, for both training and sampling.
- **Double shifting:** many schedulers apply the shift internally. Passing timesteps that are already shifted applies $\kappa^2$, or 9 for $\kappa = 3$.
- **`shift` and `mu` are different units:** resolution-dependent schedulers often take $\mu = \log \kappa$. A value of $\mu = 1.15$ means $\kappa = 3.16$, not 1.15.
- **BF16 times are too coarse:** 997 becomes 996 and $r = 0.9985$ becomes 1.0. Compute times and their embeddings in FP32, then cast. Networks that expect $1000 r$ also fail quietly when given $r$ or $t$.

**See:** [Latent Diffusion, DiT, and Noise Schedules](diffusion.md#latent-diffusion-dit-and-noise-schedules) · [Flow Matching vs Diffusion Equivalence](#flow-matching-vs-diffusion-equivalence) · [Monte Carlo and Importance Sampling](../00_math/probability_stats.md#monte-carlo-and-importance-sampling) · **Learn more:** [Scaling Rectified Flow Transformers (SD3)](https://arxiv.org/abs/2403.03206)

---

### Distillation, Consistency Models, and Reflow

**What:** These methods turn a many-step ODE sampler into one that needs one to four network calls. Progressive distillation trains a student to match two teacher steps with one, while consistency models map any point on a trajectory straight to its data end. Reflow straightens the trajectories so large steps are accurate.

**Why/When:** Interactive image generation, video and robot control with tight latency limits, and any deployment where network calls dominate cost.

**Key eq:** This file has noise at $t = 0$ and data at $t = 1$; the papers run the other way. Consistency models use $\sigma$ from 0.002 (data) to 80 (noise). TrigFlow uses an angle $\varphi$ from 0 (data) to $\pi / 2$ (noise), and $\sigma_d$ is the data standard deviation:

$$
f_\theta(x_\sigma, \sigma) = f_\theta(x_{\sigma'}, \sigma') \ \mathrm{on \ one \ trajectory}, \qquad f_\theta(x, \sigma_{\min}) = x, \qquad f_\theta = c_{\mathrm{skip}}(\sigma) x + c_{\mathrm{out}}(\sigma) F_\theta(x, \sigma)
$$

$$
\mathrm{TrigFlow}: x = \cos(\varphi) x_{\mathrm{data}} + \sin(\varphi) \sigma_d \epsilon, \qquad f_\theta = \cos(\varphi) x - \sin(\varphi) \sigma_d F_\theta(x / \sigma_d, \varphi)
$$

**Example:**

```python
import numpy as np
sd, e = 0.5, 0.002                                               # data N(0, 0.25); sigma 0.002 = data, 80 = noise
D = lambda x, s: x * sd**2 / (sd**2 + s**2)                      # exact denoiser, E[data | x]
f = lambda x, s: x * np.sqrt((sd**2 + e**2) / (sd**2 + s**2))    # exact consistency function
x80 = 80 * np.random.default_rng(0).standard_normal(100_000)
print(round(float(D(x80, 80).std()), 4), round(float(f(x80, 80).std()), 4))  # 0.0031 0.5001
skip = lambda s: sd**2 / ((s - e)**2 + sd**2); edm = lambda s: sd**2 / (s**2 + sd**2)
print(skip(e), round(edm(e), 6))                                 # 1.0 0.999984
step = lambda x, s, n: D(x, s) + n / s * (x - D(x, s))           # DDIM from sigma s down to n
x, s, m, n = 3.0, 4.0, 2.0, 1.0; two = step(step(x, s, m), m, n)
target = (two - n / s * x) / (1 - n / s)                         # progressive-distillation data target
print(round(D(x, s), 4), round(target, 4), bool(np.isclose(target + n / s * (x - target), two)))  # 0.0462 0.0751 True
```

**Gotchas & Edge Cases:**

- **A denoiser is not a one-step sampler:** from $\sigma = 80$ the exact denoiser returns samples with standard deviation 0.0031, nearly all at the data mean. The consistency function returns 0.5001, the true spread. The two agree only near the data end.
- **The boundary condition must hold exactly:** $f_\theta(x, \sigma_{\min}) = x$ rules out the constant solution. EDM's own skip coefficient is 0.999984 at 0.002, not 1, so consistency models use shifted coefficients with $\sigma - \sigma_{\min}$.
- **Distilled and standalone numbers differ a lot:** on CIFAR-10, consistency distillation reached FID 3.55 in one step and 2.93 in two. Consistency training without a teacher reached 8.70 and 5.83.
- **Reflow alone does not give one-step quality:** one-step CIFAR-10 FID went from 378 to 12.21 after one reflow, and to 4.85 only after distilling the reflowed model. Distill last, because distillation copies the pairing rather than improving it.
- **Multistep consistency sampling adds fresh noise:** each round jumps to data, then re-noises to a lower $\sigma$ by $\sqrt{\sigma^2 - \sigma_{\min}^2} z$. It is not an ODE solver, so more steps do not converge to the teacher's sample.
- **Progressive distillation needs the right output type:** the data target divides by $1 - \sigma_n / \sigma_s$, and $\epsilon$ prediction breaks at pure noise. Use $x_0$ or $v$ outputs, with a loss weight that stays positive at zero SNR.
- **Continuous-time training is unstable by default:** sCM traces this to the time derivative of the network. Its fixes include feeding the angle directly rather than $\log \tan$ of it, which diverges at $\pi / 2$, plus gentler time embeddings and tangent normalization.
- **Stop the gradient on the target:** consistency losses compare two outputs of nearly the same network. Without a stop-gradient, the loss can fall while quality does not improve. Compute the Jacobian-vector product in FP32 when it overflows FP16.
- **Teacher guidance is inherited:** distill from the guided teacher or pass the scale as an input. A student trained at one scale cannot be re-guided reliably.
- **Report step counts with FID:** sCM's 2.06 (CIFAR-10), 1.48 (ImageNet 64) and 1.88 (ImageNet 512) are two-step results. The paper reports them within about 10% of the best diffusion models, not below them.

**See:** [DDIM and High-Order Diffusion Samplers](diffusion.md#ddim-and-high-order-diffusion-samplers) · [Knowledge Distillation](../04_llm_training/compression.md#knowledge-distillation) · [Optimal Transport Paths and Rectified Flow](#optimal-transport-paths-and-rectified-flow) · **Learn more:** [Consistency Models](https://arxiv.org/abs/2303.01469) · [Simplifying, Stabilizing and Scaling Continuous-Time Consistency Models](https://arxiv.org/abs/2410.11081) · [Progressive Distillation](https://arxiv.org/abs/2202.00512) · [Rectified Flow](https://arxiv.org/abs/2209.03003)

---

### Discrete Flow Matching and Masked Diffusion

**What:** For tokens, the ODE becomes a jump process: each position flips from a source symbol to a data symbol at a learned rate. With an all-mask source this is masked diffusion, where a bidirectional network fills in hidden tokens over several rounds. Training reduces to weighted cross-entropy on masked positions.

**Why/When:** Non-autoregressive text and code models, infilling, and image or protein generation over discrete tokens.

**Key eq:** Discrete flow matching has masks at $t = 0$ and data at $t = 1$, with schedule $\kappa_t$ rising from 0 to 1. MDLM runs backward: data at $\tau_m = 0$, masks at $\tau_m = 1$, and $\alpha_{\tau_m}$ is the unmasked probability, falling from 1 to 0:

$$
P(x_t^i = x_1^i) = \kappa_t, \qquad P(x_t^i = \mathrm{mask}) = 1 - \kappa_t, \qquad u_t^i(y, x_t) = \frac{\dot\kappa_t}{1 - \kappa_t} \left[ p_\theta(x_1^i = y \mid x_t) - \delta_{x_t^i}(y) \right]
$$

$$
L_{\mathrm{MDLM}} = \mathbb{E} \int_0^1 \frac{-\alpha'_{\tau_m}}{1 - \alpha_{\tau_m}} \sum_{i \ \mathrm{masked}} -\log p_\theta(x^i \mid x_{\tau_m}) d\tau_m, \qquad \alpha_{\tau_m} = 1 - \tau_m \ \Rightarrow \ \mathrm{weight} = \frac{1}{\tau_m}
$$

**Example:**

```python
import numpy as np
rng, M, B = np.random.default_rng(0), -1, 200_000                # t = 0 all masks, t = 1 data; data is 00 or 11
def bad_pairs(N):                                                # share of invalid outputs 01 or 10 after N steps
    x = np.full((B, 2), M)
    for k in range(N):                                           # unmask probability h / (1 - t) = 1 / (N - k)
        other = x[:, ::-1]                                       # exact model: copy the other token if visible
        pred = np.where(other == M, rng.integers(0, 2, (B, 2)), other)
        x = np.where((x == M) & (rng.random((B, 2)) < 1 / (N - k)), pred, x)
    return int((x == M).sum()), round(float((x[:, 0] != x[:, 1]).mean()), 3)  # masks left, invalid share
print(bad_pairs(1), bad_pairs(4), bad_pairs(32))                 # (0, 0.501) (0, 0.125) (0, 0.016)
q = (np.arange(1000) + 0.5) / 1000                               # mask fraction; loss = (1/q) * 2q * q * ln 2
print(round(float((1 / q * 2 * q * q * np.log(2)).mean()), 4), round(float(np.log(2)), 4))  # 0.6931 0.6931
```

**Gotchas & Edge Cases:**

- **Tokens revealed together ignore each other:** the network gives one marginal per position, so jointly revealed tokens are sampled independently. With perfect predictions the example still makes 50% invalid pairs in one step, 12.5% in four and 1.6% in 32, matching $1 / (2N)$.
- **Taking the argmax is not a fix:** it makes the pairs consistent by always choosing the same answer, which destroys diversity. Use more steps or a corrector instead.
- **The rate blows up at the data end:** $1 / (1 - t)$ diverges, and a step $h \gt 1 - t$ gives a probability above 1. Clamp it, and make the last step equal to $1 - t$ so that every mask is resolved.
- **Stopping early leaves masks:** ending at $t = 0.999$ leaves 0.1% of tokens masked on average. A 1024-token sequence then has a 64% chance of containing at least one mask symbol.
- **Forbid the mask as an output:** set its logit to `-inf` before the softmax and copy already visible tokens unchanged. MDLM uses both rules to simplify its bound, and without them probability leaks to an invalid symbol.
- **Normalization changes the objective:** averaging over masked positions divides out the mask count, so the result is no longer the likelihood bound. The example recovers the exact entropy $\ln 2 = 0.6931$ only with the sum and the $1 / \tau_m$ weight.
- **The weight is noisy near data:** $1 / \tau_m$ is large when few tokens are masked. Stratified times across the batch, called a low-discrepancy sampler in MDLM, reduce the variance at no cost.
- **Schedule invariance covers the likelihood only:** the continuous-time bound does not depend on the shape of $\alpha_{\tau_m}$. Finite-step sample quality does, because the schedule decides how many tokens are revealed at once.
- **Plain masked sampling never revises:** a wrong early token stays visible for the rest of the run. A uniform source or a corrector that re-masks tokens allows edits; Discrete Flow Matching reports a significant quality gain from correctors.
- **Compare perplexities with care:** masked models report an upper bound on perplexity, while autoregressive ones report the exact value. Generative perplexity scored by another model rewards repetitive text, so report sample entropy next to it.

**See:** [Cross-Entropy](../00_math/information_theory.md#cross-entropy) · [Perplexity](../00_math/information_theory.md#perplexity) · [Conditional Flow Matching Objective](#conditional-flow-matching-objective) · [Masked Image Modeling and MAE](../12_computer_vision/self_supervised.md#masked-image-modeling-and-mae) · **Learn more:** [Discrete Flow Matching](https://arxiv.org/abs/2407.15595) · [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524)
