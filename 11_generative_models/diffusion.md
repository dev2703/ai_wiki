# Diffusion Models
> Scope: DDPM noising and denoising, prediction targets, score SDEs and the probability flow ODE, fast samplers, classifier-free guidance, latent diffusion with DiT and noise schedules; time runs from data at $t = 0$ to noise at $t = T$ (or $1$) throughout, the reverse of [flow_matching.md](flow_matching.md) · **Related:** [README.md](README.md) · [flow_matching.md](flow_matching.md) · [flows_ebms.md](flows_ebms.md) · [autoencoders_vae.md](autoencoders_vae.md)

### Forward Noising and DDPM Reverse Process

**What:** A fixed Markov chain mixes data with Gaussian noise until almost nothing of the signal is left. A network learns to undo each small step, and sampling runs the learned steps from pure noise back to data. Because the chain is Gaussian, any noise level can be drawn in one shot, so training never simulates it.

**Why/When:** The base recipe behind image, audio, video and action diffusion models, and the reference point for every faster sampler.

**Key eq:** Data at $t = 0$, noise at $t = T$. Here $\alpha_t = 1 - \beta_t$, $\bar\alpha_t = \prod_{s \le t} \alpha_s$, $\bar\alpha_0 = 1$, and $\epsilon, z \sim \mathcal{N}(0, I)$:

$$
x_t = \sqrt{\bar\alpha_t} x_0 + \sqrt{1 - \bar\alpha_t} \epsilon, \qquad L_{\mathrm{simple}} = \mathbb{E}_{t, x_0, \epsilon} \Vert \epsilon - \epsilon_\theta(x_t, t) \Vert^2
$$

$$
x_{t-1} = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}} \epsilon_\theta(x_t, t) \right) + \sigma_{\mathrm{rev},t} z, \qquad \sigma_{\mathrm{rev},t}^2 = \beta_t \ \mathrm{or} \ \tilde\beta_t = \frac{1 - \bar\alpha_{t-1}}{1 - \bar\alpha_t} \beta_t
$$

**Example:**

```python
import numpy as np
b = np.linspace(1e-4, 0.02, 1000); a = 1 - b; ab = np.cumprod(a)  # array index i is DDPM step t = i + 1
prev = np.r_[1.0, ab[:-1]]; post = b * (1 - prev) / (1 - ab)      # posterior variance beta-tilde
print([round(float(q), 6) for q in ab[[0, 499, 999]]], float(post[0]))  # [0.9999, 0.078587, 4e-05] 0.0
x0, eps, i = 0.7, -1.2, 299; xt = np.sqrt(ab[i]) * x0 + np.sqrt(1 - ab[i]) * eps
from_eps = (xt - b[i] / np.sqrt(1 - ab[i]) * eps) / np.sqrt(a[i])
from_x0 = (np.sqrt(prev[i]) * b[i] * x0 + np.sqrt(a[i]) * (1 - prev[i]) * xt) / (1 - ab[i])
print(round(float(from_eps), 6), round(float(from_x0), 6))        # -0.483665 -0.483665
def final_var(var, v=1.0):                                        # data N(0, 0.25) with the exact eps model
    for i in range(999, -1, -1): v = (1 - b[i] / (0.25*ab[i] + 1 - ab[i]))**2 / a[i] * v + (i > 0) * var[i]
    return round(float(v), 4)
print(final_var(b), final_var(post))                              # 0.2508 0.2461
```

**Gotchas & Edge Cases:**

- **Off-by-one time index:** the paper counts $t = 1, \dots, T$ with clean data at $t = 0$, while code arrays start at 0. Array index 0 is already one step noisy, and the last reverse step needs $\bar\alpha_0 = 1$, not `ab[0]`.
- **No noise on the last step:** $\tilde\beta_1 = 0$ exactly, so its log is `-inf`. Skip the noise at $t = 1$, and clip the log-variance with the $t = 2$ value if the network predicts variances.
- **Variance choice matters only with few steps:** for data variance 0.25 and an exact model, 1000 steps give 0.2508 with $\beta_t$ and 0.2461 with $\tilde\beta_t$. With 10 evenly spaced steps they give 0.359 and 0.104, too wide and too narrow.
- **Skipping steps needs new betas:** use $1 - \bar\alpha_t / \bar\alpha_{t'}$ for the jump from $t$ down to $t'$. Taking every 20th entry of the original betas leaves $\bar\alpha_T = 0.609$ instead of $4.0 \times 10^{-5}$, so the chain never matches the training noise levels.
- **The simple loss is not the ELBO:** with $\sigma_{\mathrm{rev},t}^2 = \beta_t$ the true weight is $\beta_t / (2 \alpha_t (1 - \bar\alpha_t))$, about 27 times larger at $t = 2$ than at $t = 1000$. Dropping it helps samples and hurts likelihood. Improved DDPM adds the ELBO back with weight 0.001 to learn variances.
- **Low precision erases the first steps:** $1 - 10^{-4}$ rounds to exactly 1 in both FP16 and BF16, so $1 - \bar\alpha_1$ becomes 0 and divisions blow up. Build schedules in FP64 and keep the lookup tables in FP32.
- **Standard deviation versus variance:** the forward noise has variance $1 - \bar\alpha_t$ and is multiplied by its square root. Dropping the root still trains, with the wrong signal-to-noise ratio at every step.
- **Data scale is part of the schedule:** the schedule assumes inputs around $[-1, 1]$ or unit variance. Feeding $[0, 1]$ or $[0, 255]$ pixels changes the SNR at every $t$ and the prior mismatch at $T$.
- **Reduction changes loss mixtures:** mean over pixels and sum over pixels differ by $C \times H \times W$, or 3072 for a 32×32 RGB image. The learning rate and any variance-loss weight must be tuned for the same reduction.
- **Loss values hide quality:** low-noise steps have high loss and high-noise steps have low loss, so the average is dominated by which $t$ was drawn. Log the loss per time bucket and use a fixed set of $t$ and $\epsilon$ for validation.

**See:** [Epsilon, x0, and v-Prediction Parameterizations](#epsilon-x0-and-v-prediction-parameterizations) · [Variational Autoencoders and the ELBO](autoencoders_vae.md#variational-autoencoders-and-the-elbo) · [KL Divergence](../00_math/information_theory.md#kl-divergence) · [Conditional Flow Matching Objective](flow_matching.md#conditional-flow-matching-objective) · **Learn more:** [DDPM](https://arxiv.org/abs/2006.11239) · [Improved DDPM](https://arxiv.org/abs/2102.09672) · [Lil'Log: What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)

---

### Epsilon, x0, and v-Prediction Parameterizations

**What:** The network can predict the added noise, the clean data, or a rotated mix called $v$. Given the noisy input and its time, each output converts linearly into the others. The choice therefore sets the implicit loss weight and the numerical behavior at the endpoints, not what the model can represent.

**Why/When:** Choosing or reading a `prediction_type`, training with zero terminal SNR, distilling to a few steps, or converting a checkpoint to flow matching.

**Key eq:** Data at $t = 0$, noise at $t = T$. Write $a_t = \sqrt{\bar\alpha_t}$, $\sigma_t = \sqrt{1 - \bar\alpha_t}$, $\mathrm{SNR}_t = a_t^2 / \sigma_t^2$:

$$
x_t = a_t x_0 + \sigma_t \epsilon, \qquad v_t = a_t \epsilon - \sigma_t x_0, \qquad \hat x_0 = a_t x_t - \sigma_t \hat v = \frac{x_t - \sigma_t \hat\epsilon}{a_t}, \qquad \hat\epsilon = \sigma_t x_t + a_t \hat v
$$

$$
\Vert \hat v - v \Vert^2 = \frac{1}{a_t^2} \Vert \hat\epsilon - \epsilon \Vert^2 = \frac{1}{\sigma_t^2} \Vert \hat x_0 - x_0 \Vert^2 = (\mathrm{SNR}_t + 1) \Vert \hat x_0 - x_0 \Vert^2
$$

**Example:**

```python
import torch
x0, eps = torch.tensor([1.5, -0.5]), torch.tensor([0.3, 0.8])
def recover(ab):                                    # x0 from exact v, and from eps that is off by 0.01
    a, s = ab ** 0.5, (1 - ab) ** 0.5
    xt, v = a * x0 + s * eps, a * eps - s * x0
    pair = a * xt - s * v, (xt - s * (eps + 0.01)) / a
    return [[round(q, 3) for q in p.tolist()] for p in pair]
print(recover(0.5))                                 # [[1.5, -0.5], [1.49, -0.51]]
print(recover(1e-4))                                # [[1.5, -0.5], [0.5, -1.5]]
a, s, dv = 0.8, 0.6, 0.1                            # one velocity error seen as v, eps and x0 squared error
print([round(q, 4) for q in (dv**2, (a * dv)**2, (s * dv)**2)])  # [0.01, 0.0064, 0.0036]
```

**Gotchas & Edge Cases:**

- **Noise prediction fails at pure noise:** the $x_0$ error is the $\epsilon$ error times $\sigma_t / a_t$. At $\bar\alpha_t = 10^{-4}$ an error of 0.01 becomes 1.0, as the example shows, and at $\bar\alpha_T = 0$ the conversion divides by zero.
- **Data prediction fails at the clean end:** $\hat\epsilon = (x_t - a_t \hat x_0) / \sigma_t$ divides by a small number near $t = 0$. With the DDPM linear schedule $\sigma_1 = 0.01$, so $\hat x_0$ errors grow 100 times.
- **The sign of v at the noise end:** with this definition the target at $\bar\alpha_T = 0$ is $v_T = -x_0$, and at $t = 0$ it is $+\epsilon$. Code that defines $v$ with the opposite sign trains equally well and fails when loaded into a standard sampler.
- **Not the flow-matching velocity:** diffusion $v$ is a rotation with $a_t^2 + \sigma_t^2 = 1$. Straight-path flow matching uses data minus noise, with time running the other way, so the two need rescaling as well as a sign change.
- **Equal MSE is not equal weighting:** unweighted $\epsilon$ loss is $\mathrm{SNR}_t$ times the $x_0$ loss, and unweighted $v$ loss is $\mathrm{SNR}_t + 1$ times it. Compare parameterizations only after converting to one space.
- **SNR weights depend on the target:** a clipped weight $\min(\mathrm{SNR}_t, 5)$ is written for the $x_0$ loss. Divide it by $\mathrm{SNR}_t$ for $\epsilon$ prediction and by $\mathrm{SNR}_t + 1$ for $v$ prediction.
- **Unit-variance targets need unit-variance data:** the $v$ target has variance $a_t^2 + \sigma_t^2 = 1$ at every $t$ only if $x_0$ has variance 1. Unscaled latents break that balance.
- **Wrong `prediction_type` is silent:** all three outputs have the same shape, so a $v$ model run as an $\epsilon$ model gives noise or washed-out images, not an error. The setting lives in the scheduler config, and `epsilon` is the diffusers default.
- **Clip, then recompute the noise:** after clamping $\hat x_0$ to $[-1, 1]$, the old $\hat\epsilon$ no longer matches it. Pixel models usually clamp; latents are not bounded, so turn off `clip_sample`, which is on by default in the diffusers DDPM and DDIM schedulers.
- **Convert in FP32:** rounding an input near 1 costs up to 0.00049 in FP16 and 0.0039 in BF16. Dividing by $a_t = 0.01$ turns that into errors of 0.049 and 0.39 in $\hat x_0$.

**See:** [Flow Matching vs Diffusion Equivalence](flow_matching.md#flow-matching-vs-diffusion-equivalence) · [Latent Diffusion, DiT, and Noise Schedules](#latent-diffusion-dit-and-noise-schedules) · [Distillation, Consistency Models, and Reflow](flow_matching.md#distillation-consistency-models-and-reflow) · **Learn more:** [Progressive Distillation](https://arxiv.org/abs/2202.00512) · [Common Diffusion Noise Schedules and Sample Steps are Flawed](https://arxiv.org/abs/2305.08891) · [EDM](https://arxiv.org/abs/2206.00364) · [Min-SNR Weighting (arXiv:2303.09556)](https://arxiv.org/abs/2303.09556)

---

### Score-Based SDEs and Probability Flow ODE

**What:** In continuous time, noising is a stochastic differential equation (SDE) and generation is its time reversal, which needs only the score $\nabla_x \log p_t(x)$. A deterministic equation, the probability flow ODE, has the same marginal distribution at every time. Noise-prediction networks already estimate the score up to a known factor.

**Why/When:** Deriving samplers, computing likelihoods, inverting images to latents, and comparing diffusion with flow matching.

**Key eq:** Data at $t = 0$, noise at $t = 1$. Both generative equations are integrated backward, with $dt \lt 0$. VP is the continuous limit of DDPM, and $\sigma_t = \sqrt{1 - \bar\alpha(t)}$ is its marginal noise standard deviation:

$$
dx = f(x, t) dt + g(t) dw, \qquad \mathrm{VP}: f = -\tfrac{1}{2} \beta(t) x, \quad g = \sqrt{\beta(t)}, \qquad \nabla_x \log p_t(x) \approx -\frac{\epsilon_\theta(x, t)}{\sigma_t}
$$

$$
\mathrm{reverse \ SDE}: dx = \left[ f - g^2 \nabla_x \log p_t(x) \right] dt + g d\bar w, \qquad \mathrm{ODE}: dx = \left[ f - \tfrac{1}{2} g^2 \nabla_x \log p_t(x) \right] dt
$$

**Example:**

```python
import numpy as np
beta = lambda t: 0.1 + 19.9 * t                                # VP-SDE, t = 0 data, t = 1 noise
ab = lambda t: np.exp(-0.1 * t - 9.95 * t * t)
var = lambda t: 0.25 * ab(t) + 1 - ab(t)                       # marginal variance for data N(0, 0.25)
def solve(score_weight, noise, N=20000):                       # Euler from t = 1 to 0, tracks the variance
    v, h = var(1.0), 1 / N
    for t in np.linspace(1, h, N):
        gain = 1 + h * beta(t) * (0.5 - score_weight / var(t))  # exact score is -x / var(t)
        v = gain * gain * v + noise * beta(t) * h
    return round(float(v), 3)
print(solve(0.5, 0), solve(1.0, 1))                            # 0.25 0.25
print(solve(1.0, 0), solve(0.5, 1))                            # 0.0 3.109
```

**Gotchas & Edge Cases:**

- **The factor of one half:** the ODE uses half the score weight of the reverse SDE. The example recovers the true variance 0.25 with matching pairs. Full weight without noise collapses to 0.0, and half weight with noise gives 3.109.
- **Direction of time:** the formulas above keep the forward drift sign and use $dt \lt 0$. If your solver steps with a positive increment, negate the whole drift, but not the noise term.
- **The score blows up near data:** it scales as $1 / \sigma_t$, so solvers stop at a small time. The Score-SDE paper samples VP models down to $t = 10^{-3}$ and uses $10^{-5}$ for training and likelihoods.
- **Forgetting the minus sign or the scale:** the score is $-\epsilon_\theta / \sigma_t$. Using $\epsilon_\theta$ directly points away from the data and has the wrong size at every noise level except $\sigma_t = 1$.
- **Discrete and continuous betas differ by $T$:** the continuous range 0.1 to 20 corresponds to $10^{-4}$ to 0.02 over 1000 steps. Mixing them gives almost no noise or an instant collapse to noise.
- **The prior is slightly wrong:** $\bar\alpha(1) = e^{-10.05} \approx 4.3 \times 10^{-5}$, so $p_1$ is only approximately $\mathcal{N}(0, I)$. The gap is harmless here and visible for schedules that keep more signal.
- **VP and VE start from different priors:** the variance-exploding (VE) process adds noise without shrinking the data, so it starts from $\mathcal{N}(0, \sigma_{\max}^2 I)$. Starting a VE sampler from unit noise yields blurry or empty samples.
- **Same marginals, different paths:** ODE and SDE samples from one starting noise are not the same images. The match also needs an exact score; in practice the SDE can correct earlier errors, while the ODE is better at few steps.
- **Likelihoods come from the ODE:** integrate the divergence of the ODE drift along the path. A Hutchinson trace estimate is unbiased but noisy, 8-bit data needs dequantization, and bits per dimension need division by $D \ln 2$.
- **The training loss has a floor:** denoising score matching regresses on the score of $p(x_t \mid x_0)$, whose average is the marginal score. The leftover variance keeps the minimum loss above zero.

**See:** [Contrastive Divergence and Score Matching Foundations](flows_ebms.md#contrastive-divergence-and-score-matching-foundations) · [Continuous Normalizing Flows and Hutchinson Trace](flows_ebms.md#continuous-normalizing-flows-and-hutchinson-trace) · [DDIM and High-Order Diffusion Samplers](#ddim-and-high-order-diffusion-samplers) · **Learn more:** [Score-Based Generative Modeling through SDEs](https://arxiv.org/abs/2011.13456) · [EDM](https://arxiv.org/abs/2206.00364)

---

### DDIM and High-Order Diffusion Samplers

**What:** DDIM predicts the clean sample, then re-noises it to a lower level with the same predicted noise, which allows large jumps. It is a first-order solver of the probability flow ODE. Higher-order solvers such as Heun and DPM-Solver use extra or past evaluations to follow the curved path in fewer network calls.

**Why/When:** Cutting sampling from 1000 steps to roughly 10–50 with no retraining, and whenever you need repeatable noise-to-image maps.

**Key eq:** Data at $t = 0$, noise at $t = T$, jump from $t$ down to $s \lt t$. Here $\eta_{\mathrm{ddim}} = 0$ is deterministic, $\eta_{\mathrm{ddim}} = 1$ recovers DDPM noise, and $\lambda_t = \log(a_t / \sigma_t)$ is half the log-SNR, with $a_t = \sqrt{\bar\alpha_t}$ and $\sigma_t = \sqrt{1 - \bar\alpha_t}$. The EDM form uses the rescaled state $\bar x = x_t / a_t$ and noise level $\sigma = \sigma_t / a_t$:

$$
x_s = \sqrt{\bar\alpha_s} \hat x_0 + \sqrt{1 - \bar\alpha_s - \sigma_\eta^2} \epsilon_\theta + \sigma_\eta z, \qquad \sigma_\eta = \eta_{\mathrm{ddim}} \sqrt{\frac{1 - \bar\alpha_s}{1 - \bar\alpha_t}} \sqrt{1 - \frac{\bar\alpha_t}{\bar\alpha_s}}
$$

$$
\mathrm{EDM \ form}: \frac{d\bar x}{d\sigma} = \frac{\bar x - D_\theta(\bar x, \sigma)}{\sigma}, \qquad D_\theta = \hat x_0
$$

**Example:**

```python
import numpy as np
D = lambda x, s: x * 0.25 / (0.25 + s * s)               # data N(0, 0.25), exact denoiser; sigma 80 noise, 0 data
def run(N, kind):                                        # relative error; Heun costs 2N - 1 calls, the others N
    g = np.r_[np.linspace(80**(1/7), 0.002**(1/7), N)**7, 0.0]; x, old = 80.0, 0
    for i, (s, n) in enumerate(zip(g, g[1:])):
        d = use = D(x, s)                                # DDIM: keep d, shrink the noise part by n / s
        if kind == "2M" and i and n > 0: use = d + (d - old) * np.log(s / n) / np.log(g[i-1] / s) / 2
        y = use + n / s * (x - use); old = d             # 2M extrapolates d in lambda = -log(sigma)
        x = x + (n - s) * ((x - d) / s + (y - D(y, n)) / n) / 2 if kind == "heun" and n > 0 else y
    return round(float(x / (80 * (0.25 / 6400.25)**0.5) - 1), 3)
print(run(9, "ddim"), run(5, "heun"), run(9, "2M"))      # -0.301 1.516 0.157
print(run(35, "ddim"), run(18, "heun"), run(35, "2M"))   # -0.08 0.055 0.014
```

**Gotchas & Edge Cases:**

- **Compare network calls, not steps:** Heun calls the network twice per step except on the last, so 18 steps cost 35 calls. Multistep solvers such as DPM-Solver++(2M) reuse the previous output and cost one call per step.
- **Higher order can lose at very few steps:** at 9 calls in the example, Heun has relative error 1.516 against DDIM's -0.301. At 35 calls Heun wins with 0.055 against -0.08, and 2M reaches 0.014.
- **Two log-SNR conventions:** DPM-Solver uses $\lambda = \log(a_t / \sigma_t)$, half of $\log(a_t^2 / \sigma_t^2)$ used elsewhere. Mixing them doubles or halves every exponential step.
- **Infinite endpoints in log-SNR:** $\lambda = +\infty$ at clean data and $-\infty$ at zero terminal SNR. Solvers in $\lambda$ switch to a first-order final step and need a tiny floor on $\bar\alpha_T$, or the first step returns NaN.
- **Step spacing can skip the noisy end:** 50 "leading" steps with an offset of 1 start at $t = 981$, not 1000, while the initial sample is still pure noise. Use "trailing" spacing, which includes the last training step.
- **The final target matters:** ending at $\bar\alpha_0 = 1$ returns $\hat x_0$; ending at the first array entry leaves slight noise. In diffusers this is `set_alpha_to_one` for DDIM.
- **Ancestral samplers do not converge:** any sampler with fresh noise (DDPM, $\eta_{\mathrm{ddim}} \gt 0$, "a" variants) changes the image as the step count changes. Only deterministic solvers approach a fixed image for a given seed.
- **Inversion is approximate:** running DDIM from data to noise uses $\epsilon_\theta$ at the wrong end of each step. Errors stay small without guidance and grow quickly with large guidance scales.
- **Guidance makes the ODE stiff:** large scales magnify the network's variation in $x$, and high-order $\epsilon$-based solvers can diverge. Data-prediction multistep solvers at order 2 are the safer default.
- **Schedule and solver are separate choices:** the EDM grid uses $\rho = 7$ from $\sigma = 80$ to 0.002 and assumes data standard deviation 0.5. Copying those endpoints to latents with another scale wastes steps or cuts off noise.

**See:** [Score-Based SDEs and Probability Flow ODE](#score-based-sdes-and-probability-flow-ode) · [Classifier-Free Guidance and Guidance Schedules](#classifier-free-guidance-and-guidance-schedules) · [Distillation, Consistency Models, and Reflow](flow_matching.md#distillation-consistency-models-and-reflow) · **Learn more:** [DDIM](https://arxiv.org/abs/2010.02502) · [DPM-Solver](https://arxiv.org/abs/2206.00927) · [EDM](https://arxiv.org/abs/2206.00364) · [DPM-Solver++ (arXiv:2211.01095)](https://arxiv.org/abs/2211.01095)

---

### Classifier-Free Guidance and Guidance Schedules

**What:** One network is trained with and without its condition by randomly dropping the condition. At sampling time the two predictions are extrapolated: start from the unconditional one and move past the conditional one. This sharpens agreement with the prompt and costs diversity, and the scale can vary with noise level.

**Why/When:** Nearly every text-to-image and text-to-video model, class-conditional generation, and conditional action or audio diffusion.

**Key eq:** Data at $t = 0$, noise at $t = T$, null condition $\varnothing$, scale $s$. The original paper writes $w = s - 1$, so its "no guidance" is $w = 0$ and here it is $s = 1$:

$$
\tilde\epsilon = \epsilon_\theta(x_t, \varnothing) + s \left[ \epsilon_\theta(x_t, c) - \epsilon_\theta(x_t, \varnothing) \right] = (1 + w) \epsilon_\theta(x_t, c) - w \epsilon_\theta(x_t, \varnothing)
$$

$$
\mathrm{rescale}: \tilde x_{\mathrm{out}} = \phi \tilde x \frac{\mathrm{std}(x_{\mathrm{cond}})}{\mathrm{std}(\tilde x)} + (1 - \phi) \tilde x, \qquad \mathrm{interval}: s(t) = s \ \mathrm{for} \ t \in [t_{\mathrm{lo}}, t_{\mathrm{hi}}], \ \mathrm{else} \ 1
$$

**Example:**

```python
import numpy as np
mc, vc, vu = 1.0, 0.25, 1.0                             # p(x|c) = N(1, 0.25), p(x) = N(0, 1), both scores exact
def sample(scale, lo=0.0, hi=1e9):                      # ODE from sigma 80 (noise) to 0; guided for lo <= sigma <= hi
    x, g = np.array([-80.0, 80.0]), np.geomspace(80, 1e-3, 4001)
    for s, n in zip(g, g[1:]):
        eu, ec = s * x / (vu + s * s), s * (x - mc) / (vc + s * s)
        x = x + (n - s) * (eu + (scale if lo <= s <= hi else 1.0) * (ec - eu))
    return round(float(x.mean()), 2), round(float(np.ptp(x) / 2), 2)    # mean and std of the samples
print(sample(1.0), sample(3.0), sample(3.0, 0.3, 2.0))  # (0.99, 0.5) (1.5, 0.12) (1.38, 0.18)
prec = 3 / vc - 2 / vu                                  # the tilted density p(x|c)^3 p(x)^-2
print(round(3 * mc / vc / prec, 2), round(prec ** -0.5, 2))             # 1.2 0.32
```

**Gotchas & Edge Cases:**

- **Off-by-one scale:** $s = 1 + w$. A paper's $w = 6.5$ is `guidance_scale=7.5` in diffusers. There, values of 1 or less switch guidance off for standard pipelines.
- **It does not sample the tilted density:** at $s = 3$ the exact ODE gives mean 1.5 and standard deviation 0.12, while $p(x \mid c)^3 p(x)^{-2}$ has 1.2 and 0.32. Guided scores at different noise levels do not belong to one diffused distribution.
- **Diversity falls fast:** the true conditional standard deviation is 0.5, and guidance at $s = 3$ leaves 0.12. Restricting it to $0.3 \le \sigma \le 2$ gives 0.18, with a mean closer to the true value of 1.
- **Saturation is a variance problem:** if both predictions have unit variance and correlation 0.99, $s = 7.5$ yields standard deviation 1.41. Lin et al. rescale toward the conditional standard deviation and found $s = 7.5$, $\phi = 0.7$ to work well.
- **Swapped batch halves:** pipelines stack `[uncond, cond]` and split the output. Reversing the order turns $s = 7.5$ into $s = -6.5$, which pushes samples away from the prompt.
- **The null condition must match training:** an empty-prompt embedding, a learned null token and a zero vector are different inputs. Use whichever one replaced dropped conditions. Negative prompts put real text in that slot, which the model never saw as a null.
- **Drop rate:** the paper found 0.1 and 0.2 about equal and 0.5 consistently worse. With no dropout, the unconditional branch is untrained and guidance is noise. With several conditions, decide whether they drop jointly or independently.
- **Two network calls per step:** guidance doubles compute, or doubles the batch. Guidance-distilled models take the scale as an input and use one call, so applying ordinary guidance on top guides twice.
- **Guide any target, but convert consistently:** the combination is the same in $\epsilon$, $x_0$, $v$ or velocity space because the maps are affine at fixed $x_t$. Clipping or thresholding between conversion and combination breaks that equality.
- **Best scale depends on the metric:** DiT-XL/2 reports its FID of 2.27 at $s = 1.5$, far below typical text-to-image settings. Alignment scores keep rising after FID starts to worsen, so report the scale with every number.

**See:** [Conditional GANs, StyleGAN, and PatchGAN](gans.md#conditional-gans-stylegan-and-patchgan) · [Repetition Penalties and Contrastive Decoding](../04_llm_training/decoding.md#repetition-penalties-and-contrastive-decoding) · [DDIM and High-Order Diffusion Samplers](#ddim-and-high-order-diffusion-samplers) · **Learn more:** [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598) · [Common Diffusion Noise Schedules and Sample Steps are Flawed](https://arxiv.org/abs/2305.08891)

---

### Latent Diffusion, DiT, and Noise Schedules

**What:** Latent diffusion runs the denoiser in the compressed space of a frozen autoencoder, which removes most of the spatial cost. DiT replaces the U-Net with a Transformer over latent patches, conditioned through adaptive layer norm. The noise schedule decides how much signal survives at each time and must suit the latent scale and resolution.

**Why/When:** The standard stack for high-resolution image and video generation, and the first place to look when samples have washed-out contrast.

**Key eq:** Data at $t = 0$, noise at $t = T$. Encoder $E$, latent scale $c_{\mathrm{vae}}$, spatial factor $f$, patch size $p$, condition embedding $y$:

$$
z_0 = c_{\mathrm{vae}} E(x), \qquad N_{\mathrm{tok}} = \frac{H}{f p} \cdot \frac{W}{f p}, \qquad h \leftarrow h + \alpha_{\mathrm{gate}}(y) \odot F\big( (1 + \gamma_{\mathrm{ada}}(y)) \odot \mathrm{LN}(h) + \beta_{\mathrm{ada}}(y) \big)
$$

$$
\sqrt{\bar\alpha_t'} = \left( \sqrt{\bar\alpha_t} - \sqrt{\bar\alpha_T} \right) \frac{\sqrt{\bar\alpha_1}}{\sqrt{\bar\alpha_1} - \sqrt{\bar\alpha_T}} \quad \mathrm{(zero \ terminal \ SNR \ rescale)}
$$

**Example:**

```python
import torch
b = torch.linspace(0.00085**0.5, 0.012**0.5, 1000, dtype=torch.float64)**2   # SD v1 "scaled_linear"
r = (1 - b).cumprod(0).sqrt()                                  # sqrt(alpha_bar) for t = 1..1000, noise at the end
z = (r - r[-1]) * r[0] / (r[0] - r[-1])                        # zero-terminal-SNR rescale
print(round(r[-1].item(), 6), round((r[-1]**2 / (1 - r[-1]**2)).item(), 6))  # 0.068265 0.004682
print(z[-1].item(), z[0].item() == r[0].item())                # 0.0 True
f, p, H = 8, 2, 256
lat = torch.zeros(1, 4, H // f, H // f)                        # 4-channel latent
tok = torch.nn.Conv2d(4, 1152, p, p)(lat).flatten(2).transpose(1, 2)         # DiT-XL/2 width
print(tuple(lat.shape), tuple(tok.shape), 3 * H * H / lat.numel())           # (1, 4, 32, 32) (1, 256, 1152) 48.0
```

**Gotchas & Edge Cases:**

- **Terminal SNR is not zero:** the SD v1 schedule leaves $\sqrt{\bar\alpha_T} = 0.068$ of the signal at $t = T$. The model learns to read overall brightness from it, then starts from pure noise at inference, which pulls images toward medium gray.
- **Zero terminal SNR needs three changes:** rescale the schedule, train with $v$ (or $x_0$) prediction, and sample from the last timestep. With $\epsilon$ prediction the final step carries no information about $x_0$.
- **Latent scale is part of the model:** the SD v1 autoencoder uses 0.18215, which corresponds to a raw latent standard deviation near 5.49. Multiply after encoding and divide before decoding. Autoencoders with a shift compute $(z - \mathrm{shift}) \times \mathrm{scale}$, so undo it in reverse order.
- **"Linear" has two meanings:** `scaled_linear` interpolates $\sqrt{\beta_t}$, not $\beta_t$. With the SD endpoints, true linear betas give $\bar\alpha_T = 0.00158$ instead of 0.00466, so mixing them shifts every noise level.
- **The cosine schedule still needs care:** Improved DDPM clips $\beta_t$ at 0.999, which leaves a tiny nonzero $\bar\alpha_T$, about $2.4 \times 10^{-9}$. That is close to zero for $v$ prediction and disastrous to divide by for $\epsilon$ prediction.
- **Higher resolution needs more noise:** neighboring pixels are redundant, so the same $\bar\alpha_t$ hides less structure in a larger image. Doubling height and width is commonly offset by lowering log-SNR by $2 \log 2$.
- **Patch size drives cost:** at $f = 8$, $p = 2$ there are 256 tokens at 256×256 and 4096 at 1024×1024. Halving $p$ gives four times the tokens and 16 times the attention pairs.
- **Zero initialization is deliberate:** adaLN-Zero starts every gate $\alpha_{\mathrm{gate}}$ at 0, so each block begins as the identity. A generic weight-init pass applied afterward removes this. In DiT's ablation, FID was nearly half that of in-context conditioning at 400K steps.
- **The autoencoder caps quality:** detail lost in $E$ cannot be recovered by the denoiser, which shows up in small text and faces. Measure reconstruction first. Some decoders also overflow in FP16 and return black images, so decode in FP32 or BF16.
- **Output channels and time units:** DiT predicts noise and variance, so 4 latent channels become 8 outputs that must be split before sampling. It also expects $t$ in 0–999; passing $t \in [0, 1]$ makes all timesteps look alike.

**See:** [Latent Spaces for Modern Generative Pipelines](autoencoders_vae.md#latent-spaces-for-modern-generative-pipelines) · [Patch Embeddings and Standard ViT Architecture](../12_computer_vision/vision_transformers.md#patch-embeddings-and-standard-vit-architecture) · [U-Net, Skip Connections, and Dense Decoders](../12_computer_vision/segmentation.md#u-net-skip-connections-and-dense-decoders) · [Time Sampling, Logit-Normal Weighting, and Shifting](flow_matching.md#time-sampling-logit-normal-weighting-and-shifting) · [DiT Video Architectures and Spatiotemporal Attention](../16_world_models/video_world_models.md#dit-video-architectures-and-spatiotemporal-attention) · **Learn more:** [Latent Diffusion](https://arxiv.org/abs/2112.10752) · [DiT](https://arxiv.org/abs/2212.09748) · [Common Diffusion Noise Schedules and Sample Steps are Flawed](https://arxiv.org/abs/2305.08891)
