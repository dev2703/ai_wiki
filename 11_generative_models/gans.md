# Generative Adversarial Networks
> Scope: minimax objective and JS divergence, non-saturating loss and mode collapse, WGAN and gradient penalty, spectral normalization and stabilizers, conditional GANs, StyleGAN2 and PatchGAN · **Related:** [README.md](README.md) · [autoencoders_vae.md](autoencoders_vae.md) · [flows_ebms.md](flows_ebms.md) · [diffusion.md](diffusion.md) · [flow_matching.md](flow_matching.md)

### GAN Minimax Objective and JS Divergence

**What:** A generator $G$ maps noise to samples while a discriminator $D$ estimates the probability that an input is real. They play a minimax game on binary cross-entropy. With an optimal discriminator, the generator minimizes the Jensen–Shannon divergence between data and generated distributions, and no explicit likelihood is needed.

**Why/When:** One-step image synthesis, adversarial losses for tokenizers and super-resolution, and one-step distillation of diffusion models.

**Key eq:** Data density $p_d$, generator density $p_g$, value $V$:

$$
\min_G \max_D V(D, G) = \mathbb{E}_{x \sim p_d}[\log D(x)] + \mathbb{E}_{z \sim p(z)}[\log(1 - D(G(z)))]
$$

$$
D^{\ast}(x) = \frac{p_d(x)}{p_d(x) + p_g(x)}, \qquad V(D^{\ast}, G) = -\log 4 + 2 D_{\mathrm{JS}}(p_d \Vert p_g)
$$

**Example:**

```python
import numpy as np
p, g = np.array([0.6, 0.3, 0.1, 0.0]), np.array([0.1, 0.2, 0.3, 0.4])   # data and generator pmfs
kl = lambda a, b: np.sum(a[a > 0] * np.log(a[a > 0] / b[a > 0]))
D = p / (p + g); on = p > 0                                            # optimal discriminator
V = np.sum(p[on] * np.log(D[on])) + np.sum(g * np.log(1 - D))
js = 0.5 * kl(p, (p + g) / 2) + 0.5 * kl(g, (p + g) / 2)
print(D.round(3).tolist())  # [0.857, 0.6, 0.25, 0.0]
print(round(V, 4), round(-np.log(4) + 2 * js, 4), round(js, 4))  # -0.8485 -0.8485 0.2689
print(round(-np.log(4), 4), round(2 * np.log(2) - np.log(4), 4))  # -1.3863 0.0
```

**Gotchas & Edge Cases:**

- **The range of the value is fixed:** $V(D^{\ast}, G)$ runs from -1.3863 when the distributions match to 0 when they do not overlap. The discriminator loss is $-V$, so 1.386 is the "cannot tell" level, or 0.693 in code that averages the real and fake terms.
- **Loss at 1.386 is ambiguous:** it appears at the optimum, and also when the discriminator is too weak or broken. Check samples and discriminator accuracy on held-out real data.
- **A perfect discriminator gives no signal:** when supports do not overlap, the JS divergence is $\log 2$ everywhere and its gradient is zero. Images on low-dimensional manifolds make this the usual case, not a corner case.
- **The JS result needs an optimal discriminator:** the proof works in the space of densities with unlimited capacity. Alternating gradient steps on networks optimize something else and can cycle around the equilibrium.
- **Minimax is not maximin:** if the generator is fully optimized against a frozen discriminator, it puts all mass on the point with the highest score. Swapping the order of optimization changes the solution.
- **The optimal logit is a log density ratio:** $\log D^{\ast} - \log(1 - D^{\ast}) = \log(p_d / p_g)$. This holds for balanced batches; with real fraction $\pi$ the logit gains $\log(\pi / (1 - \pi))$.
- **Smooth only the real labels:** with real target 0.9 the optimum becomes $0.9 p_d / (p_d + p_g)$. A nonzero fake target adds $p_g$ to the numerator and rewards the generator for keeping its current mistakes.
- **Detach fakes in the discriminator step only:** `D(G(z).detach())` avoids useless generator gradients. Detaching in the generator step gives the generator no gradient at all, and training continues without an error.
- **Clear the discriminator gradients:** the generator step also fills `.grad` in the discriminator. Without `zero_grad()` before its next update, the discriminator takes a step that helps the generator.
- **Use logits:** `BCEWithLogitsLoss` stays accurate for large scores. `BCELoss` clamps each log at -100, which hides saturation behind a finite number.

**See:** [JS Divergence, TV, and Wasserstein](../00_math/information_theory.md#js-divergence-tv-and-wasserstein) · [Cross-Entropy](../00_math/information_theory.md#cross-entropy) · [Non-Saturating Loss and Mode Collapse](#non-saturating-loss-and-mode-collapse) · [Distillation, Consistency Models, and Reflow](flow_matching.md#distillation-consistency-models-and-reflow) · **Learn more:** [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661) · [From GAN to WGAN (Lil'Log)](https://lilianweng.github.io/posts/2017-08-20-gan/)

---

### Non-Saturating Loss and Mode Collapse

**What:** The minimax generator loss has almost no gradient when the discriminator confidently rejects fakes, which is the normal state early in training. The non-saturating loss maximizes $\log D(G(z))$ instead and keeps that gradient large. Mode collapse is when the generator covers only part of the data distribution.

**Why/When:** Default generator loss in the original GAN practice and in StyleGAN. Mode collapse is the main failure to test for in any adversarial model.

**Key eq:** Discriminator logit $\ell$ on a fake sample and sigmoid $\sigma(\ell)$. The last line holds for a discriminator fixed at the optimum for the current generator:

$$
\frac{\partial}{\partial \ell} \log(1 - \sigma(\ell)) = -\sigma(\ell), \qquad \frac{\partial}{\partial \ell}(-\log \sigma(\ell)) = -(1 - \sigma(\ell))
$$

$$
\nabla_\theta \mathbb{E}_{z}[-\log D^{\ast}(G_\theta(z))] = \nabla_\theta [D_{\mathrm{KL}}(p_g \Vert p_d) - 2 D_{\mathrm{JS}}(p_d \Vert p_g)]
$$

**Example:**

```python
import torch, torch.nn.functional as F, numpy as np
l = torch.tensor([-10.0, -5.0, 0.0, 5.0], requires_grad=True)             # D logits on fake samples
mm, = torch.autograd.grad((-F.softplus(l)).sum(), l)                      # G minimizes log(1 - D)
ns, = torch.autograd.grad(F.softplus(-l).sum(), l)                        # G minimizes -log D
print([f"{v:.5f}" for v in mm.tolist()])  # ['-0.00005', '-0.00669', '-0.50000', '-0.99331']
print([f"{v:.5f}" for v in ns.tolist()])  # ['-0.99995', '-0.99331', '-0.50000', '-0.00669']
kl = lambda a, b: float(np.sum(a * np.log(np.where(a > 0, a / b, 1.0))))
p, one, wide = np.array([.495, .01, .495]), np.array([.98, .01, .01]), np.array([.3, .4, .3])
js = lambda a, b: 0.5 * kl(a, (a + b) / 2) + 0.5 * kl(b, (a + b) / 2)     # two modes, thin bridge between
score = lambda g: [round(v, 3) for v in (kl(p, g), kl(g, p), js(p, g))]
print(score(one), score(wide))  # [1.593, 0.63, 0.191] [0.459, 1.175, 0.143]
```

**Gotchas & Edge Cases:**

- **The gradient gap is large:** at $\ell = -5$ the minimax gradient is 0.00669 and the non-saturating one is 0.99331, a factor of 148. Both push the logit up, so only the weighting of samples differs.
- **The non-saturating loss saturates at the other end:** when the generator already fools the discriminator, $\ell = 5$, its gradient is only 0.00669. That is harmless unless the discriminator stops learning.
- **Reverse KL tolerates missing modes:** in the example, a one-mode generator scores 0.63 in $D_{\mathrm{KL}}(p_g \Vert p_d)$, while one that covers both modes with extra mass between them scores 1.175. Forward KL ranks them the other way, 1.593 against 0.459.
- **The divergence story is only partial:** the non-saturating gradient also contains $-2 D_{\mathrm{JS}}$, which pushes the distributions apart. Collapse in practice comes as much from the training dynamics as from the divergence.
- **Do not hand-write the log:** in FP32, `torch.log(1 - torch.sigmoid(x))` is already `-inf` at 17, and in BF16 the sigmoid rounds to 1.0 at 6.25. Use `softplus(x)` for the fake term and `softplus(-x)` for the generator.
- **Loss curves do not show collapse:** the discriminator only sees whether samples look real, so a generator with ten perfect images can have a normal loss. Look at large grids with fixed and fresh noise.
- **A single FID number hides it too:** FID mixes fidelity and coverage. Report precision and recall, or the number of modes hit on a labeled dataset, and check for near-duplicates.
- **Too many generator steps cause collapse:** against a frozen discriminator, the best response is to map every $z$ to its favorite output, which the original paper calls "the Helvetica scenario". Keep the discriminator close to optimal.
- **Minibatch statistics help the discriminator see it:** a minibatch standard-deviation layer exposes low diversity. It makes the output of one sample depend on the others, so the discriminator batch composition now matters.
- **Evaluate the averaged generator:** raw weights oscillate, and an exponential moving average usually gives clearly better samples. Copy BatchNorm buffers as well, or recompute them.

**See:** [KL Divergence](../00_math/information_theory.md#kl-divergence) · [Log-Space Arithmetic and Log-Sum-Exp](../00_math/calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) · [GAN Minimax Objective and JS Divergence](#gan-minimax-objective-and-js-divergence) · [Spectral Normalization and GAN Stabilization](#spectral-normalization-and-gan-stabilization) · **Learn more:** [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661) · [From GAN to WGAN (Lil'Log)](https://lilianweng.github.io/posts/2017-08-20-gan/)

---

### Wasserstein GAN and Gradient Penalty

**What:** WGAN replaces the classifier with a critic $f$ that outputs an unbounded score and estimates the Wasserstein-1 distance, which gives useful gradients even without overlap. The critic must be 1-Lipschitz. WGAN clips weights to enforce this, while WGAN-GP penalizes critic gradient norms that differ from 1.

**Why/When:** Unstable GAN training, disjoint supports, and any case where a loss that tracks sample quality is useful.

**Key eq:** Critic loss with gradient-penalty weight $\lambda_{\mathrm{GP}}$ and one $u \sim \mathcal{U}[0, 1]$ per sample:

$$
W_1(p_d, p_g) = \sup_{\Vert f \Vert_L \le 1} \mathbb{E}_{x \sim p_d}[f(x)] - \mathbb{E}_{\tilde x \sim p_g}[f(\tilde x)]
$$

$$
\mathcal{L}_f = \mathbb{E}_{\tilde x \sim p_g}[f(\tilde x)] - \mathbb{E}_{x \sim p_d}[f(x)] + \lambda_{\mathrm{GP}} \mathbb{E}_{\hat x}[(\Vert \nabla_{\hat x} f(\hat x) \Vert_2 - 1)^2], \qquad \hat x = u x + (1 - u) \tilde x
$$

**Example:**

```python
import torch
torch.manual_seed(0)
def gp(critic, real, fake, lam=10.0, per_sample=True):
    u = torch.rand(len(real), 1, 1, 1)                                   # one coefficient per sample
    x = (u * real + (1 - u) * fake).requires_grad_(True)
    g, = torch.autograd.grad(critic(x).sum(), x, create_graph=True)      # sum gives per-sample gradients
    n = g.flatten(1).norm(dim=1) if per_sample else g.norm()             # [B] vs one scalar
    return round((lam * (n - 1) ** 2).mean().item(), 2)
real, fake = torch.randn(4, 3, 8, 8), torch.randn(4, 3, 8, 8)
v = torch.randn(3, 8, 8); v = 3 * v / v.norm()                           # linear critic, gradient norm 3
f = lambda x: (x * v).sum((1, 2, 3))
print(gp(f, real, fake), gp(f, real, fake, per_sample=False), gp(lambda x: 0 * f(x), real, fake))  # 40.0 250.0 10.0
```

**Gotchas & Edge Cases:**

- **Take the norm per sample:** a linear critic with gradient norm 3 should cost $10 (3 - 1)^2 = 40$. One norm over the whole batch of 4 gives 6 and a penalty of 250, and the error grows with batch size. A flat critic costs exactly 10, so a penalty stuck there means constant output.
- **A hand-written norm can return NaN:** `g.pow(2).sum().sqrt()` has an infinite derivative at 0 and gives NaN gradients there. `g.norm()` uses subgradient 0; otherwise add a small constant inside the root.
- **`create_graph=True` is required:** without it the penalty has no graph back to the critic weights. The number is still logged correctly, but it trains nothing.
- **Some kernels have no second derivative:** `scaled_dot_product_attention` with the flash backend raises "derivative ... is not implemented" on double backward (checked on CPU in PyTorch 2.10). Select the math backend for the critic.
- **No BatchNorm in the critic:** the penalty assumes that each output depends on one input. LayerNorm, or no normalization, keeps per-sample gradients valid.
- **Interpolation weights need shape `[B, 1, 1, 1]`:** a `[B]` tensor broadcasts against width. It raises an error in most cases but passes silently when batch size equals image width.
- **The critic has no sigmoid and no log:** its loss can be negative and has no natural scale. $-\mathcal{L}_f$ without the penalty estimates the distance only up to the Lipschitz constant, so compare runs with the same critic only.
- **The constraint is only enforced on lines:** the penalty is sampled between real and fake points, so the critic can be steep elsewhere. The estimate is not a certified Wasserstein distance.
- **Defaults differ between the papers:** WGAN uses clipping at 0.01, RMSProp at 5e-5 and 5 critic steps, and reports trouble with momentum. WGAN-GP uses Adam at 1e-4 with $\beta_1 = 0$, $\beta_2 = 0.9$ and also 5 critic steps.
- **Loss scaling needs care in FP16:** gradients from `autograd.grad` on a scaled output are scaled too. Unscale them before computing the norm, or the target of 1 is meaningless.

**See:** [JS Divergence, TV, and Wasserstein](../00_math/information_theory.md#js-divergence-tv-and-wasserstein) · [Taylor Expansion and Lipschitz Smoothness](../00_math/calculus_autodiff.md#taylor-expansion-and-lipschitz-smoothness) · [Forward vs Reverse-Mode Autodiff](../00_math/calculus_autodiff.md#forward-vs-reverse-mode-autodiff) · [Energy-Based Models and Partition Functions](flows_ebms.md#energy-based-models-and-partition-functions) · **Learn more:** [Wasserstein GAN](https://arxiv.org/abs/1701.07875) · [Improved Training of Wasserstein GANs](https://arxiv.org/abs/1704.00028)

---

### Spectral Normalization and GAN Stabilization

**What:** Spectral normalization divides each discriminator weight matrix by its largest singular value, estimated with one cheap power-iteration step per update. This bounds the Lipschitz constant of the network without extra backward passes. It is commonly combined with hinge loss, an R1 penalty on real data and separate learning rates.

**Why/When:** Stabilizing discriminators for images and for tokenizer training, and bounding energy functions in energy-based models.

**Key eq:** Largest singular value $s_{\max}(W)$ with power-iteration vectors $u, v$; the hinge discriminator loss; and the R1 penalty with weight $\gamma_{R1}$:

$$
\bar W = \frac{W}{s_{\max}(W)}, \qquad v \leftarrow \frac{W^\top u}{\Vert W^\top u \Vert_2}, \qquad u \leftarrow \frac{W v}{\Vert W v \Vert_2}, \qquad s_{\max}(W) \approx u^\top W v
$$

$$
\mathcal{L}_D = \mathbb{E}_{p_d}[\max(0, 1 - D(x))] + \mathbb{E}_{p_g}[\max(0, 1 + D(\tilde x))], \qquad R_1 = \frac{\gamma_{R1}}{2} \mathbb{E}_{p_d} \Vert \nabla_x D(x) \Vert_2^2
$$

**Example:**

```python
import torch
from torch.nn.utils.parametrizations import spectral_norm
torch.manual_seed(0)
conv = torch.nn.Conv2d(1, 1, 3, padding=1, padding_mode="circular", bias=False)
torch.nn.init.ones_(conv.weight)
op = lambda W, n=16: torch.linalg.svdvals(torch.fft.fft2(W, s=(n, n)).permute(2, 3, 0, 1)).max().item()
print(round(torch.linalg.matrix_norm(conv.weight.flatten(1), 2).item(), 3), round(op(conv.weight), 3))  # 3.0 9.0
sn = spectral_norm(conv); x = torch.ones(1, 1, 16, 16)
print(round(torch.linalg.matrix_norm(sn.weight.flatten(1), 2).item(), 3), round((sn(x).norm() / x.norm()).item(), 3))  # 1.0 3.0
```

**Gotchas & Edge Cases:**

- **The norm is of the reshaped kernel, not of the convolution:** the paper and PyTorch flatten the kernel to `[out, in * h * w]`. For an all-ones 3×3 kernel that gives 3.0, while the true operator norm is 9.0, so the normalized layer still amplifies by 3.0.
- **The network bound is a product:** ten layers with norm 1.1 allow 2.59, and ten with 0.9 allow 0.35. Small per-layer errors compound, and the bound is usually far above the real Lipschitz constant.
- **Residual blocks are not 1-Lipschitz:** $x + F(x)$ with a 1-Lipschitz $F$ is bounded by 2 per block. Dot-product attention has no global Lipschitz constant, even with normalized projections.
- **Power iteration runs only in training mode:** PyTorch's parametrization does 15 iterations at setup and then `n_power_iterations=1` per access of `weight` in `train()`. In `eval()` it reuses the stored vectors, so loading weights without those buffers gives wrong outputs. Wrap repeated reads in `torch.nn.utils.parametrize.cached()`.
- **Weight decay does little here:** the output depends only on the direction of $W$, so decay shrinks the raw weight and raises the effective learning rate without limiting the function.
- **Hinge loss is for the discriminator only:** the generator loss is $-\mathbb{E}[D(G(z))]$ without a clamp. Applying a hinge to the generator removes its gradient on samples that already score well.
- **Zero hinge loss stops learning:** real scores above 1 and fake scores below -1 give no discriminator gradient. A loss at 0.0 for many steps means the discriminator has won.
- **R1 pulls toward 0, WGAN-GP toward 1:** R1 is computed on real images only and its target gradient is zero. Reusing gradient-penalty code with the "minus 1" term gives a different regularizer.
- **Lazy regularization needs rescaling:** StyleGAN2 applies R1 every 16 discriminator steps and multiplies it by 16. It also adjusts the Adam learning rate and betas. Skipping the multiplier weakens R1 sixteenfold.
- **Momentum is usually lowered:** GAN recipes often use Adam $\beta_1 = 0$ or 0.5 instead of 0.9, because the target moves with the opponent.

**See:** [SVD and Low-Rank Approximation](../00_math/linear_algebra.md#svd-and-low-rank-approximation) · [GroupNorm, InstanceNorm, and Weight Norm](../02_deep_learning/regularization_norm.md#groupnorm-instancenorm-and-weight-norm) · [Adam](../02_deep_learning/optimizers.md#adam) · [Wasserstein GAN and Gradient Penalty](#wasserstein-gan-and-gradient-penalty) · **Learn more:** [Spectral Normalization for GANs](https://arxiv.org/abs/1802.05957) · [Analyzing and Improving StyleGAN (StyleGAN2)](https://arxiv.org/abs/1912.04958) · [Which Training Methods for GANs Actually Converge? (arXiv:1801.04406)](https://arxiv.org/abs/1801.04406)

---

### Conditional GANs, StyleGAN, and PatchGAN

**What:** Conditional GANs give both networks an input such as a label or image. StyleGAN maps noise to a style vector that modulates every generator layer. PatchGAN scores overlapping patches instead of the whole image, so the adversarial loss acts on local texture while another loss handles global structure.

**Why/When:** Image-to-image translation, face synthesis and editing, and the adversarial term in VQGAN and latent-diffusion tokenizers.

**Key eq:** Condition $y$, L1 weight $\lambda_{L1}$, and StyleGAN2 weight modulation with style scale $s_i$ for input channel $i$, output channel $j$ and kernel position $k$:

$$
\min_G \max_D \mathbb{E}[\log D(y, x)] + \mathbb{E}[\log(1 - D(y, G(y, z)))] + \lambda_{L1} \mathbb{E} \Vert x - G(y, z) \Vert_1
$$

$$
w_{ijk}^{\prime} = s_i w_{ijk}, \qquad w_{ijk}^{\prime\prime} = \frac{w_{ijk}^{\prime}}{\sqrt{\sum_{i, k} (w_{ijk}^{\prime})^2 + \epsilon_{\mathrm{demod}}}}
$$

**Example:**

```python
import torch, torch.nn as nn, torch.nn.functional as F
layers, r = [(4, 2), (4, 2), (4, 2), (4, 1), (4, 1)], 1            # PatchGAN (kernel, stride) list
for k, s in reversed(layers): r = (r - 1) * s + k
net = nn.Sequential(*[nn.Conv2d(3 if i == 0 else 1, 1, k, s, 1) for i, (k, s) in enumerate(layers)])
print(r, list(net(torch.zeros(1, 3, 256, 256)).shape))  # 70 [1, 1, 30, 30]
torch.manual_seed(0); B, C = 2, 64                                 # StyleGAN2 modulated convolution
x, w, s = torch.randn(B, C, 64, 64), torch.randn(C, C, 3, 3), torch.rand(B, C) * 9 + 1
mod = w[None] * s[:, None, :, None, None]                          # scale input channels per sample
dem = mod / (mod.square().sum((2, 3, 4), keepdim=True) + 1e-8).sqrt()
conv = lambda k: F.conv2d(x.reshape(1, B * C, 64, 64), k.reshape(B * C, C, 3, 3), groups=B).std()
print(round(conv(mod).item(), 1), round(conv(dem).item(), 2))  # 144.4 1.0
```

**Gotchas & Edge Cases:**

- **"70×70" is a receptive field, not a crop size:** the pix2pix discriminator is an ordinary convolutional network. A 256×256 input gives a 30×30 grid of logits, each of which sees 70×70 pixels, and the loss averages them.
- **Larger patches are not better:** on Cityscapes labels to photos, pix2pix reports class IOU of 0.10, 0.17, 0.17 and 0.11 for patches of 1, 16, 70 and 286. The full-image discriminator has more parameters and is harder to train.
- **PatchGAN does not check global layout:** errors farther apart than the receptive field are invisible to it. It relies on the L1 or perceptual term, which pix2pix weights at 100.
- **The discriminator must see the condition:** if $y$ is not concatenated to the input, the generator can produce realistic images that ignore it. Also show real images with wrong conditions if alignment is weak.
- **Paired models tend to ignore noise:** pix2pix found that the generator learned to ignore $z$ and used dropout as the noise source at both training and test time, which gave only minor variation. Do not expect diverse outputs from it.
- **Demodulation assumes unit-variance independent inputs:** the example drops the output standard deviation from 144.4 to 1.0 with random inputs. Correlated feature maps break the assumption, so the output scale is only approximately controlled.
- **Demodulation replaced instance normalization for a reason:** normalizing each feature map let the generator hide a signal spike, seen as water-droplet artifacts. Adding instance norm back brings them back.
- **The small constant vanishes in FP16:** 1e-8 is below the smallest FP16 subnormal (about 6e-8) and rounds to 0. Compute demodulation in FP32 or normalize weights and styles first.
- **Per-sample kernels need grouped convolution:** batch and channels are folded into one dimension with `groups=B`. A missing reshape mixes samples without raising an error in some layouts.
- **Transposed convolutions leave a grid:** when the kernel size is not divisible by the stride, overlap is uneven. Use resize followed by convolution, or a divisible kernel (see [Pooling, Transposed Convolutions, and Checkerboard Artifacts](../12_computer_vision/cnns.md#pooling-transposed-convolutions-and-checkerboard-artifacts)).

**See:** [Latent Spaces for Modern Generative Pipelines](autoencoders_vae.md#latent-spaces-for-modern-generative-pipelines) · [Classifier-Free Guidance and Guidance Schedules](diffusion.md#classifier-free-guidance-and-guidance-schedules) · [GroupNorm, InstanceNorm, and Weight Norm](../02_deep_learning/regularization_norm.md#groupnorm-instancenorm-and-weight-norm) · **Learn more:** [Image-to-Image Translation with Conditional Adversarial Networks (pix2pix)](https://arxiv.org/abs/1611.07004) · [Analyzing and Improving StyleGAN (StyleGAN2)](https://arxiv.org/abs/1912.04958) · [Deconvolution and Checkerboard Artifacts (Distill)](https://distill.pub/2016/deconv-checkerboard/)
