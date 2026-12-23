# Autoencoders and VAEs
> Scope: bottleneck autoencoders, VAE ELBO, reparameterization and posterior collapse, beta-VAE, VQ-VAE codebooks, latent tokenizers for diffusion and autoregressive pipelines · **Related:** [README.md](README.md) · [gans.md](gans.md) · [flows_ebms.md](flows_ebms.md) · [diffusion.md](diffusion.md) · [flow_matching.md](flow_matching.md)

### Autoencoders and Bottleneck Representations

**What:** An autoencoder trains an encoder $z = f_\phi(x)$ and a decoder $\hat x = g_\theta(z)$ to reproduce the input. A bottleneck (few dimensions, sparsity, noise or quantization) stops it from learning the identity map, so $z$ keeps only what helps reconstruction. It is a compressor, not a generative model.

**Why/When:** Nonlinear dimensionality reduction, denoising pretraining, anomaly scoring by reconstruction error, and the first stage of latent generative models.

**Key eq:** Input dimension $D$, code dimension $d$, centered data with covariance eigenvalues $\lambda_1 \ge \dots \ge \lambda_D$. The second identity is the linear case under squared error:

$$
\min_{\phi, \theta} \mathbb{E}_{x} \Vert x - g_\theta(f_\phi(x)) \Vert_2^2, \qquad \min_{\mathrm{linear}} \mathbb{E}_{x} \Vert x - \hat x \Vert_2^2 = \sum_{i = d + 1}^{D} \lambda_i
$$

**Example:**

```python
import torch
torch.manual_seed(0); torch.set_default_dtype(torch.float64)
X = torch.randn(512, 3) * torch.tensor([3.0, 2.0, 0.5]); X -= X.mean(0)       # [N, D], centered
W, D = torch.randn(3, 2, requires_grad=True), torch.randn(2, 3, requires_grad=True)  # encoder, decoder
opt, mse = torch.optim.Adam([W, D], lr=0.02), lambda Y: ((Y - X) ** 2).sum(1).mean()
for _ in range(2000): opt.zero_grad(); mse(X @ W @ D).backward(); opt.step()
V = torch.linalg.svd(X, full_matrices=False)[2][:2]                           # top-2 PCA axes, [2, 3]
print(round(mse(X @ W @ D).item(), 4), round(mse(X @ V.T @ V).item(), 4))  # 0.2481 0.2481
print(round((torch.linalg.pinv(D) @ D - V.T @ V).abs().max().item(), 4))  # 0.0
print((torch.nn.functional.normalize(D, dim=1) @ V.T).abs().detach().numpy().round(2).tolist())  # [[0.91, 0.41], [0.57, 0.82]]
```

**Gotchas & Edge Cases:**

- **Linear autoencoders find the PCA subspace, not the PCA axes:** the example matches PCA loss (0.2481) and the projector exactly, yet its decoder rows are mixtures of the axes (absolute cosines 0.91 and 0.41). Any invertible matrix $R$ inserted after the encoder and undone in the decoder gives the same output. Run PCA on the reconstructions if you need ordered components.
- **Center the data first:** without bias terms, uncentered inputs make the first direction chase the mean. PCA equivalence assumes centered $x$ or learned biases.
- **A wide code learns nothing:** with $d \ge D$ and no other constraint, the identity gives zero loss. Overcomplete codes need sparsity, input noise or a KL term.
- **A narrow code is not a guarantee either:** a high-capacity nonlinear encoder and decoder can memorize a finite training set through a one-dimensional code. Judge the code on held-out reconstruction.
- **Sampling random codes fails:** nothing shapes the distribution of $z$, so a draw from $\mathcal{N}(0, I)$ usually lands where the decoder was never trained. Fit a density to the codes or use a VAE.
- **MSE blurs:** the minimizer is the conditional mean $\mathbb{E}[x \mid z]$, so detail that the code cannot determine is averaged out. L1 gives the conditional median, which is sharper at edges but still unimodal.
- **Low reconstruction error does not mean "normal":** autoencoders often reconstruct unseen but simple inputs well, such as flat images. Validate an anomaly threshold on real anomalies.
- **Reduction changes the reported number:** summing over dimensions gives 0.2481 here, while `F.mse_loss` with its default mean divides by $D = 3$ as well. Compare runs only under one reduction.
- **Match output activation to data range:** a sigmoid output cannot reach data normalized to $[-1, 1]$, and `tanh` cannot reach standardized pixels beyond 1. The loss then plateaus above zero for no visible reason.
- **Skip connections bypass the bottleneck:** a U-Net trained to copy its input ignores the low-resolution code. Keep encoder features out of the decoder if the code must carry the information.

**See:** [PCA](../01_classic_ml/dim_reduction.md#pca) · [SVD and Low-Rank Approximation](../00_math/linear_algebra.md#svd-and-low-rank-approximation) · [Loss Functions in Deep Learning](../02_deep_learning/nn_basics.md#loss-functions-in-deep-learning) · [Latent Spaces for Modern Generative Pipelines](#latent-spaces-for-modern-generative-pipelines) · **Learn more:** [From Autoencoder to Beta-VAE (Lil'Log)](https://lilianweng.github.io/posts/2018-08-12-vae/)

---

### Variational Autoencoders and the ELBO

**What:** A VAE is a latent-variable model $p_\theta(x \mid z) p(z)$ trained with an encoder $q_\phi(z \mid x)$ that approximates the intractable posterior. It maximizes the evidence lower bound (ELBO): expected reconstruction log-likelihood minus the KL from encoder to prior. The bound is tight when the encoder equals the true posterior.

**Why/When:** Generative modeling with a sampleable latent space, amortized inference, and the KL-regularized tokenizers under latent diffusion.

**Key eq:** Prior $p(z) = \mathcal{N}(0, I)$, encoder $q_\phi = \mathcal{N}(\mu, \mathrm{diag}(\sigma^2))$ with $d$ latent dimensions:

$$
\log p_\theta(x) = \mathbb{E}_{q_\phi(z \mid x)}[\log p_\theta(x \mid z)] - D_{\mathrm{KL}}(q_\phi(z \mid x) \Vert p(z)) + D_{\mathrm{KL}}(q_\phi(z \mid x) \Vert p_\theta(z \mid x))
$$

$$
D_{\mathrm{KL}}(q_\phi(z \mid x) \Vert p(z)) = \frac{1}{2} \sum_{j=1}^{d} (\mu_j^2 + \sigma_j^2 - 1 - \log \sigma_j^2)
$$

**Example:**

```python
import torch
from torch.distributions import Normal, kl_divergence as kl
x, w, s2 = torch.tensor(1.5), 2.0, 0.5                      # p(z) = N(0, 1), p(x|z) = N(w z, s2)
logpx = Normal(0.0, (w**2 + s2) ** 0.5).log_prob(x)         # exact evidence, tractable only in this toy
post = Normal(w * x / (w**2 + s2), (s2 / (w**2 + s2)) ** 0.5)
def elbo(q):                                                # closed-form reconstruction minus KL
    rec = Normal(w * q.mean, s2**0.5).log_prob(x) - w**2 * q.variance / (2 * s2)
    return rec - kl(q, Normal(0.0, 1.0))
bad = Normal(0.3, 0.6)
print(round(logpx.item(), 4), round(elbo(post).item(), 4), round(elbo(bad).item(), 4))  # -1.921 -1.921 -3.0582
print(round((logpx - elbo(bad)).item(), 4), round(kl(bad, post).item(), 4))  # 1.1372 1.1372
```

**Gotchas & Edge Cases:**

- **The gap is exactly a KL:** the poor encoder in the example loses 1.1372 nats, which equals its KL to the true posterior. A low ELBO can therefore mean a bad decoder or a bad encoder, and the number alone does not say which.
- **Pixel-mean MSE inflates the KL weight:** relative to a unit-variance Gaussian decoder, MSE averaged over $D$ pixels plus a KL summed over latents acts like $\beta_{\mathrm{VAE}} = D / 2$, which is 1536 for a 3×32×32 image. Sum both terms per example, then average over the batch.
- **Summed MSE without the half is not neutral:** $\Vert x - \hat x \Vert^2 + \mathrm{KL}$ is the ELBO for decoder variance $1/2$, or $\beta_{\mathrm{VAE}} = 1/2$ at unit variance. Write the variance down.
- **Decoder variance is a real hyperparameter:** the reconstruction term is $\Vert x - \hat x \Vert^2 / (2 \sigma_{\mathrm{dec}}^2)$ plus $\frac{D}{2} \log(2 \pi \sigma_{\mathrm{dec}}^2)$. If you learn $\sigma_{\mathrm{dec}}$, keep the log term, or the model sends the variance to infinity.
- **`F.gaussian_nll_loss` takes a variance, not a log-variance:** it also drops the $\log 2\pi$ constant unless `full=True`, so its value is not a comparable log-likelihood by default.
- **BCE on gray pixels is not a normalized likelihood:** Bernoulli cross-entropy fits binary data. On values in $(0, 1)$ it still trains, but the reported ELBO is not a log density and cannot be compared with other models in bits per dimension.
- **Sign and direction:** the KL is $D_{\mathrm{KL}}(q \Vert p)$ and is subtracted from the ELBO, so it is added to the loss. A negative closed-form Gaussian KL means a bug, such as $\sigma$ used for $\sigma^2$ beside a correct $\log \sigma^2$ (-0.155 at $\mu = 0$, $\sigma = 1.5$). Passing $\sigma$ consistently as the log-variance is worse: the KL stays non-negative and looks fine.
- **Predict log-variance and clamp it:** in FP16, `exp(12)` is already infinite. The diffusers VAE clamps the log-variance to $[-30, 20]$, which is safe in FP32 but not in FP16, because $e^{20}$ is about $4.9 \times 10^{8}$.
- **The aggregate posterior need not match the prior:** the average KL splits into the mutual information between $x$ and $z$ plus $D_{\mathrm{KL}}(q_\phi(z) \Vert p(z))$. A leftover second term means prior samples land in regions the decoder rarely saw.
- **Decoder means are not samples:** papers usually show $\hat x = \mathbb{E}[x \mid z]$. A true draw from $p_\theta(x \mid z)$ adds independent pixel noise and looks grainy.

**See:** [KL Divergence](../00_math/information_theory.md#kl-divergence) · [Jensens Inequality and Concentration Bounds](../00_math/probability_stats.md#jensens-inequality-and-concentration-bounds) · [Gaussian Mixture Models and EM](../01_classic_ml/clustering_mixtures.md#gaussian-mixture-models-and-em) · [Reparameterization Trick and Posterior Collapse](#reparameterization-trick-and-posterior-collapse) · [Forward Noising and DDPM Reverse Process](diffusion.md#forward-noising-and-ddpm-reverse-process) · **Learn more:** [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114) · [An Introduction to Variational Autoencoders](https://arxiv.org/abs/1906.02691)

---

### Reparameterization Trick and Posterior Collapse

**What:** Reparameterization writes a latent sample as $z = \mu + \sigma \odot \epsilon$ with $\epsilon \sim \mathcal{N}(0, I)$, so gradients flow through $\mu$ and $\sigma$ with low variance. Posterior collapse is the failure where $q_\phi(z \mid x)$ equals the prior for all $x$ and the decoder ignores the latent.

**Why/When:** Every Gaussian VAE, stochastic policies in SAC, and any model with an autoregressive or otherwise strong decoder, where collapse is most common.

**Key eq:** Pathwise gradient, then the optimal per-axis rate of a linear Gaussian VAE with data variance $\lambda_i$ along axis $i$ and fixed decoder variance $\sigma_{\mathrm{dec}}^2$:

$$
\nabla_\phi \mathbb{E}_{q_\phi}[h(z)] = \mathbb{E}_{\epsilon \sim \mathcal{N}(0, I)}[\nabla_\phi h(\mu_\phi + \sigma_\phi \odot \epsilon)], \qquad \mathrm{KL}_i^{\ast} = \max \left( 0, \frac{1}{2} \log \frac{\lambda_i}{\sigma_{\mathrm{dec}}^2} \right)
$$

**Example:**

```python
import torch, math
torch.manual_seed(0); mu, eps = 1.0, torch.randn(1_000_000)       # d/dmu E[z^2] = 2 mu = 2 for z ~ N(mu, 1)
z = mu + eps
path, score = 2 * z, z**2 * (z - mu)                              # pathwise vs REINFORCE samples
print([round(v.item(), 1) for v in (path.mean(), path.var(), score.mean(), score.var())])  # [2.0, 4.0, 2.0, 29.8]
rate = lambda lam, s2: [round(max(0.0, 0.5 * math.log(v / s2)), 3) for v in lam]   # optimal linear VAE
lam = (4.0, 1.0, 0.25)                                            # data variance along each PCA axis
print(rate(lam, 1.0), rate(lam, 0.1))  # [0.693, 0.0, 0.0] [1.844, 1.151, 0.458]
```

**Gotchas & Edge Cases:**

- **The variance gap is why the trick matters:** both estimators average 2.0, but the score-function samples have variance 29.8 against 4.0. The score-function estimator needs no gradient of $h$, which is why it survives for discrete or black-box objectives.
- **Collapse can be the optimum:** with decoder variance 1.0, the axes with data variance 1.0 and 0.25 get exactly zero nats even in a linear model. Lowering the decoder variance to 0.1 activates all three. Check this before blaming the optimizer.
- **It can also be an optimization trap:** early in training the likelihood term is weak, so $q_\phi \approx p$ is an attractive state that is hard to leave. Annealing the KL weight from 0 to 1 over many epochs is the standard remedy.
- **Strong decoders remove the need for $z$:** an autoregressive decoder can model $x$ from its own past, so paying KL buys nothing. Weaken its context, or enforce a minimum rate by design as δ-VAE does by limiting the posterior and prior families.
- **Free bits clip the gradient, not only the loss:** replacing the KL of a latent group with $\max(\lambda_{\mathrm{fb}}, \mathrm{KL})$ gives zero KL gradient below the threshold. Apply it to the minibatch average per group, as in Kingma and Welling, not to the total KL.
- **Total KL hides dead units:** 10 nats can come from two active dimensions out of 256. Log the KL per dimension, or count dimensions whose posterior mean varies over the data.
- **`sample()` blocks gradients:** in `torch.distributions`, `Normal.sample()` runs under `no_grad`, and only `rsample()` is reparameterized. The encoder then trains on the KL alone and collapses quietly.
- **Standard deviation is `exp(0.5 * logvar)`:** `exp(logvar)` gives the variance. The model still trains, but the KL formula no longer matches the sampled noise.
- **Discrete latents have no pathwise gradient:** use a Gumbel-softmax relaxation (biased at temperature above 0, high variance near 0), a score-function estimator, or straight-through as in [VQ-VAE](#vq-vae-and-discrete-codebook-collapse).
- **One noise sample is usually enough:** the original paper used $L = 1$ sample per datapoint with minibatches of 100. Draw fresh noise per example, because sharing one $\epsilon$ across the batch correlates the gradient errors.

**See:** [Log-Derivative Trick](../00_math/calculus_autodiff.md#log-derivative-trick) · [Policy Gradient Theorem and REINFORCE](../06_rl/policy_gradients.md#policy-gradient-theorem-and-reinforce) · [Continuous Control with DDPG, TD3, and SAC](../06_rl/policy_gradients.md#continuous-control-with-ddpg-td3-and-sac) · [Variational Autoencoders and the ELBO](#variational-autoencoders-and-the-elbo) · **Learn more:** [Preventing Posterior Collapse with delta-VAEs](https://arxiv.org/abs/1901.03416) · [An Introduction to Variational Autoencoders](https://arxiv.org/abs/1906.02691)

---

### Beta-VAE and Disentangled Representations

**What:** β-VAE multiplies the KL term of the ELBO by a weight $\beta_{\mathrm{VAE}}$. Values above 1 squeeze the information in $z$ and push the posterior toward a factorized prior, which can align single latents with single factors of variation. The cost is worse reconstruction.

**Why/When:** Interpretable factors on simple data, rate-distortion control of any VAE, and the tiny KL weights used in latent-diffusion tokenizers.

**Key eq:** Weighted objective, and the capacity-controlled version of Burgess et al. with penalty weight $\gamma_C$ and a target $C$ in nats that rises during training:

$$
\mathcal{L}_{\beta} = \mathbb{E}_{q_\phi(z \mid x)}[\log p_\theta(x \mid z)] - \beta_{\mathrm{VAE}} D_{\mathrm{KL}}(q_\phi(z \mid x) \Vert p(z))
$$

$$
\mathcal{L}_{C} = \mathbb{E}_{q_\phi(z \mid x)}[\log p_\theta(x \mid z)] - \gamma_C \lvert D_{\mathrm{KL}}(q_\phi(z \mid x) \Vert p(z)) - C \rvert
$$

**Example:**

```python
import torch
lam = torch.tensor([4.0, 1.5, 0.5])                    # data variance per axis; decoder variance fixed at 1
def fit(beta):                                         # x ~ N(0, lam), q(z|x) = N(a x, s2), decoder mean w z
    a, w, ls = (torch.full((3,), v, requires_grad=True) for v in (0.5, 0.5, 0.0))
    opt = torch.optim.Adam([a, w, ls], lr=0.01)
    for _ in range(6000):
        rec = 0.5 * ((1 - w * a) ** 2 * lam + w**2 * ls.exp())
        kl = 0.5 * (a**2 * lam + ls.exp() - 1 - ls)
        opt.zero_grad(); (rec + beta * kl).sum().backward(); opt.step()
    return [round(abs(v), 2) for v in kl.tolist()], round(2 * rec.sum().item(), 2)
print([fit(b) for b in (0.25, 1.0, 2.0)])  # [([1.39, 0.9, 0.35], 0.75), ([0.69, 0.2, 0.0], 2.5), ([0.35, 0.0, 0.0], 4.0)]
print([round(max(0.0, 0.5 * (v / 2.0).log().item()), 2) for v in lam])  # [0.35, 0.0, 0.0]
```

**Gotchas & Edge Cases:**

- **The weight sets a water level:** in the linear example, axis $i$ gets $\frac{1}{2} \log(\lambda_i / \beta_{\mathrm{VAE}})$ nats and shuts off once its variance falls below $\beta_{\mathrm{VAE}}$. Going from 1 to 2 leaves one active axis and raises the squared error from 2.5 to 4.0.
- **It is still a bound only from one side:** for $\beta_{\mathrm{VAE}} \ge 1$ the objective is a looser lower bound on $\log p_\theta(x)$. Below 1 it can exceed the log-likelihood, so never report it as an ELBO. Recompute with weight 1.
- **Weight and decoder variance are the same knob:** for a Gaussian decoder with fixed variance, scaling $\beta_{\mathrm{VAE}}$ by $c$ has the same optimum as scaling $\sigma_{\mathrm{dec}}^2$ by $c$. A weight quoted without the likelihood and reduction is meaningless.
- **Weights do not transfer across image sizes:** the reconstruction sum grows with pixel count and the KL with latent size. Higgins et al., who introduced β-VAE, report a normalized weight that corrects for both sizes.
- **The prior does not identify the axes:** $\mathcal{N}(0, I)$ is unchanged by any rotation of $z$, so the likelihood alone cannot prefer factor-aligned latents. Alignment comes from the diagonal posterior, the architecture and the data, and it varies with the seed.
- **Heavy weights drop the small factors first:** the model spends its few nats where they reduce error most. In Burgess et al., position was encoded at about 3 nats, scale by 7, shape by 15 and rotation by 24. Small but important objects disappear early.
- **Capacity annealing needs a stiff penalty:** Burgess et al. used $\gamma_C = 1000$ and raised $C$ from 0.5 to 25 nats. With a small $\gamma_C$ the KL drifts from its target and the schedule has no effect.
- **The absolute value has two sides:** when the KL is below $C$ the gradient pushes it up, unlike a normal KL penalty. A target above what the data needs forces useless information into $z$.
- **Tokenizer weights are at the other extreme:** latent diffusion uses a factor around $10^{-6}$. That is close to a plain autoencoder with bounded scale, so $\mathcal{N}(0, I)$ samples do not decode to images.
- **Disentanglement scores need ground truth:** the common metrics require known factors and can disagree with each other. A pretty latent traversal of a few chosen units is not evidence.

**See:** [Mutual Information and PMI](../00_math/information_theory.md#mutual-information-and-pmi) · [Lagrange Multipliers and KKT](../00_math/calculus_autodiff.md#lagrange-multipliers-and-kkt) · [Variational Autoencoders and the ELBO](#variational-autoencoders-and-the-elbo) · [Latent Spaces for Modern Generative Pipelines](#latent-spaces-for-modern-generative-pipelines) · **Learn more:** [Understanding disentangling in beta-VAE (Burgess et al. follow-up)](https://arxiv.org/abs/1804.03599) · [From Autoencoder to Beta-VAE (Lil'Log)](https://lilianweng.github.io/posts/2018-08-12-vae/)

---

### VQ-VAE and Discrete Codebook Collapse

**What:** VQ-VAE replaces each encoder vector with its nearest entry in a learned codebook of $K$ vectors, so an image becomes a grid of integers. Gradients skip the lookup with a straight-through copy. Codebook collapse is when only a few entries are ever selected.

**Why/When:** Image, audio and video tokenizers for autoregressive or masked models. Perceptual and adversarial losses turn it into VQGAN.

**Key eq:** Encoder output $z_e(x)$, chosen entry $e_k$, stop-gradient $\mathrm{sg}[\cdot]$. The second term trains the codebook and the third trains the encoder:

$$
k = \arg\min_j \Vert z_e(x) - e_j \Vert_2, \qquad \mathcal{L} = -\log p_\theta(x \mid e_k) + \Vert \mathrm{sg}[z_e(x)] - e_k \Vert_2^2 + \beta_{\mathrm{commit}} \Vert z_e(x) - \mathrm{sg}[e_k] \Vert_2^2
$$

$$
N_i \leftarrow \gamma_{\mathrm{ema}} N_i + (1 - \gamma_{\mathrm{ema}}) n_i, \qquad m_i \leftarrow \gamma_{\mathrm{ema}} m_i + (1 - \gamma_{\mathrm{ema}}) \sum_{j: k_j = i} z_{e,j}, \qquad e_i = \frac{m_i}{N_i}
$$

**Example:**

```python
import torch
e = torch.tensor([[0., 0.], [1., 1.], [5., 5.]], requires_grad=True)        # codebook [K=3, d=2]
z = torch.tensor([[0.2, 0.1], [0.9, 1.2], [0.1, -0.1], [1.1, 0.8]], requires_grad=True)
k = torch.cdist(z, e).argmin(1); zq = e[k]
st = z + (zq - z).detach()                                                  # straight-through estimator
vq = ((zq - z.detach()) ** 2).sum(1).mean(); commit = ((z - zq.detach()) ** 2).sum(1).mean()
((st.sum(1) - 1) ** 2).mean().add(vq + 0.25 * commit).backward()
p = torch.bincount(k, minlength=3) / len(k)
print(k.tolist(), round((p ** -p).prod().item(), 2), [f"{g:.2f}" for g in e.grad.norm(dim=1)])  # [0, 1, 0, 1] 2.0 ['0.15', '0.00', '0.00']
N, m = torch.ones(3), e.detach().clone()                                    # EMA count and sum buffers
for _ in range(500): N = 0.99 * N + 0.01 * 4 * p; m = 0.99 * m + 0.01 * torch.zeros(3, 2).index_add(0, k, z.detach())
print(round(N[2].item(), 4), [f"{v:.2f}" for v in (m / N[:, None])[2]])  # 0.0066 ['5.00', '5.00']
```

**Gotchas & Edge Cases:**

- **Unselected codes get zero gradient:** entry 2 has gradient norm 0.00, so it stays at its bad initial position forever. More training does not fix a code that is far from the encoder outputs.
- **EMA does not revive dead codes:** count and sum decay by the same factor, so after 500 updates the count is 0.0066 and the entry still sits at (5, 5). You need an explicit reset, for example to a random encoder output when the count falls below a threshold.
- **EMA ratios become numerically unsafe:** a count shrinking by 0.99 per step passes the smallest normal FP32 value after about 8,700 updates, and hardware that flushes subnormals then computes 0/0. Laplace smoothing of the counts avoids this but pulls dead codes toward the origin.
- **Do not put the weight on the wrong term:** $\beta_{\mathrm{commit}}$ belongs to the encoder term. The popular taming-transformers quantizer defaults to `legacy=True`, which applies it to the codebook term instead, for backward compatibility.
- **Drop the codebook loss when you use EMA:** the EMA update replaces the second term. Keep the commitment loss, which still trains the encoder and stops its outputs from growing.
- **The commitment weight depends on scale:** the paper used 0.25 and saw little change from 0.1 to 2.0, but notes that the right value depends on the scale of the reconstruction loss.
- **The codebook receives no reconstruction gradient:** the straight-through copy sends the decoder gradient to $z_e$, not to $e_k$. The estimate is biased, and the bias grows with the quantization error.
- **Perplexity is the usage metric:** the example uses two of three codes equally, so perplexity is 2.0. Compute it over many batches, because a batch with fewer vectors than codes cannot reach $K$.
- **Bigger codebooks often give less usage, not more detail:** nominal bits are $\log_2 K$ per token, but the effective rate follows perplexity. Low-dimensional or L2-normalized lookup and data-dependent initialization improve usage.
- **The prior is trained separately:** during tokenizer training a uniform prior makes the KL a constant, $\log K$ per token. Sampling uniform indices gives garbage, so you must fit an autoregressive or masked model on the tokens.

**See:** [k-Means and Initialization](../01_classic_ml/clustering_mixtures.md#k-means-and-initialization) · [Perplexity](../00_math/information_theory.md#perplexity) · [Load Balancing and Routing Collapse](../03_transformers/moe.md#load-balancing-and-routing-collapse) · [Discrete Flow Matching and Masked Diffusion](flow_matching.md#discrete-flow-matching-and-masked-diffusion) · **Learn more:** [Neural Discrete Representation Learning (VQ-VAE)](https://arxiv.org/abs/1711.00937) · [Taming Transformers (VQGAN)](https://arxiv.org/abs/2012.09841)

---

### Latent Spaces for Modern Generative Pipelines

**What:** Modern pipelines train in two stages: a tokenizer compresses images into a smaller latent grid, then a diffusion, flow or autoregressive model learns the distribution of latents. The tokenizer combines pixel, perceptual, adversarial and light KL or VQ losses, and it is frozen during the second stage.

**Why/When:** Stable Diffusion, FLUX and VQGAN-style transformers, where generating pixels directly would cost far more compute.

**Key eq:** Image height $H$ and width $W$, downsampling factor $f$, latent channels $c$, dataset constants shift $b_z$ and scale $s_z$. The ratio counts scalar values for RGB:

$$
z_{\mathrm{model}} = s_z (E(x) - b_z), \qquad \hat x = G \left( \frac{z_{\mathrm{model}}}{s_z} + b_z \right), \qquad \mathrm{ratio} = \frac{3 H W}{c (H / f) (W / f)} = \frac{3 f^2}{c}
$$

**Example:**

```python
import math, torch
torch.manual_seed(0)
raw = 0.0609 + torch.randn(4, 16, 64, 64) / 1.5305        # synthetic latents with SD3's shift and scale
z = (raw - 0.0609) * 1.5305                               # encode side: subtract shift, then multiply
print(round(z.std().item(), 2), round((z / 1.5305 + 0.0609 - raw).abs().max().item(), 4))  # 1.0 0.0
print(round(((z + 0.0609) / 1.5305 - raw).mean().item(), 4))  # -0.0211
ratios = [3 * 512**2 / (c * (512 // f) ** 2) for f, c in ((8, 4), (8, 16), (16, 16))]
print(ratios, round(256 * math.log2(1024) / 256**2, 4))  # [48.0, 12.0, 48.0] 0.0391
print(round(1 / 0.18215, 2), round(2 * math.log(1 / 0.18215), 2))  # 5.49 3.41
```

**Gotchas & Edge Cases:**

- **Unscaled latents break the noise schedule:** the common SD scale of 0.18215 implies a raw standard deviation of about 5.49. Skipping it raises the log signal-to-noise ratio by 3.41 nats at every timestep, so even the noisiest training step still shows too much signal.
- **Constants belong to one checkpoint:** published values are 0.18215 for the SD 1.x VAE, 0.13025 for SDXL, 1.5305 with shift 0.0609 for SD3, and 0.3611 with shift 0.1159 for FLUX.1. Read them from the model config and recompute them after fine-tuning a tokenizer.
- **Order matters when there is a shift:** encode with `(z - shift) * scale` and decode with `z / scale + shift`. Undoing the shift before the scale leaves a constant offset of -0.0211 in the example, which shows up as a color or brightness cast.
- **Reconstruction is a ceiling:** the second stage cannot restore small text or faces that the tokenizer loses. Measure reconstruction quality on your own data before training a generator.
- **More channels reconstruct better but are harder to model:** moving from 4 to 16 channels at $f = 8$ cuts the ratio from 48 to 12. The generator then faces a higher-dimensional target and usually needs more capacity.
- **Compare tokenizers in bits as well as values:** 256 tokens from a 1024-entry codebook describe a 256×256 image in 2560 bits, only 0.0391 bits per pixel. A continuous latent has no such count until you fix its precision.
- **The KL weight here does not make a usable prior:** at around $10^{-6}$ it only limits latent scale. Decoding $\mathcal{N}(0, I)$ noise gives texture, not images.
- **Start the adversarial loss late:** VQGAN recommends a zero discriminator weight for at least one epoch, then scales it by a ratio of last-layer gradient norms. Turning it on at step 0 destabilizes reconstruction.
- **FP16 decoding can produce black images:** the SDXL VAE overflows in half precision, so diffusers exposes `force_upcast` to run it in FP32. Use FP32, BF16 or a checkpoint fixed for FP16.
- **Cache latents carefully:** storing only the posterior mean removes the encoder noise, and storing latents before augmentation fixes crops and flips. Flipping a latent is not the same as encoding a flipped image.

**See:** [Latent Diffusion, DiT, and Noise Schedules](diffusion.md#latent-diffusion-dit-and-noise-schedules) · [Conditional Flow Matching Objective](flow_matching.md#conditional-flow-matching-objective) · [Conditional GANs, StyleGAN, and PatchGAN](gans.md#conditional-gans-stylegan-and-patchgan) · [Gradient Clipping and Mixed Precision](../02_deep_learning/optimizers.md#gradient-clipping-and-mixed-precision) · **Learn more:** [Latent Diffusion Models](https://arxiv.org/abs/2112.10752) · [Taming Transformers (VQGAN)](https://arxiv.org/abs/2012.09841)
