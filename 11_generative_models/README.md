# Generative Models (`11_generative_models/`)

> Scope: VAEs & VQ-VAEs, GANs & WGAN-GP, normalizing flows & EBMs, diffusion (DDPM/DDIM/score-SDE/CFG/LDM/DiT), and flow matching / rectified flow / consistency & discrete generative models. · **Prereqs:** [00_math/README.md](../00_math/README.md) · [02_deep_learning/README.md](../02_deep_learning/README.md) · [03_transformers/README.md](../03_transformers/README.md) · **Style Guide:** [STYLE.md](../STYLE.md)

## How These Topics Connect

```mermaid
flowchart LR
    VAE["autoencoders_vae.md<br/>AE, VAE, VQ-VAE, Latents"]
    GAN["gans.md<br/>Minimax, WGAN-GP, StyleGAN"]
    FLW["flows_ebms.md<br/>Flows, CNFs, EBMs, Score"]
    DIF["diffusion.md<br/>DDPM, SDE, DDIM, CFG, DiT"]
    FM["flow_matching.md<br/>CFM, OT, Rectified, sCM"]
    CV["12_computer_vision/<br/>ConvNeXt, ViT, 3DGS"]

    VAE -->|"Perceptual latent space"| DIF
    VAE -->|"Latent tokenizer"| FM
    GAN -->|"PatchGAN adversarial loss"| VAE
    FLW -->|"Score matching"| DIF
    FLW -->|"Probability flow ODE"| FM
    DIF -->|"Continuous-time view"| FM
    CV -->|"Backbone & conditioning"| DIF
```

## Module Index & Locked Anchors

### [autoencoders_vae.md](autoencoders_vae.md)
[Autoencoders and Bottleneck Representations](autoencoders_vae.md#autoencoders-and-bottleneck-representations) · [Variational Autoencoders and the ELBO](autoencoders_vae.md#variational-autoencoders-and-the-elbo) · [Reparameterization Trick and Posterior Collapse](autoencoders_vae.md#reparameterization-trick-and-posterior-collapse) · [Beta-VAE and Disentangled Representations](autoencoders_vae.md#beta-vae-and-disentangled-representations) · [VQ-VAE and Discrete Codebook Collapse](autoencoders_vae.md#vq-vae-and-discrete-codebook-collapse) · [Latent Spaces for Modern Generative Pipelines](autoencoders_vae.md#latent-spaces-for-modern-generative-pipelines)

### [gans.md](gans.md)
[GAN Minimax Objective and JS Divergence](gans.md#gan-minimax-objective-and-js-divergence) · [Non-Saturating Loss and Mode Collapse](gans.md#non-saturating-loss-and-mode-collapse) · [Wasserstein GAN and Gradient Penalty](gans.md#wasserstein-gan-and-gradient-penalty) · [Spectral Normalization and GAN Stabilization](gans.md#spectral-normalization-and-gan-stabilization) · [Conditional GANs, StyleGAN, and PatchGAN](gans.md#conditional-gans-stylegan-and-patchgan)

### [flows_ebms.md](flows_ebms.md)
[Change of Variables and Normalizing Flows](flows_ebms.md#change-of-variables-and-normalizing-flows) · [Coupling Layers, RealNVP, and Glow](flows_ebms.md#coupling-layers-realnvp-and-glow) · [Continuous Normalizing Flows and Hutchinson Trace](flows_ebms.md#continuous-normalizing-flows-and-hutchinson-trace) · [Energy-Based Models and Partition Functions](flows_ebms.md#energy-based-models-and-partition-functions) · [Contrastive Divergence and Score Matching Foundations](flows_ebms.md#contrastive-divergence-and-score-matching-foundations)

### [diffusion.md](diffusion.md)
[Forward Noising and DDPM Reverse Process](diffusion.md#forward-noising-and-ddpm-reverse-process) · [Epsilon, x0, and v-Prediction Parameterizations](diffusion.md#epsilon-x0-and-v-prediction-parameterizations) · [Score-Based SDEs and Probability Flow ODE](diffusion.md#score-based-sdes-and-probability-flow-ode) · [DDIM and High-Order Diffusion Samplers](diffusion.md#ddim-and-high-order-diffusion-samplers) · [Classifier-Free Guidance and Guidance Schedules](diffusion.md#classifier-free-guidance-and-guidance-schedules) · [Latent Diffusion, DiT, and Noise Schedules](diffusion.md#latent-diffusion-dit-and-noise-schedules)

### [flow_matching.md](flow_matching.md)
[Conditional Flow Matching Objective](flow_matching.md#conditional-flow-matching-objective) · [Optimal Transport Paths and Rectified Flow](flow_matching.md#optimal-transport-paths-and-rectified-flow) · [Flow Matching vs Diffusion Equivalence](flow_matching.md#flow-matching-vs-diffusion-equivalence) · [Time Sampling, Logit-Normal Weighting, and Shifting](flow_matching.md#time-sampling-logit-normal-weighting-and-shifting) · [Distillation, Consistency Models, and Reflow](flow_matching.md#distillation-consistency-models-and-reflow) · [Discrete Flow Matching and Masked Diffusion](flow_matching.md#discrete-flow-matching-and-masked-diffusion)

---

## Cross-Cutting Generative Modeling Gotchas

- **Mismatched reductions change the KL weight:** Averaging reconstruction over $D$ pixels while summing KL multiplies the effective $\beta_{\mathrm{VAE}}$ by $D$; summing reconstruction while averaging KL over $d$ latents divides it by $d$. Sum both per example, then average over the batch.
- **Powerful decoders ignore latent codes (posterior collapse):** When $D_{\mathrm{KL}}(q_\phi(z \mid x) \Vert p(z)) \to 0$, the encoder collapses to the prior; mitigate with KL warm-up, free bits, weaker decoders, or discrete VQ bottlenecks.
- **Unselected VQ codes stay dead:** Only selected codes are updated, by the codebook loss or by EMA. EMA decays a dead code's count and sum together, so the entry never moves. Reset dead codes to random encoder outputs; L2-normalized lookup and data-dependent initialization help prevent collapse but do not revive a dead code.
- **GAN loss numbers do not track sample quality:** Minimax and non-saturating losses oscillate in equilibrium and miss mode collapse; rely on Wasserstein critic distance (comparable only within the same critic, with GP) or distribution metrics alongside visual checks.
- **Exact flow likelihoods still pay the Jacobian trap:** Sign errors in $\log\lvert\det J\rvert$ (forward vs inverse map) silently invert likelihood optimization, and Hutchinson trace estimators trade exactness for high variance in CNFs.
- **Diffusion noise schedules fail when terminal SNR stays too high:** When $\bar\alpha_T$ stays non-negligible (e.g., SD v1's $\bar\alpha_T \approx 0.0047$), training never sees pure noise while inference starts from $\mathcal{N}(0, I)$, crushing dark and bright contrast — use zero terminal SNR, $v$-prediction, and trailing sampling from the last timestep.
- **Time convention flips across diffusion and flow matching:** `diffusion.md` uses $t = 0$ data and $t = T$ noise; `flow_matching.md` uses $t = 0$ noise and $t = 1$ data; SD3's noise fraction is $r = 1 - t$ — always verify which endpoint holds data before plugging in velocity targets.
- **Classifier-free guidance trades diversity for saturation:** High guidance scales $s$ (where $s = 1$ means no guidance; the CFG paper's $w = s - 1$) sharpen prompt adherence while amplifying variance mismatch, blowing out colors, and collapsing sample diversity; tune rescaling or step-dependent schedules.
- **Latent scaling factors are non-optional:** Feeding unscaled VAE latents into a diffusion or flow-matching denoiser ruins noise-schedule SNR matching; encode with $(z - \mathrm{shift}) \times \mathrm{scale}$ before noising, and decode with $z / \mathrm{scale} + \mathrm{shift}$.

**Learn more:** [VAE (arXiv:1312.6114)](https://arxiv.org/abs/1312.6114) · [GAN (arXiv:1406.2661)](https://arxiv.org/abs/1406.2661) · [WGAN (arXiv:1701.07875)](https://arxiv.org/abs/1701.07875) · [Glow (arXiv:1807.03039)](https://arxiv.org/abs/1807.03039) · [DDPM (arXiv:2006.11239)](https://arxiv.org/abs/2006.11239) · [Score-SDE (arXiv:2011.13456)](https://arxiv.org/abs/2011.13456) · [CFG (arXiv:2207.12598)](https://arxiv.org/abs/2207.12598) · [Flow Matching (arXiv:2210.02747)](https://arxiv.org/abs/2210.02747) · [Rectified Flow (arXiv:2209.03003)](https://arxiv.org/abs/2209.03003)
