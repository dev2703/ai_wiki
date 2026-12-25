# Video World Models
> Scope: causal video tokenizers, video diffusion transformers, action conditioning and interactivity, long-horizon drift, physical plausibility against visual quality · **Related:** [README.md](README.md) · [latent_world_models.md](latent_world_models.md) · [jepa_predictive.md](jepa_predictive.md) · [world_models_for_robotics.md](world_models_for_robotics.md) · [diffusion.md](../11_generative_models/diffusion.md) · **Source:** original papers

### Spatiotemporal Compression and Causal Video VAEs

**What:** A video autoencoder shrinks a clip in space and time, so the generator works on far fewer numbers. The causal version pads its temporal convolutions with past frames only, so no latent depends on later input. A single image is then encoded exactly like the first frame of a video.

**Why/When:** The first stage of most large video generators. It fixes the time resolution, the legal clip lengths and the smallest visible detail, and causality is what allows streaming and joint training on images and videos.

**Key eq:** Clip of $T$ frames with height $H$ and width $W$ in 3 colors, temporal stride $s_T$, spatial stride $s_S$, $C$ latent channels, temporal kernel size $k$:

$$
T' = 1 + \frac{T - 1}{s_T}, \qquad \mathrm{compression} = \frac{3 T H W}{C T' (H / s_S) (W / s_S)}, \qquad \mathrm{causal\ padding} = (k - 1\ \mathrm{before},\ 0\ \mathrm{after})
$$

**Example:**

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); convs = [nn.Conv3d(4, 4, (3, 1, 1), stride=(2, 1, 1)) for _ in range(2)]; group_norm = nn.GroupNorm(1, 4)
def encode(x, pad, norm=nn.Identity()):  # two temporal convs, kernel 3, stride 2; pad = (frames added before, frames added after)
    for c in convs: x = norm(c(F.pad(x, (0, 0, 0, 0, *pad))))
    return x
def last_frame_seen(*args):  # for each latent frame, the index of the last input frame that can change it
    x = torch.randn(1, 4, 17, 2, 2, requires_grad=True); z = encode(x, *args)
    grads = [torch.autograd.grad(z[:, :, t].pow(2).sum(), x, retain_graph=True)[0] for t in range(z.shape[2])]
    return [int(g.abs().sum((0, 1, 3, 4)).nonzero().max()) for g in grads]
print(last_frame_seen((2, 0)), last_frame_seen((1, 1)), last_frame_seen((2, 0), group_norm))  # [0, 4, 8, 12, 16] [3, 7, 11, 15, 16] [16, 16, 16, 16, 16]
T, H, W = 49, 480, 720; t, h, w = 1 + (T - 1) // 4, H // 8, W // 8  # CogVideoX: 4x in time, 8x8 in space, 16 channels
print((t, h, w), round(3 * T * H * W / (16 * t * h * w), 1))  # (13, 60, 90) 45.2
```

**Gotchas & Edge Cases:**

- **Symmetric padding reveals the future:** with one frame of padding on each side, the latent for frame 0 already depends on frame 3 (second list above). A dynamics model trained on such latents looks better offline than it can ever be live.
- **Normalization leaks too:** GroupNorm takes its mean and variance over the whole clip, so all five latents depend on frame 16 even with causal convolutions. Normalize each frame on its own, and run the gradient test above on your own encoder.
- **Clip length must fit the stride:** at stride 4, 49 frames give 13 latents and decode to 49 again, while 48 frames give 12 and decode to 45. Cut clips to $1 + 4n$ frames, or the last frames and their action labels silently disappear.
- **The first latent is not like the others:** it holds one frame, and every later one holds four. Self Forcing saw severe flicker once this latent dropped out of a rolling window, because the model had always seen it in training.
- **Chunked encoding needs carried frames:** each causal convolution must receive the last frames of the previous chunk, $k - 1$ of them at stride 1. Restarting a chunk with empty padding changes the latents right after the cut, which shows up as a jump.
- **Upsampling makes too many frames:** upsampling $1 + t$ frames by $s$ gives $s + st$, but the clip had $1 + st$. The decoder has to drop the first $s - 1$ (MAGVIT-v2). Without this step every frame is shifted against its action.
- **More compression can fail to train:** CogVideoX settled on 8 by 8 in space and 4 in time. At 16 by 16 and 8, convergence became extremely difficult even with more channels. Prove that reconstruction works before you train a generator on top.
- **Longer clips need extra training:** CogVideoX's autoencoder handled larger images without retraining but not more frames, so a second stage moved it from 17 to 161 frames. Test reconstruction at the clip length you will use.
- **The ratio counts numbers, not bits:** 45.2 compares 8-bit colors with latents that are often stored in 16 bits, which makes it 22.6 in bits. It says nothing about quality either. Score reconstruction on small moving objects, since a generator cannot restore what the decoder loses.
- **One latent covers several actions:** at stride 4 every latent after the first spans four actions. Feed the model all four. Keeping only the last one hides three quarters of the control signal.

**See:** [Latent Spaces for Modern Generative Pipelines](../11_generative_models/autoencoders_vae.md#latent-spaces-for-modern-generative-pipelines) · [Variational Autoencoders and the ELBO](../11_generative_models/autoencoders_vae.md#variational-autoencoders-and-the-elbo) · [VQ-VAE and Discrete Codebook Collapse](../11_generative_models/autoencoders_vae.md#vq-vae-and-discrete-codebook-collapse) · [Discrete Token World Models and Transformer Dynamics](latent_world_models.md#discrete-token-world-models-and-transformer-dynamics) · **Learn more:** [CogVideoX](https://arxiv.org/abs/2408.06072) · [Cosmos](https://arxiv.org/abs/2501.03575) · [MAGVIT-v2](https://arxiv.org/abs/2310.05737)

---

### DiT Video Architectures and Spatiotemporal Attention

**What:** A video diffusion transformer cuts the compressed clip into patches and denoises all of them together. Full 3D attention connects every patch with every other across space and time. Cheaper designs alternate attention within a frame and attention along time, and causal designs let a frame see only itself and earlier frames.

**Why/When:** The usual backbone of large video generators and of the world models built on them. The attention pattern decides memory use, how consistent motion stays, and whether frames can be streamed.

**Key eq:** The training loss is the ordinary diffusion or flow-matching loss (see the links below). $T'$ latent frames with $S$ patches each give $N = T' S$ tokens, and the number of attention pairs per layer is:

$$
\mathrm{full} = N^2, \qquad \mathrm{factorized} = T' S^2 + S (T')^2, \qquad \mathrm{frame\ causal} = S^2 \frac{T' (T' + 1)}{2}
$$

**Example:**

```python
import numpy as np
T, H, W = 1 + (121 - 1) // 8, 704 // 8 // 2, 1280 // 8 // 2  # 121 frames at 1280 x 704: 8x8x8 tokenizer, then 2 x 2 patches
S = H * W; N = T * S; full, factorized, causal = N**2, T * S**2 + S * T**2, S**2 * T * (T + 1) // 2  # attention pairs per layer
print((T, H, W), N, round(full / factorized, 1), round(causal / full, 2))  # (16, 44, 80) 56320 15.9 0.53
t, s = np.divmod(np.arange(4 * 9), 9); same_frame, same_place = t[:, None] == t, s[:, None] == s  # toy clip: 4 frames of 9 patches
one_layer = same_frame | same_place  # token pairs linked by a single spatial or temporal attention layer
moved = ~same_frame & ~same_place  # an object that sits in a different patch in the other frame
print(bool(one_layer[moved].any()), bool((same_frame.astype(int) @ same_place)[moved].all()))  # False True
def kv_cache_gb(tokens, width=4096, layers=28): return round(2 * tokens * width * layers * 2 / 1e9, 1)  # keys and values, 16-bit
print(kv_cache_gb(S), kv_cache_gb(N))  # 1.6 25.8
```

**Gotchas & Edge Cases:**

- **Factorized attention loses moving objects:** a patch and its moved copy in the next frame share neither frame nor position, so no single layer connects them (`False`). Two layers do (`True`), but only by way of another patch. CogVideoX chose full 3D attention for this reason, and saw its factorized version train unstably.
- **Fewer pairs, smaller speedup:** factorized attention needs 15.9 times fewer pairs here, yet CogVideoX measured steps only 2.3 times faster, and that at its largest resolution. The rest of the network costs the same. Measure step time before giving up quality.
- **A causal mask saves little by itself:** it still keeps 53% of the pairs. What it buys is streaming and caching, because finished frames never have to be recomputed.
- **Mask frames, not tokens:** a plain lower-triangular mask also hides parts of the current frame from each other, although all its patches are denoised together. Use a block mask with full attention inside a frame and none to later frames.
- **The cache fills the GPU:** in the hypothetical 28-layer model above, one latent frame takes 1.6 GB of keys and values and 16 frames take 25.8 GB. Classifier-free guidance doubles that. Shorten the window or lower the resolution first.
- **Frame number is not time:** with plain position codes, clips at 10 and 30 frames per second look alike, so motion comes out at the wrong speed. Cosmos rescales the temporal frequencies of its rotary embedding by the frame rate.
- **Large clips need more noise:** neighboring patches and frames repeat each other, so a noise level that hides a small image can still show the layout of a large clip. The model then never learns to invent one. CogVideoX makes its last noise level pure noise (zero signal-to-noise ratio).
- **Given frames need special handling:** Cosmos marks its conditioning frames in a mask channel, adds a little noise to them in training, and leaves them out of the loss. Without that noise the model trusts its input too much, and its own small errors grow in a rollout.
- **Patch size is a costly choice:** halving the patch side gives 4 times the tokens and 16 times the pairs under full attention. Doubling it can squeeze a gripper tip or a distant pedestrian into one token. Choose by the smallest object that matters.
- **Full attention cannot take live actions:** every frame depends on every later one, so all actions must be known before sampling starts. Interactive use needs a model that is causal or works chunk by chunk.

**See:** [Latent Diffusion, DiT, and Noise Schedules](../11_generative_models/diffusion.md#latent-diffusion-dit-and-noise-schedules) · [Conditional Flow Matching Objective](../11_generative_models/flow_matching.md#conditional-flow-matching-objective) · [Time Sampling, Logit-Normal Weighting, and Shifting](../11_generative_models/flow_matching.md#time-sampling-logit-normal-weighting-and-shifting) · [Rotary Position Embedding](../03_transformers/embeddings_positional.md#rotary-position-embedding) · [KV Cache Mechanics and Memory Sizing](../05_llm_systems/inference_serving.md#kv-cache-mechanics-and-memory-sizing) · **Learn more:** [CogVideoX](https://arxiv.org/abs/2408.06072) · [Cosmos](https://arxiv.org/abs/2501.03575)

---

### Action-Conditioned and Interactive Video World Models

**What:** An action-conditioned video model predicts the next frames from past frames and an action, such as a key press, a camera move or a robot command. It works as a world model only if changing the action changes the outcome correctly. Interactive versions generate step by step while someone acts.

**Why/When:** Playable simulators, training agents inside generated games, and testing policies that take camera images. Prefer a latent model when nothing downstream needs pixels.

**Key eq:** Noise estimate $\epsilon_\theta$, noisy next frames $x$, past frames $h$, action $a$, guidance scale $s$ (1 means no guidance). Genie's $\Delta_t$ compares two versions of the real frame $x_t$: $\hat{x}_t$ made with the actions inferred from the real clip, and $\tilde{x}_t$ made with random ones:

$$
\hat{\epsilon} = s \epsilon_\theta(x, h, a) - (s - 1) \epsilon_\theta(x, h), \qquad \Delta_t = \mathrm{PSNR}(x_t, \hat{x}_t) - \mathrm{PSNR}(x_t, \tilde{x}_t)
$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(0); n, W, z = 2000, 64, np.linspace(-4, 4, 801)
def frame(p): return np.exp(-0.5 * ((np.arange(W) - p[:, None]) / 1.5) ** 2)  # a bright blob on a dark row of 64 pixels
pos, act = rng.uniform(20, 44, n), rng.choice([-2, 2], n); true = frame(pos + act)  # the action moves the blob by 2 pixels
models = {"follows": lambda a: frame(pos + a), "ignores": lambda a: (frame(pos - 2) + frame(pos + 2)) / 2}  # average of both futures
def psnr(m, a): return float(10 * np.log10(1 / ((m(a) + 0.15 * rng.normal(size=(n, W)) - true) ** 2).mean()))  # same texture noise
def score(m): return round(psnr(m, act), 1), round(psnr(m, act) - psnr(m, rng.permutation(act)), 1) + 0.0  # PSNR, loss from shuffled actions
print({k: score(m) for k, m in models.items()})  # {'follows': (16.5, 4.0), 'ignores': (14.0, 0.0)}
def guided_move(m, s, x=80 * z):  # mean sample of the exact guided ODE from noise 80 to 0; without the action, +m and -m are equally likely
    for a, b in zip(g := np.geomspace(80, 1e-3, 4001), g[1:]): x = x + (b - a) * a / (1 + a * a) * (x - m * (s - (s - 1) * np.tanh(x * m / (1 + a * a))))
    return round(float(np.average(x, weights=np.exp(-z**2 / 2))), 1)
print([[guided_move(m, s) for s in (1, 3)] for m in (0.3, 4.0)])  # [[0.3, 0.8], [4.0, 5.0]]
```

**Gotchas & Edge Cases:**

- **Good image scores hide dead controls:** the model that ignores actions still reaches 14.0 dB, against 16.5 dB for the one that follows them. Shuffled actions cost it 0.0 dB instead of 4.0. Report both numbers for every checkpoint.
- **Guidance exaggerates every move:** at scale 3 the exact guided ODE turns a true shift of 0.3 into 0.8 and a shift of 4.0 into 5.0, because at high noise the outcomes of all actions overlap. Compare predicted displacements with logs before using guidance for control.
- **How the action enters matters:** Genie got better control by adding action embeddings to the frame tokens than by the common practice of concatenating them. If shuffled actions change nothing, try another injection before you collect more data.
- **Learned actions have no names:** Genie infers 8 discrete actions from unlabeled video. What each one does must be found by trying it, and mapping real commands to them takes some labeled data.
- **Impossible actions are hallucinated:** told to "wash hands" on a tabletop robot, UniSim turned the table into a sink. The model does not refuse. Filter out actions that the training data does not cover.
- **Rare events teach false rules:** DIAMOND's Counter-Strike model, trained on 87 hours of play, lets the player jump again in mid-air, because the data hardly ever shows that this does nothing. Collect failed and useless actions on purpose.
- **Out of sight can mean gone:** an apple put in a drawer may be missing when UniSim opens it later, and DIAMOND can invent a new area after the player walks up to a wall. Test by leaving and coming back. Longer context or an explicit state store helps.
- **One denoising step averages the futures:** when the next frame is uncertain, a single step returns the mean, like the ignoring model above. DIAMOND takes 3 steps because an unpredictable opponent in Boxing came out blurred.
- **Pixels carry no reward:** DIAMOND trains a separate network for rewards and episode ends. An agent trained inside the model will exploit the mistakes of both networks, so check its return in the real environment.
- **Frames per second is not response time:** Self Forcing generates 17 frames per second in chunks, but its first frames take 0.69 s on an H100. Genie ran at about 1 frame per second. Measure the delay from an action to the first visible change.

**See:** [Classifier-Free Guidance and Guidance Schedules](../11_generative_models/diffusion.md#classifier-free-guidance-and-guidance-schedules) · [Latent Dynamics Planning and World-Model Link](../06_rl/model_based_rl.md#latent-dynamics-planning-and-world-model-link) · [Inverse Dynamics Models and Video-to-Action Pretraining](world_models_for_robotics.md#inverse-dynamics-models-and-video-to-action-pretraining) · [Deployment Limits, Latency, and Safety of Embodied World Models](world_models_for_robotics.md#deployment-limits-latency-and-safety-of-embodied-world-models) · **Learn more:** [UniSim](https://arxiv.org/abs/2310.06114) · [Genie](https://arxiv.org/abs/2402.15391) · [DIAMOND](https://arxiv.org/abs/2405.12399)

---

### Long-Horizon Drift, Exposure Bias, and Error Accumulation

**What:** A video model trained on real past frames must continue from its own frames at run time, a mismatch called exposure bias. Each small error makes the context less like the training data and the next prediction worse. Long rollouts therefore drift into wrong states or oversaturated images.

**Why/When:** It limits every rollout longer than the training clips, whether for games, driving or policy evaluation. The one-step loss does not show it.

**Key eq:** Each frame $x_t$ gets its own noise level $k_t$, where 0 is clean, and $\epsilon_t$ is the added noise. The model $\epsilon_\theta$ sees the noisy earlier frames. Three training schemes differ only in how the levels are drawn:

$$
\mathcal{L}(\theta) = \mathbb{E} \sum_t \left\Vert \epsilon_t - \epsilon_\theta\left(x_t^{k_t}, k_t \mid x_{1:t-1}^{k_{1:t-1}}\right) \right\Vert^2
$$

$$
\mathrm{teacher\ forcing}: k_{1:t-1} = 0, \qquad \mathrm{full\ sequence}: k_1 = \dots = k_t, \qquad \mathrm{Diffusion\ Forcing}: \mathrm{all}\ k\ \mathrm{independent}
$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(0); c, s = np.cos(0.3), np.sin(0.3); R = np.array([[c, s], [-s, c]])
phi = rng.uniform(0, 2 * np.pi, 5000); X = np.column_stack([np.cos(phi), np.sin(phi)])  # clean frames lie on a circle and turn by 0.3 per step
feat = lambda x: np.column_stack([x, x * (x**2).sum(1, keepdims=True)])  # both halves are equal on the circle, so clean data cannot separate them
fit = lambda sd: np.linalg.lstsq(feat(X + sd * rng.normal(size=X.shape)), X @ R, rcond=None)[0]  # noisy context, clean next frame
def errors(M, steps, start=0.001):  # rollout from a slightly wrong first frame: distance to the true frame, distance to the circle
    x, y = X[:200] + start * rng.normal(size=(200, 2)), X[:200]
    for _ in range(steps): x, y = np.clip(feat(x) @ M, -3, 3), y @ R  # pixel values saturate at 3
    return [float(f"{v:.1g}") for v in (np.linalg.norm(x - y, axis=1).mean(), np.abs(np.linalg.norm(x, axis=1) - 1).mean())]
models = {sd: fit(sd) for sd in (0.0, 0.1)}
print({sd: errors(M, 1, start=0)[0] for sd, M in models.items()})  # {0.0: 9e-16, 0.1: 0.009}
print([[errors(M, k) for k in (5, 10, 200)] for M in models.values()])  # [[[0.03, 0.03], [0.9, 0.9], [2.0, 2.0]], [[0.02, 0.008], [0.02, 0.009], [0.5, 0.009]]]
```

**Gotchas & Edge Cases:**

- **A perfect one-step score proves nothing:** trained on clean frames, the toy model has a one-step error of 9e-16. Started 0.001 off, it is wrong by 0.03 after 5 steps and by 0.9 after 10. Validate on rollouts as long as the ones you need.
- **Noisy context trades accuracy for stability:** training with noise of 0.1 on the context raises the one-step error to 0.009, but after 10 steps the rollout is still only 0.02 off. The model learns to pull a wrong frame back toward the data. Add noise to the context only and keep the target clean.
- **Valid is not the same as correct:** after 200 steps the noise-trained model is 0.009 from the circle of valid frames but 0.5 from the true one. The image looks perfect while the state is wrong. Compare with the real future, not only with a pool of real images.
- **Tell the model its context is imperfect:** Diffusion Forcing rolls out well beyond its training length by treating generated frames as slightly noisy. Labeling them as clean asks the model to trust its own errors fully.
- **Train on your own rollouts:** Self Forcing builds each training clip from the model's own frames and matches whole clips to real ones. It stays affordable with 4 denoising steps and gradients through only the final step of each frame.
- **A rolling window changes the input:** Self Forcing flickered once the first latent, which holds a single image, left the cache. The fix was to hide the first chunk in training while the last one is denoised. Rehearse every context that will occur at run time.
- **Shorter chunks mean more chances to fail:** earlier methods lost quality when they went from chunks to single frames, and Self Forcing did not. Its single-frame version cuts the delay from 0.69 s to 0.45 s, but also the speed from 17.0 to 8.9 frames per second.
- **Clip averages hide drift:** it builds up late, often as growing saturation or sharpness. Report scores for each part of the rollout and plot simple statistics such as mean color over time.
- **Rare places drift first:** DIAMOND's Counter-Strike model was more likely to drift in parts of the map that players seldom visit. Collect data there, or stop rollouts that enter such regions.
- **The sampler can cause the drift:** with 10 or fewer denoising steps, DIAMOND's DDPM version quickly drifted in rollouts of 1,000 frames, while its EDM version stayed stable even with one step. Compare samplers at the step count you can afford.

**See:** [Compounding Model Error and Short-Horizon Rollouts](../06_rl/model_based_rl.md#compounding-model-error-and-short-horizon-rollouts) · [Seq2Seq and Teacher Forcing](../02_deep_learning/rnn_lstm.md#seq2seq-and-teacher-forcing) · [DAgger and Interactive Imitation Learning](../06_rl/imitation_offline.md#dagger-and-interactive-imitation-learning) · [Attention Sinks and Sliding Window](../03_transformers/attention.md#attention-sinks-and-sliding-window) · **Learn more:** [Diffusion Forcing](https://arxiv.org/abs/2407.01392) · [Self Forcing](https://arxiv.org/abs/2506.08009) · [DIAMOND](https://arxiv.org/abs/2405.12399)

---

### Physical Plausibility vs Visual Fidelity in Video Models

**What:** A generated video can look real and still break physics: objects vanish, change shape or pass through each other. Fréchet Video Distance (FVD) measures how close generated clips are to a reference set in the feature space of a video network. It does not check whether any clip obeys a physical law.

**Why/When:** Choosing a video model as a simulator, data source or judge for robots. The model with the nicest clips can still teach a policy wrong dynamics.

**Key eq:** Feature means $\mu$ and covariances $\Sigma$ of real and generated clips, with features from the video network I3D. For a falling object, height $y_t$, frame interval $\delta$ and gravity $g$ give a direct physics check:

$$
\mathrm{FVD} = \Vert \mu_{\mathrm{real}} - \mu_{\mathrm{gen}} \Vert^2 + \mathrm{Tr}\left(\Sigma_{\mathrm{real}} + \Sigma_{\mathrm{gen}} - 2 (\Sigma_{\mathrm{real}} \Sigma_{\mathrm{gen}})^{1/2}\right)
$$

$$
\mathrm{violation}_t = \left\lvert \frac{y_{t+1} - 2 y_t + y_{t-1}}{\delta^2} + g \right\rvert
$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(0); t = np.arange(16) / 16
def fall(n=2000): return rng.uniform(0.8, 1.2, (n, 1)) + rng.uniform(0, 0.5, (n, 1)) * t - t**2  # height of a thrown ball over 16 frames, gravity 2
def frechet(a, b):  # Gaussian Frechet distance between two sets of row vectors, the formula behind FID and FVD
    ca, cb = np.atleast_2d(np.cov(a.T)), np.atleast_2d(np.cov(b.T)); ev = np.linalg.eigvals(ca @ cb).real.clip(0)
    return round(float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(ca + cb) - 2 * np.sqrt(ev).sum()), 2)
def broken(c): return round(float((np.abs(np.diff(c, 2, axis=1) * 256 + 2).max(1) > 0.1).mean()), 2)  # share of clips that violate gravity
real, fake = fall(), fall(); jump = fake.copy(); jump[:200, 8] += 0.5  # the ball teleports for one frame in 10% of the clips
clips = [fake, rng.permuted(fake, axis=1), fake[:, ::-1], jump]  # valid, frames shuffled, played backwards, teleporting
def scores(c): return frechet(real.reshape(-1, 1), c.reshape(-1, 1)), frechet(real, c), broken(c)  # frame distance, clip distance, broken share
print([scores(c) for c in clips])  # [(0.0, 0.0, 0.0), (0.0, 1.42, 1.0), (0.0, 2.55, 0.0), (0.0, 0.02, 0.1)]
print([round(float(np.mean([frechet(*rng.normal(size=(2, n, 16))) for _ in range(20)])), 1) for n in (100, 1000)])  # [1.7, 0.2]
```

**Gotchas & Edge Cases:**

- **Frame scores ignore order:** shuffling the frames of every clip leaves the frame distance at 0.0, although all clips now break gravity. The clip distance does react (1.42), which is why FVD uses a video network. Do not rank video models by image metrics alone.
- **Rare failures vanish in the average:** a ball that teleports in 10% of the clips moves the clip distance only to 0.02. Report the share of clips with a violation, 0.1 here, next to any distance.
- **Valid but different motion scores worst:** falls played backwards obey gravity (0.0 broken) and still get 2.55. A distance to a reference set measures similarity, not physics. Use a reference set that matches the task.
- **Small samples inflate the score:** two identical distributions are 1.7 apart with 100 samples and 0.2 with 1,000. Compare FVD values only at the same sample size, which rules out most comparisons across papers.
- **Realism did not predict physics:** Physics-IQ found no significant correlation between the two across 8 models (Pearson $r = -0.46$, $p = 0.249$). With so few models this does not show a trade-off either. Measure both.
- **The best model was far from reality:** on Physics-IQ in January 2025 the top score was 29.5%, where two real recordings of the same event reach 100%. Rerun the test on newer models instead of quoting this number.
- **Benchmarks also punish style:** Physics-IQ films with a fixed camera, so a model that adds cuts or camera moves loses points even when its physics is fine. Watch the failures before you blame the dynamics.
- **Scale fills gaps, not new ranges:** in a study of simple simulated scenes, going from 6 to 60 scene templates cut visibly wrong videos of new combinations from 67% to 10%. For speeds outside the training range, errors stayed an order of magnitude higher at every scale.
- **Models copy the nearest example:** in the same study a red square could turn into a ball, because all red training objects were balls. Color outweighed size, speed and shape. Vary such properties independently in the training data.
- **Automatic judges need checking:** VideoPhy asked people whether clips match their caption and obey everyday physics, and its best model as of October 2024, CogVideoX-5B, passed in 39.6% of cases. Test a learned judge against such human labels again for each new generator.

**See:** [JEPA vs Generative Reconstruction World Models](jepa_predictive.md#jepa-vs-generative-reconstruction-world-models) · [Synthetic Policy Evaluation with World Models](world_models_for_robotics.md#synthetic-policy-evaluation-with-world-models) · [JS Divergence, TV, and Wasserstein](../00_math/information_theory.md#js-divergence-tv-and-wasserstein) · [Statistical Power, Sample Sizing, and Confidence Intervals](../09_evaluation/eval_design.md#statistical-power-sample-sizing-and-confidence-intervals) · **Learn more:** [FVD](https://arxiv.org/abs/1812.01717) · [Physics-IQ](https://arxiv.org/abs/2501.09038) · [VideoPhy](https://arxiv.org/abs/2406.03520) · [Physical-Law Study](https://arxiv.org/abs/2411.02385)
