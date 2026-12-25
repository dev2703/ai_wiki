# JEPA and Predictive Representation Models
> Scope: joint-embedding predictive architectures as world models: energy view and collapse, V-JEPA masking, action-conditioned latent planning, uncertain futures, comparison with pixel reconstruction · **Related:** [README.md](README.md) · [latent_world_models.md](latent_world_models.md) · [video_world_models.md](video_world_models.md) · [world_models_for_robotics.md](world_models_for_robotics.md) · [self_supervised.md](../12_computer_vision/self_supervised.md) · **Source:** original papers

### Joint-Embedding Predictive Architecture Foundations

**What:** A joint-embedding predictive architecture (JEPA) encodes a context $x$ and a target $y$, then predicts the target's embedding from the context's embedding. The prediction error acts as an energy: low for compatible pairs, high otherwise. Nothing is decoded back to pixels, so the encoder is free to drop detail it cannot predict.

**Why/When:** The framework behind I-JEPA, V-JEPA and latent world models that plan without rendering frames. It fits when the raw target holds much detail that no model could predict and no task needs.

**Key eq:** Embeddings $s_x = f_\theta(x)$ and $s_y = f_{\bar\theta}(y)$ of size $d$, predictor $g_\phi$, optional latent $z$. VICReg stops collapse with variance and covariance terms on the batch covariance $C$, using weights 25, 25 and 1 in the order shown:

$$
E(x, y) = \min_{z} \Vert g_\phi(s_x, z) - s_y \Vert^2, \qquad \mathcal{L} = \lambda_{\mathrm{sim}} E + \lambda_{\mathrm{var}} \mathcal{L}_{\mathrm{var}} + \lambda_{\mathrm{cov}} \mathcal{L}_{\mathrm{cov}}
$$

$$
\mathcal{L}_{\mathrm{var}} = \frac{1}{d} \sum_{j} \max\left(0, 1 - \sqrt{C_{jj} + \varepsilon}\right), \qquad \mathcal{L}_{\mathrm{cov}} = \frac{1}{d} \sum_{i \neq j} C_{ij}^2
$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(0); n, d = 512, 8
s = rng.normal(size=(n, d)); perm = rng.permutation(n)  # s: content shared by the context x and the target y
def report(zx, zy):  # energy of true pairs, energy of shuffled pairs, VICReg variance and covariance terms
    E = lambda a, b: ((a - b) ** 2).mean(); C = np.cov(zy.T); off = C - np.diag(np.diag(C))
    v = np.maximum(0, 1 - np.sqrt(np.diag(C) + 1e-4)).mean()
    return [round(float(t), 2) for t in (E(zx, zy), E(zx, zy[perm]), v, (off**2).sum() / d)]
view = lambda: s + 0.1 * rng.normal(size=(n, d)); one = np.repeat(s[:, :1], d, axis=1)
print("healthy", report(view(), view()))  # healthy [0.02, 1.98, 0.02, 0.01]
print("constant", report(np.ones((n, d)), np.ones((n, d))))  # constant [0.0, 0.0, 0.99, 0.0]
print("rank one", report(one, one))  # rank one [0.0, 1.75, 0.06, 5.38]
```

**Gotchas & Edge Cases:**

- **Low energy everywhere is collapse:** the constant encoder reaches energy 0.0 on true pairs, better than the healthy one at 0.02, but it also gives 0.0 to shuffled pairs. A log that shows only the prediction loss calls this success. Track the energy of mismatched pairs too (1.98 when healthy).
- **Variance alone misses duplicated dimensions:** the rank-one encoder separates true from shuffled pairs (0.0 against 1.75), and its variance term is only 0.06. The covariance term exposes it, 5.38 against 0.01.
- **Put the hinge on the standard deviation:** the gradient of a hinge on the variance vanishes near collapse, exactly where it is needed. For an embedding shrunk to scale 0.01 with $\varepsilon = 10^{-4}$, the slope is $-0.71$ for the standard deviation and $-0.02$ for the variance.
- **The covariance term depends on batch size:** for ideal independent Gaussian features with $d = 256$ its expected value is 8.23 (255/31) at batch 32, 1.00 at 256 and 0.06 at 4,096. Small batches penalize healthy features, so gather embeddings across devices and compare values only at equal batch size.
- **Regularize the target side:** a penalty on $s_x$ alone leaves a loophole, because the predictor can map every context to one constant target. VICReg applies both terms to both branches.
- **EMA and stop-gradient do not remove the trivial solution:** a constant encoder still has zero loss under them. They change the training dynamics so that gradient descent rarely gets there, which is an empirical fact and no guarantee. Keep the variance and rank checks running.
- **JEPA names an architecture, not one loss:** the lecture notes linked below argue for regularizers that maximize embedding information. I-JEPA and V-JEPA rely on EMA targets instead, and LeWM on a distribution-matching penalty. Say which one you mean when comparing results.
- **An energy is not a likelihood:** there is no normalizer, so the energy ranks candidate futures for one context and says nothing about their probability. With learned targets its scale also drifts during training, so values from two checkpoints are not comparable.
- **Tell the predictor what was asked:** with no mask position, action or time gap as input, the best embedding drops everything that differs between $x$ and $y$. That yields invariance, as in contrastive learning, and invariance to motion is useless for a world model.
- **Negatives are the other cure, at a price:** contrastive training pushes up the energy of sampled mismatches, but the notes warn that the number needed can grow exponentially with dimension. That is why JEPAs lean on regularizers or EMA targets.

**See:** [Energy-Based Models and Partition Functions](../11_generative_models/flows_ebms.md#energy-based-models-and-partition-functions) · [Joint-Embedding Predictive Architectures and I-JEPA](../12_computer_vision/self_supervised.md#joint-embedding-predictive-architectures-and-i-jepa) · [Representation Collapse, Linear Probing, and kNN Eval](../12_computer_vision/self_supervised.md#representation-collapse-linear-probing-and-knn-eval) · [Latent Representation Collapse and Reconstruction Tradeoffs](latent_world_models.md#latent-representation-collapse-and-reconstruction-tradeoffs) · **Learn more:** [Latent-Variable EBMs lecture notes (Dawid and LeCun)](https://arxiv.org/abs/2306.02572) · [VICReg](https://arxiv.org/abs/2105.04906) · [I-JEPA](https://arxiv.org/abs/2301.08243)

---

### V-JEPA and Spatiotemporal Masking in Video

**What:** V-JEPA trains a video encoder by hiding large space-time regions of a clip and predicting their features from the visible rest. Each spatial mask is repeated across every frame, so a hidden location is never visible at another time. Targets come from an EMA copy of the encoder that sees the whole clip.

**Why/When:** Self-supervised backbones for action recognition, physical-plausibility scoring and latent planning. V-JEPA 2 scales the recipe and supplies the frozen encoder used in [Action-Conditioned JEPA and Latent Planning](#action-conditioned-jepa-and-latent-planning).

**Key eq:** Visible tokens $x$, full clip $y$, masked set $M$, mask token with position $\delta_j$, stop-gradient $\mathrm{sg}$, EMA momentum $m$. $N$ counts tokens for tubelets of 2 frames by 16 by 16 pixels:

$$
\mathcal{L} = \frac{1}{\lvert M \rvert} \sum_{j \in M} \left\Vert g_\phi(f_\theta(x), \delta_j) - \mathrm{sg}\left(f_{\bar\theta}(y)_j\right) \right\Vert_1, \qquad \bar\theta \leftarrow m \bar\theta + (1 - m) \theta
$$

$$
N = \frac{T}{2} \cdot \frac{H}{16} \cdot \frac{W}{16} = 8 \cdot 14 \cdot 14 = 1568 \quad (T = 16,\ H = W = 224)
$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(0); T, H, W = 16 // 2, 224 // 16, 224 // 16  # tubelets of 2 frames x 16 x 16 pixels
def blocks(n, scale):  # union of n rectangles, each covering `scale` of the frame, aspect ratio in (0.75, 1.5)
    m = np.zeros((H, W), bool)
    for _ in range(n):
        ar, area = rng.uniform(0.75, 1.5), scale * H * W; h, w = min(H, round((area * ar) ** 0.5)), min(W, round((area / ar) ** 0.5))
        i, j = rng.integers(H - h + 1), rng.integers(W - w + 1); m[i:i + h, j:j + w] = True
    return m
print(T * H * W, [round(float(np.mean([blocks(*b).mean() for _ in range(4000)])), 2) for b in ((8, 0.15), (2, 0.7))])  # 1568 [0.63, 0.84]
tube, rand = [np.repeat(blocks(8, 0.15)[None], T, axis=0) for _ in range(500)], rng.random((500, T, H, W)) < 0.9
twin = lambda Ms: round(float(np.mean([(M & ~M.all(0)).sum() / M.sum() for M in Ms])), 2)  # masked here, visible there in another frame
print(twin(tube), twin(rand))  # 0.0 0.52
```

**Gotchas & Edge Cases:**

- **Independent random masking leaks through time:** even at 90% masking, 52% of the hidden tokens are visible at the same place in some other frame ($1 - 0.9^7 = 0.52$). In a slow scene the model can copy them. Repeating one spatial mask over all frames brings this to 0.
- **Block scales do not add up:** eight blocks of scale 0.15 sum to 1.2 frames but overlap, and cover 0.63 in the sampler above; two blocks of scale 0.7 cover 0.84. The paper quotes about 90% masking on average, so measure the ratio your own sampler produces.
- **Tubes are necessary, not sufficient:** scattered tubes at 90% masking still gave features of low semantic quality in the paper's ablation. Large contiguous blocks force the model to infer objects instead of interpolating between neighboring patches.
- **Predicting only the future was not better:** restricting the context to the first frames of the clip lowered downstream accuracy. Hiding regions anywhere in time won, even though it looks less like a world model.
- **The target encoder dominates the encoder cost:** it processes all 1,568 tokens, while the context encoder sees about 157 at 90% masking. V-JEPA draws two masks per clip and reuses one target pass for both.
- **Attention cost explodes with clip size:** 64 frames at 384 pixels give 18,432 tokens, 11.8 times more than here and 138 times the attention pairs. V-JEPA 2 trains at 16 frames and 256 pixels, and raises both only in a short final phase.
- **Stop the schedules early:** the learning-rate, weight-decay and EMA schedules were computed for 112,500 iterations, but training stopped at 90,000, because the last part changes them too aggressively. A copy that runs its schedules to the end is a different recipe.
- **Average pooling undersells the features:** the loss never asks for linear separability. In the paper's comparison, an attentive probe scored 17.3 points higher than average pooling on Kinetics-400. Compare backbones only under the same probe.
- **Aggregate surprise to match the question:** prediction error can flag impossible events. If one of 16 frames jumps from 0.4 to 0.6, the mean moves only from 0.40 to 0.41 while the maximum reaches 0.60. The physics study below uses the average for matched pairs and the maximum for single videos.
- **Memory ends with the clip:** 16 frames at stride 4 cover about 2 seconds of 30 fps video. An object hidden for longer than that no longer exists for the model.

**See:** [Joint-Embedding Predictive Architectures and I-JEPA](../12_computer_vision/self_supervised.md#joint-embedding-predictive-architectures-and-i-jepa) · [Masked Image Modeling and MAE](../12_computer_vision/self_supervised.md#masked-image-modeling-and-mae) · [DiT Video Architectures and Spatiotemporal Attention](video_world_models.md#dit-video-architectures-and-spatiotemporal-attention) · [Patch Embeddings and Standard ViT Architecture](../12_computer_vision/vision_transformers.md#patch-embeddings-and-standard-vit-architecture) · **Learn more:** [V-JEPA](https://arxiv.org/abs/2404.08471) · [V-JEPA 2](https://arxiv.org/abs/2506.09985) · [Intuitive physics from video pretraining](https://arxiv.org/abs/2502.11831)

---

### Action-Conditioned JEPA and Latent Planning

**What:** Freeze a visual encoder, then train a predictor that maps current features and an action to the next features. To act, search for the action sequence whose predicted features end closest to those of a goal image. Training needs no reward, decoder or task label.

**Why/When:** Goal-image control for robots with reward-free robot data with recorded actions (about 62 hours for V-JEPA 2-AC), as in V-JEPA 2-AC. DINO-WM plans the same way on DINOv2 features, which were not trained as a JEPA.

**Key eq:** Frozen encoder $f$ with features $z_t = f(o_t)$, predictor $P_\phi$, goal image $o_g$, planning horizon $H$. The second loss term feeds the predictor its own output once:

$$
\mathcal{L} = \sum_t \left( \Vert P_\phi(z_t, a_t) - z_{t+1} \Vert_1 + \Vert P_\phi(P_\phi(z_t, a_t), a_{t+1}) - z_{t+2} \Vert_1 \right)
$$

$$
a^{\ast}_{t:t+H-1} = \arg\min_{a_{t:t+H-1}} \Vert \hat z_{t+H} - f(o_g) \Vert_1, \qquad \hat z_{k+1} = P_\phi(\hat z_k, a_k), \quad \hat z_t = z_t
$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(0); D = 64; A, b = rng.normal(size=(2, D)), rng.uniform(-1, 1, D)
def enc(p, deg=0):  # frozen encoder of a 2-D gripper position; deg rotates the camera
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg)); return np.tanh(p @ np.array([[c, s], [-s, c]]) @ A + b)
feat = lambda z, a: np.column_stack([a, z * a[:, :1], z * a[:, 1:]])  # the effect of an action depends on the state
p, a = rng.uniform(-1, 1, (4000, 2)), rng.uniform(-0.1, 0.1, (4000, 2))  # reward-free transitions, one camera
M = np.linalg.lstsq(feat(enc(p), a), enc(p + a) - enc(p), rcond=None)[0]  # predictor: z' = z + feat(z, a) M
def mpc(deg, p=np.array([[0.8, -0.6]]), goal=np.zeros((1, 2))):  # starts 1.0 away from the goal
    for _ in range(20):  # horizon 1: 500 capped actions, L1 energy to the goal embedding, execute the best
        c, z = rng.uniform(-0.1, 0.1, (500, 2)), enc(p, deg); p = p + c[np.abs(z + feat(np.repeat(z, 500, 0), c) @ M - enc(goal, deg)).sum(1).argmin()]
    return round(float(np.linalg.norm(p)), 2)
print({deg: mpc(deg) for deg in (0, 30, 60, 75, 90)})  # {0: 0.01, 30: 0.01, 60: 0.11, 75: 0.4, 90: 1.1}
```

**Gotchas & Edge Cases:**

- **A rotated camera rotates the actions:** the predictor learned from one viewpoint which feature change each action causes. The loop above still reaches the goal with the camera turned 30 degrees (0.01 away), falls short at 75 (0.4) and never gets there at 90 (1.1, against 1.0 at the start). The V-JEPA 2-AC authors tried different camera positions by hand before settling on one that worked well. Vary the viewpoint in training, or calibrate.
- **Replanning hides a wrong model:** a full step aimed $\varphi$ degrees off leaves $2\sin(\varphi/2)$ of the distance, 0.52 at 30 degrees and 1.0 at 60. Closed-loop success therefore tolerates large errors. Check open-loop predictions as well before trusting longer horizons.
- **A feature predictor is not automatically a JEPA:** DINO-WM keeps DINOv2 frozen and trains only the dynamics. Frozen features cannot collapse, but nothing the encoder discarded can be recovered, and small contact cues may be among the losses.
- **Planning cost multiplies:** V-JEPA 2-AC scores 800 samples over 10 iterations, 8,000 predictor calls at horizon 1, in 16 seconds per action on one RTX 4090. The paper's Cosmos baseline needed 4 minutes with 80 samples. Neither is a real-time controller; see [Deployment Limits, Latency, and Safety of Embodied World Models](world_models_for_robotics.md#deployment-limits-latency-and-safety-of-embodied-world-models).
- **Greedy energy needs sub-goals:** at horizon 1 every step must reduce the distance to the goal image. Fetching an object first moves the arm away from the final picture, so pick-and-place was run with a sequence of goal images.
- **The goal distance counts every patch equally:** V-JEPA 2-AC compares 256 patches of 1,408 features. An object that fills three patches is about 1% of the sum, so arm pose and background can outvote it. Take the goal image in the same scene with the arm where it should end.
- **Mask future frames in the predictor:** in DINO-WM, planning success on PushT with 1, 2 and 3 history frames was 0.76, 0.36 and 0.08 without a causal mask, and 0.76, 0.88 and 0.92 with it. Without the mask the predictor reads the answer during training.
- **Keep spatial features:** DINO-WM reached 0.90 on PushT with patch features and 0.44 with the single class token of the same backbone. A global vector says what is in the scene, not where the contact is.
- **Stay inside the action range of the data:** V-JEPA 2-AC caps each action at about 13 cm. A sampler that proposes larger moves queries the predictor where it was never trained, and the energy there means nothing.
- **Differentiable does not mean easy to descend:** DINO-WM planned PushT with success 0.86 using the cross-entropy method and 0.28 using gradient descent through the same model. Start with sampling.

**See:** [MPC and Cross-Entropy Method Planning](../06_rl/model_based_rl.md#mpc-and-cross-entropy-method-planning) · [Model-Predictive Planning in Learned World Models](world_models_for_robotics.md#model-predictive-planning-in-learned-world-models) · [TD-MPC and Implicit Latent Dynamics Planning](latent_world_models.md#td-mpc-and-implicit-latent-dynamics-planning) · [Non-Contrastive Self-Distillation with BYOL and DINO](../12_computer_vision/self_supervised.md#non-contrastive-self-distillation-with-byol-and-dino) · **Learn more:** [V-JEPA 2 and V-JEPA 2-AC](https://arxiv.org/abs/2506.09985) · [DINO-WM](https://arxiv.org/abs/2411.04983) · [PLDM: reward-free latent planning](https://arxiv.org/abs/2502.14819)

---

### Handling Stochasticity and Multimodal Futures in JEPA

**What:** A deterministic predictor returns one embedding per context. When several futures are possible, it settles on a statistic such as their mean or median. A JEPA can instead feed the predictor a latent variable $z$ that selects among futures, but the capacity of $z$ must be limited or it carries the whole answer.

**Why/When:** Contacts, other agents and hidden objects all make the future branch. It matters whenever a planner must weigh outcomes instead of matching the single most typical one.

**Key eq:** Distance $D$, code set $\mathcal{Z}$, capacity penalty $R(z)$ with weight $\lambda_z$. Without $z$, the best single prediction $c$ depends on the loss:

$$
E(x, y) = \min_{z \in \mathcal{Z}} \left[ D(g_\phi(s_x, z), s_y) + \lambda_z R(z) \right]
$$

$$
\arg\min_c \mathbb{E}\left[(s_y - c)^2 \mid x\right] = \mathbb{E}[s_y \mid x], \qquad \arg\min_c \mathbb{E}\left[\lvert s_y - c \rvert \mid x\right] = \mathrm{median}(s_y \mid x)
$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(0); n = 4000; x = rng.uniform(-3, 3, n); mode = np.where(rng.random(n) < 0.6, 1.0, -1.0)
y = x + mode + 0.05 * rng.normal(size=n)  # two possible futures for every context, 60/40
print(round(float(mode.mean()), 2), float(np.median(mode)))  # 0.2 1.0
def fit(K, w=0.0):  # prediction w * x + c[z]; the best of K codes z is chosen per sample (hard EM)
    c = np.quantile(y, (np.arange(K) + 0.5) / K)
    for _ in range(100):
        z = np.abs(y[:, None] - w * x[:, None] - c).argmin(1)
        sol = np.linalg.lstsq(np.column_stack([x, np.eye(K)[z]]), y, rcond=None)[0]; w, c = sol[0], sol[1:]
    energy = lambda ctx: np.abs(y[:, None] - w * ctx[:, None] - c).min(1).mean()
    return [round(float(v), 2) for v in (w, energy(x), energy(rng.permutation(x)))]
print({K: fit(K) for K in (1, 2, 64)})  # {1: [0.98, 0.96, 2.14], 2: [1.0, 0.04, 1.44], 64: [0.03, 0.03, 0.03]}
```

**Gotchas & Edge Cases:**

- **L2 blends, L1 takes coordinate medians:** with 1D futures at $+1$ and $-1$ in a 60/40 split, squared error returns 0.2 (which never happens) and L1 returns $+1$ (dropping the other 40%). In higher dimensions L1 takes the median of each coordinate separately, so three equally likely futures $(1, 1, -1)$, $(1, -1, 1)$ and $(-1, 1, 1)$ give $(1, 1, 1)$, which is none of them.
- **A free latent swallows the context:** with 64 codes the fit shrinks the weight on $x$ to 0.03 and scores energy 0.03 for right and shuffled contexts alike. It has learned no dynamics, yet its loss is the lowest of the three. Two codes keep the weight at 1.0 and separate the pairs, 0.04 against 1.44.
- **Test with shuffled contexts:** the training loss cannot tell the 2-code and 64-code models apart in the right direction. The energy gap between matched and mismatched contexts can, and it costs one extra forward pass.
- **Which optimum you get depends on the start:** the same 64-code model initialized with weight 1 keeps weight 1.0 and reaches energies of 0.01 and 1.29. The bad solution is one of several, so a single good run does not show that the capacity is safe.
- **Training sees the answer, planning does not:** during training $z$ is chosen by looking at $y$. At planning time you need a prior over $z$. Here a code drawn from the 60/40 prior picks the right future only 52% of the time ($0.6^2 + 0.4^2$).
- **Minimizing over $z$ while planning is wishful:** searching for the best action and the best $z$ together assumes the world will cooperate. Average over samples of $z$, or take the worst case when safety matters.
- **Well-known JEPAs ship without this latent:** I-JEPA, V-JEPA and V-JEPA 2-AC use one deterministic prediction per query, and their mask positions and actions are known inputs, not uncertainty. Do not credit them with modeling several futures.
- **Abstraction removes only irrelevant uncertainty:** an encoder can forget how leaves flutter. It cannot forget which way a ball will bounce without becoming useless for catching it.
- **Limiting capacity can fail the other way:** a strong penalty makes the predictor ignore $z$ and return to the average, the same failure as posterior collapse in a VAE. Var-JEPA trains $z$ with a variational bound and does use decoders; its tests (version of August 2026) cover simulated and tabular data, not video.
- **Ensembles measure something else:** disagreement between predictors shows where data is missing. All members can agree on the useless average 0.2. PLDM penalizes ensemble variance to stay near its data, which does not model branching futures.

**See:** [Reparameterization Trick and Posterior Collapse](../11_generative_models/autoencoders_vae.md#reparameterization-trick-and-posterior-collapse) · [VQ-VAE and Discrete Codebook Collapse](../11_generative_models/autoencoders_vae.md#vq-vae-and-discrete-codebook-collapse) · [Recurrent State-Space Models and Stochastic Latents](latent_world_models.md#recurrent-state-space-models-and-stochastic-latents) · [Energy-Based Models and Partition Functions](../11_generative_models/flows_ebms.md#energy-based-models-and-partition-functions) · **Learn more:** [Latent-Variable EBMs lecture notes (Dawid and LeCun)](https://arxiv.org/abs/2306.02572) · [Var-JEPA](https://arxiv.org/abs/2603.20111) · [PLDM: reward-free latent planning](https://arxiv.org/abs/2502.14819)

---

### JEPA vs Generative Reconstruction World Models

**What:** Generative world models are trained to rebuild observations, so they must encode whatever is visible and loud. JEPAs are trained to predict features, so they keep whatever is predictable and drop the rest. Neither rule is the same as keeping what the task needs.

**Why/When:** Choose reconstruction when people or other models must consume the frames, for example synthetic training data. Choose feature prediction when only planning matters and the background is noisy.

**Key eq:** Encoder $f$, decoder $D$, predictor $P$, anti-collapse term $\mathcal{R}$. In the linear case with observation covariance $\Sigma$, symmetric one-step covariance $\Sigma_1$ and no negative autocorrelations, each loss picks the top directions $W$ of a different criterion:

$$
\mathcal{L}_{\mathrm{rec}} = \Vert D(P(f(o_t), a_t)) - o_{t+1} \Vert^2, \qquad \mathcal{L}_{\mathrm{JEPA}} = \Vert P(f(o_t), a_t) - \mathrm{sg}(f(o_{t+1})) \Vert^2 + \mathcal{R}(f)
$$

$$
\max_{W^\top W = I} \mathrm{tr}(W^\top \Sigma W) \ \ (\mathrm{variance}), \qquad \max_{W^\top \Sigma W = I} \mathrm{tr}(W^\top \Sigma_1 W) \ \ (\mathrm{predictability})
$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(0); n = 20_000
ar = lambda rho: np.convolve(rng.normal(size=n), (1 - rho**2) ** 0.5 * rho ** np.arange(5000))[:n]  # unit-variance AR(1)
s, mix = ar(0.95), np.linalg.qr(rng.normal(size=(3, 3)))[0]  # s: the task state, hidden among two louder channels
def r2(f): return round(float(1 - np.var(s - f @ np.linalg.lstsq(f, s, rcond=None)[0]) / s.var()), 2)
def compare(distractors):
    X = np.column_stack([s, 10 * distractors]) @ mix; X = X - X.mean(0); _, S, Vt = np.linalg.svd(X, full_matrices=False)
    Z = X @ Vt.T / S  # whitened: the variance and covariance constraint that forbids collapse
    _, V = np.linalg.eigh(Z[:-1].T @ Z[1:] + Z[1:].T @ Z[:-1])  # directions ranked by how well z_t predicts z_{t+1}
    return r2(X @ Vt[:2].T), r2(Z @ V[:, -2:])  # 2-D latent: best reconstruction, best latent prediction
print("white noise", compare(rng.normal(size=(n, 2))))  # white noise (0.0, 1.0)
print("slow drift", compare(np.column_stack([ar(0.999), ar(0.999)])))  # slow drift (0.0, 0.0)
```

**Gotchas & Edge Cases:**

- **JEPAs ignore noise, not every distractor:** when the loud channels are white noise, the predictive latent explains all of the task state (1.0) and the reconstruction latent none (0.0). When they drift slowly they are more predictable than the state itself, and both latents score 0.0. A moving shadow can crowd out the object. Add actions, inverse dynamics or reward heads to anchor the features.
- **Latent size matters more than the loss here:** the toy keeps two of three dimensions on purpose. With three, both latents recover the state exactly. Try a larger latent before switching the training objective.
- **Noise strength decides the winner:** a 2025 analysis of linear models favors reconstruction when irrelevant features are weak and joint embedding when they are strong. It also shows that more data does not repair augmentations that miss the irrelevant features.
- **Diffusion is slow, reconstruction need not be:** the 16-second against 4-minute planning gap in the V-JEPA 2 paper is measured against a latent diffusion model. Dreamer trains with pixel reconstruction and still imagines without decoding a single frame.
- **Loss curves mean different things:** pixel targets are fixed, so reconstruction error is comparable across runs on the same data. JEPA targets move with the encoder, and a lower loss can simply mean easier targets.
- **No decoder means nothing to look at:** train a separate decoder on the frozen features for debugging, and cut its gradient. When DINO-WM let the decoder loss reach the predictor, PushT success fell from 0.92 to 0.80.
- **Feature prediction helped with physics, up to a point:** in a 2025 study V-JEPA picked the possible clip of a pair 98% of the time on IntPhys, while pixel predictors barely beat untrained networks. It showed no significant gain on collisions or solidity in the GRASP benchmark.
- **One feature vector is not a distribution:** a sampler can draw several sharp futures and show the spread. A deterministic JEPA returns a single embedding, so the comparison flips when outcomes branch.
- **The choice is not binary:** DreamerPro drops pixels but keeps the Dreamer agent, DINO-WM adds an optional decoder, and Var-JEPA decodes both sides. Describe the targets, the regularizer and the decoder separately.

**See:** [Latent Representation Collapse and Reconstruction Tradeoffs](latent_world_models.md#latent-representation-collapse-and-reconstruction-tradeoffs) · [Physical Plausibility vs Visual Fidelity in Video Models](video_world_models.md#physical-plausibility-vs-visual-fidelity-in-video-models) · [Latent Dynamics Planning and World-Model Link](../06_rl/model_based_rl.md#latent-dynamics-planning-and-world-model-link) · [Variational Autoencoders and the ELBO](../11_generative_models/autoencoders_vae.md#variational-autoencoders-and-the-elbo) · **Learn more:** [Joint embedding vs reconstruction](https://arxiv.org/abs/2505.12477) · [Intuitive physics from video pretraining](https://arxiv.org/abs/2502.11831) · [DINO-WM](https://arxiv.org/abs/2411.04983)
