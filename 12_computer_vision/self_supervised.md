# Self-Supervised Visual Learning
> Scope: contrastive learning and InfoNCE (canonical), SimCLR and MoCo, BYOL and DINO self-distillation, masked image modeling, I-JEPA, collapse diagnostics and probing · **Related:** [vision_transformers.md](vision_transformers.md) · [segmentation.md](segmentation.md) · [cnns.md](cnns.md) · [information_theory.md](../00_math/information_theory.md)

### Contrastive Learning and InfoNCE Loss

**What:** Contrastive learning pulls embeddings of a positive pair together and pushes them away from negatives. InfoNCE is the cross-entropy of picking the one positive out of $K$ candidates (1 positive, $K-1$ negatives) from temperature-scaled similarities.

**Why/When:** The objective behind CPC, SimCLR, MoCo, CLIP-style image-text training and dense retrievers. Image-text variants belong to [CLIP Dual-Encoder Contrastive Pretraining](../14_multimodal_vlm/contrastive_vl.md#clip-dual-encoder-contrastive-pretraining).

**Key eq:** Query $q$, candidates $k_j$ with positive $k_{+}$, unit-norm embeddings, temperature $T$. When negatives are drawn from the marginal, the loss bounds mutual information:

$$
\mathcal{L} = -\mathbb{E}\left[ \log \frac{\exp(q^{\top} k_{+} / T)}{\sum_{j=1}^{K} \exp(q^{\top} k_j / T)} \right], \qquad I(q; k_{+}) \ge \log K - \mathcal{L}
$$

**Example:**

```python
import math, torch, torch.nn.functional as F
q = F.normalize(torch.tensor([[1., 0.], [0., 1.], [-1., 0.]]), dim=1)
k = F.normalize(torch.tensor([[2., 1.], [0., 1.], [-1., -1.]]), dim=1)
def info_nce(q, k, T):                    # row i of k is the positive of row i of q
    return F.cross_entropy(q @ k.T / T, torch.arange(len(q))).item()
for T in (1.0, 0.1):                      # T, loss, MI lower bound in nats
    print(T, round(info_nce(q, k, T), 4), round(math.log(3) - info_nce(q, k, T), 4))
# 1.0 0.5225 0.5761
# 0.1 0.0016 1.097
same = torch.ones(3, 2) / 2 ** 0.5        # collapsed encoder: every embedding equal
print(round(info_nce(same, same, 0.1), 4), round(math.log(3), 4))  # 1.0986 1.0986
```

**Gotchas & Edge Cases:**

- **The bound saturates at $\log K$:** $\mathcal{L} \ge 0$ whenever the positive is in the denominator, so the MI estimate can never exceed $\log K$, which is 5.545 nats at $K = 256$. A loss near 0 means the task is too easy to measure more.
- **Chance level is the collapse signature:** identical embeddings give exactly $\log K$, here 1.0986. A loss pinned at $\log K$ (or $\log(2N-1)$ for NT-Xent with $N$ source images) means nothing is being learned.
- **Skipping normalization changes the objective:** raw dot products let norm growth stand in for temperature, so the loss falls without better angles. Call `F.normalize` on both sides, in float32.
- **Temperature controls hardness:** small $T$ concentrates the gradient on the closest negatives, including false ones; large $T$ weights all negatives almost equally. Values such as 0.07 or 0.1 are tuned, not universal.
- **False negatives are built in:** two images of one class, or duplicates in a batch, get pushed apart. Deduplicate, mask known positives, or use a supervised contrastive loss when labels exist.
- **Positives on the diagonal need matching order:** `torch.arange` labels assume row $i$ of both matrices is the same source. With distributed gather, offset labels by `rank * batch_size`.
- **Gathered negatives carry no gradient:** `torch.distributed.all_gather` outputs are detached from the graph, so splice the local tensor back into its slot or use an autograd-aware gather.
- **Loss values do not compare across $K$:** doubling the batch raises the chance-level loss by $\ln 2$. Compare runs by a downstream metric, or at equal $K$ and $T$.
- **FP16 breaks masked logits:** filling the diagonal with `-1e9` overflows to `-inf` or errors in half precision. Use `-inf` deliberately or `torch.finfo(dtype).min`, and compute the loss in float32.
- **The bound is on the joint, not on usefulness:** high MI can come from shortcuts such as color histograms shared by both crops. Augmentations decide which information is kept.

**See:** [Mutual Information and PMI](../00_math/information_theory.md#mutual-information-and-pmi) · [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · [SimCLR, MoCo, and Augmentation Invariance](#simclr-moco-and-augmentation-invariance) · **Learn more:** [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748)

---

### SimCLR, MoCo, and Augmentation Invariance

**What:** Both learn that two augmented views of one image should match while other images should not. SimCLR takes negatives from a large batch with one shared encoder. MoCo takes them from a queue of past keys produced by a slowly updated momentum encoder.

**Why/When:** Standard contrastive pretraining for vision backbones. MoCo fits memory-limited training; SimCLR is the simplest design when large batches are available.

**Key eq:** NT-Xent over $2N$ views for anchor $i$ with positive $p(i)$, and MoCo's key encoder with keep rate $m$:

$$
\ell_i = -\log \frac{\exp(\mathrm{sim}(z_i, z_{p(i)}) / T)}{\sum_{j \ne i} \exp(\mathrm{sim}(z_i, z_j) / T)}, \qquad \theta_k \leftarrow m \theta_k + (1 - m) \theta_q
$$

**Example:**

```python
import math, torch, torch.nn.functional as F
z = F.normalize(torch.tensor([[1., 0.], [0., 1.], [.9, .1], [.2, 1.]]), dim=1)  # x0 x1 x0' x1'
sim = (z @ z.T / 0.5).fill_diagonal_(float("-inf"))   # an anchor never scores itself
print(round(F.cross_entropy(sim, torch.tensor([2, 3, 0, 1])).item(), 4))  # 0.3255
queue, ptr, K = torch.zeros(6, 2), 4, 6               # MoCo FIFO of keys
queue[(ptr + torch.arange(4)) % K] = z                # wraps around the end
ptr = (ptr + 4) % K
print(ptr, int((queue.norm(dim=1) > 0).sum()))  # 2 4
print(round(math.log(0.5) / math.log(0.999)), 65536 // 256)  # 693 256
```

**Gotchas & Edge Cases:**

- **Augmentations define the invariances:** random crop plus color distortion was the key combination in SimCLR. Color jitter destroys information a task may need (ripeness, traffic lights), and flips break text and left/right.
- **Color shortcut without distortion:** two crops of one image share a color histogram, so the network can match views without learning shape.
- **Throw away the projection head:** SimCLR's loss acts on $z = g(h)$, but the representation before the head, $h$, transfers better. Exporting $z$ is a common silent regression.
- **BatchNorm leaks the answer:** query and positive computed on the same device share batch statistics. MoCo shuffles keys across GPUs; SimCLR uses global BatchNorm statistics.
- **The momentum encoder gets no gradient:** update it under `torch.no_grad()`, keep it out of the optimizer, and initialize it as a copy of the query encoder. Also decide what to do with its buffers, which an EMA over `parameters()` skips.
- **$m$ is a keep rate:** $m = 0.999$ halves the old weights' influence after 693 updates. Writing the update with $m$ and $1-m$ swapped copies the query encoder almost every step and destabilizes the queue.
- **Queue staleness:** 65,536 keys at batch 256 span 256 iterations. A fast-moving encoder makes old keys inconsistent, which is why $m$ is close to 1.
- **Enqueue after the loss, and check wrap-around:** enqueuing current keys first puts the positive among the negatives. A queue size that is not a multiple of the batch needs modular indexing as above.
- **Cold queue:** a randomly initialized queue supplies meaningless negatives at the start, so early loss values are not comparable.
- **The loss is symmetrized:** NT-Xent averages all $2N$ anchors. Averaging only one direction uses half the anchors, so the gradient is noisier; its scale halves only if you still divide by $2N$.

**See:** [Contrastive Learning and InfoNCE Loss](#contrastive-learning-and-infonce-loss) · [Batch Normalization](../02_deep_learning/regularization_norm.md#batch-normalization) · [Data Augmentation and Early Stopping](../02_deep_learning/regularization_norm.md#data-augmentation-and-early-stopping) · **Learn more:** [SimCLR](https://arxiv.org/abs/2002.05709) · [MoCo](https://arxiv.org/abs/1911.05722)

---

### Non-Contrastive Self-Distillation with BYOL and DINO

**What:** A student learns to match a teacher's output on another view, with no negatives. The teacher is an exponential moving average (EMA) of the student and receives no gradient. BYOL adds a predictor to the student only; DINO centers and sharpens teacher probabilities.

**Why/When:** DINO and DINOv2 supply frozen backbones for segmentation, depth, retrieval and robotics, where dense patch features matter.

**Key eq:** BYOL regresses normalized vectors. DINO uses cross-entropy with teacher center $c$ and temperatures $T_t \lt T_s$; keep rate $m$:

$$
\mathcal{L}_{\mathrm{BYOL}} = 2 - 2 \cos(q_{\theta}(z_{s}), z_{t}), \qquad \mathcal{L}_{\mathrm{DINO}} = -\sum_k P_t^{(k)} \log P_s^{(k)}
$$

$$
P_t = \mathrm{softmax}\left( \frac{g_t - c}{T_t} \right), \qquad \theta_t \leftarrow m \theta_t + (1 - m) \theta_s
$$

**Example:**

```python
import math, torch
g = torch.tensor([[5., 1., 0., 0.], [4., 2., 0., 1.]])   # teacher logits, dim 0 dominates
H = lambda p: round(torch.special.entr(p).sum(-1).mean().item(), 3)
c = g.mean(0)                                            # center (DINO keeps an EMA of this)
print(H((g / 0.04).softmax(-1)))                         # 0.0
print(H(((g - c) / 10).softmax(-1)), round(math.log(4), 3))  # 1.385 1.386
P = ((g - c) / 0.04).softmax(-1)
print(H(P), P.argmax(-1).tolist())                       # 0.347 [0, 1]
```

**Gotchas & Edge Cases:**

- **Centering and sharpening fix opposite failures:** centering stops one dimension dominating but pushes toward uniform; sharpening does the reverse. Removing either one collapses.
- **Stop-gradient is not optional:** compute teacher outputs under `no_grad`. Back-propagating into the teacher removes the asymmetry and permits the constant solution.
- **The predictor is student-only:** BYOL's $q_{\theta}$ has no counterpart in the target. In the paper's ablation, removing it leads to collapse.
- **EMA is a teacher, not a smoothing trick:** DINO and BYOL raise $m$ from 0.996 toward 1 on a cosine schedule. Resuming without the schedule step and teacher weights changes training.
- **Teacher temperature warmup:** DINO uses $T_s = 0.1$ and raises $T_t$ from 0.04 to 0.07 over the first 30 epochs. Starting too soft (above about 0.06) collapses to the uniform distribution, with loss stuck at $\ln K$.
- **Skip the identical-view term:** with multi-crop, only global crops go to the teacher, and the pair where student and teacher see the same crop is excluded.
- **Center across all GPUs:** a per-device center differs between replicas. All-reduce the batch mean before the EMA update of $c$.
- **A falling loss is not the signal:** the target moves with the student. Track the entropy of $P_t$, per-dimension variance and kNN accuracy.
- **DINOv2 is more than larger DINO:** it adds a patch-level masked (iBOT) loss, KoLeo spreading regularization, separate image and patch heads, Sinkhorn-Knopp centering and a short high-resolution stage.
- **Resize to the patch grid:** a patch-14 DINOv2 backbone on a side that is not a multiple of 14 either errors or silently drops border pixels, depending on the wrapper.

**See:** [Representation Collapse, Linear Probing, and kNN Eval](#representation-collapse-linear-probing-and-knn-eval) · [Knowledge Distillation](../04_llm_training/compression.md#knowledge-distillation) · [Dynamic Resolution, NaViT, and Register Tokens](vision_transformers.md#dynamic-resolution-navit-and-register-tokens) · **Learn more:** [BYOL](https://arxiv.org/abs/2006.07733) · [DINO](https://arxiv.org/abs/2104.14294) · [DINOv2](https://arxiv.org/abs/2304.07193)

---

### Masked Image Modeling and MAE

**What:** Masked image modeling hides patches and trains a network to predict them from the visible ones. The masked autoencoder (MAE) encodes only the visible 25%, then a lightweight decoder adds mask tokens and reconstructs the missing pixels.

**Why/When:** Cheap pretraining for large ViTs, including the SAM image encoder. It relies on little augmentation and no negatives.

**Key eq:** Masked set $M$, patch pixels $x_i$, patch dimension $D = P^2 C$, prediction $\hat x_i$, patch mean $\mu_i$ and standard deviation $s_i$:

$$
\mathcal{L} = \frac{1}{\lvert M \rvert D} \sum_{i \in M} \Vert \hat x_i - y_i \Vert^2, \qquad y_i = \frac{x_i - \mu_i}{\sqrt{s_i^2 + \mathrm{eps}}}
$$

**Example:**

```python
import torch
torch.manual_seed(0)
B, N, D = 2, 196, 4                                    # 14 x 14 patches of a 224 image
x = torch.arange(B * N * D, dtype=torch.float32).reshape(B, N, D)
keep = int(N * (1 - 0.75))
shuf = torch.rand(B, N).argsort(1); restore = shuf.argsort(1)
vis = x.gather(1, shuf[:, :keep, None].expand(-1, -1, D))       # encoder input
mask = restore >= keep                                          # True = masked, original order
full = torch.cat([vis, torch.zeros(B, N - keep, D)], 1)         # append mask tokens
full = full.gather(1, restore[..., None].expand(-1, -1, D))     # unshuffle
print(keep, tuple(vis.shape), int(mask[0].sum()))  # 49 (2, 49, 4) 147
print(torch.equal(full[~mask], x[~mask]), bool((full[mask] == 0).all()))  # True True
```

**Gotchas & Edge Cases:**

- **Loss on masked patches only:** averaging over all patches rewards copying visible input and dilutes the signal.
- **Unshuffle with the inverse permutation:** restore order with `argsort` of the shuffle before adding positional embeddings. Using the shuffle itself runs cleanly and scrambles the image.
- **Add position to mask tokens:** all mask tokens are the same vector, so without decoder positional embeddings every masked patch gets the same prediction.
- **Low mask ratios are too easy:** images are spatially redundant, and neighbors interpolate missing pixels. MAE masks about 75%, far above the roughly 15% used in BERT.
- **Normalized targets change the output space:** with per-patch normalization the prediction is not an image. Invert with the true patch statistics for visualization, and guard flat patches with `eps`.
- **Discard the decoder:** downstream tasks use the encoder on all patches. The token count then differs from pretraining, so pooling and position handling must match.
- **Linear probing understates MAE:** its features are less linearly separable than contrastive ones yet fine-tune well. Report both.
- **CNNs need sparse handling:** dense convolutions leak information across masked regions, unlike a ViT that simply drops tokens.
- **Block and random masks differ:** large contiguous blocks are harder than random patches at equal ratio, so ratios do not transfer between masking schemes.

**See:** [Patch Embeddings and Standard ViT Architecture](vision_transformers.md#patch-embeddings-and-standard-vit-architecture) · [Joint-Embedding Predictive Architectures and I-JEPA](#joint-embedding-predictive-architectures-and-i-jepa) · [Promptable Segmentation and SAM Architecture](segmentation.md#promptable-segmentation-and-sam-architecture) · **Learn more:** [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377)

---

### Joint-Embedding Predictive Architectures and I-JEPA

**What:** A joint-embedding predictive architecture (JEPA) predicts the representation of a hidden part from a visible part, not its pixels. I-JEPA encodes a context block, then predicts target-block features produced by an EMA target encoder, conditioned on target position.

**Why/When:** Self-supervision without hand-designed view augmentations or pixel decoding. The same idea underlies latent world models, covered in [Joint-Embedding Predictive Architecture Foundations](../16_world_models/jepa_predictive.md#joint-embedding-predictive-architecture-foundations).

**Key eq:** $M$ target blocks with patch sets $B_i$, predictor output $\hat s_j$, target-encoder feature $s_j$ (no gradient):

$$
\mathcal{L} = \frac{1}{M} \sum_{i=1}^{M} \sum_{j \in B_i} \Vert \hat s_j - s_j \Vert_2^2
$$

**Example:**

```python
import torch, torch.nn.functional as F
def block(top, left, h, w):                            # boolean mask on a 14 x 14 patch grid
    m = torch.zeros(14, 14, dtype=torch.bool); m[top:top + h, left:left + w] = True; return m
targets = torch.stack([block(0, 0, 6, 6), block(0, 8, 6, 6), block(8, 0, 6, 6), block(4, 4, 6, 6)])
context = block(0, 0, 13, 13) & ~targets.any(0)        # context never sees a target patch
print(int(context.sum()), targets.sum((1, 2)).tolist(), round(36 / 196, 3))  # 49 [36, 36, 36, 36] 0.184
s, s_hat = torch.ones(36, 8), torch.zeros(36, 8)
print(((s_hat - s) ** 2).sum(-1).mean().item(), F.mse_loss(s_hat, s).item())  # 8.0 1.0
print(F.smooth_l1_loss(s_hat, s).item())  # 0.5
```

**Gotchas & Edge Cases:**

- **Remove overlap from the context:** context patches that also lie in a target block turn prediction into copying.
- **Mask the target encoder's output, not its input:** targets come from encoding the full image and then selecting block patches, so each feature carries global context.
- **Collapse is possible:** unlike MAE's fixed pixel targets, learned targets admit a constant solution. The EMA target encoder and predictor asymmetry avoid it in practice; the paper starts $m$ at 0.996 and raises it to 1.
- **Block size matters:** the paper uses 4 targets of scale 0.15 to 0.2 and a context of scale 0.85 to 1.0 before overlap removal. Tiny targets encourage local texture prediction.
- **Position tells the predictor what to predict:** mask tokens need the target positions; otherwise all targets get the same answer.
- **Paper and code losses differ:** the paper states the squared L2 distance above, while the released code applies smooth L1 to layer-normalized targets. Reduction over the feature dimension also rescales the loss by $D$ (in the example, the per-patch mean squared L2 is 8.0 vs elementwise MSE 1.0).
- **No pixels to inspect:** a low latent error does not show what was predicted. Use linear or kNN probes and variance checks.
- **Not augmentation-free in practice:** light preprocessing remains; the claim is that it does not depend on strong view augmentations for invariance.
- **Which encoder to export:** evaluation in the paper uses the target encoder. Loading the context encoder by key-name guesswork gives different numbers.

**See:** [Masked Image Modeling and MAE](#masked-image-modeling-and-mae) · [Latent Dynamics Planning and World-Model Link](../06_rl/model_based_rl.md#latent-dynamics-planning-and-world-model-link) · [Representation Collapse, Linear Probing, and kNN Eval](#representation-collapse-linear-probing-and-knn-eval) · **Learn more:** [I-JEPA](https://arxiv.org/abs/2301.08243)

---

### Representation Collapse, Linear Probing, and kNN Eval

**What:** Collapse means the encoder outputs a constant (complete) or uses only a few directions (dimensional). Frozen features are then judged without fine-tuning: a linear probe trains one linear classifier, and kNN votes among nearest labeled embeddings.

**Why/When:** The standard health checks and comparison protocol for self-supervised backbones, since the pretraining loss is not comparable across methods.

**Key eq:** Unit features $f$, positive pair $(x, x^{+})$. Effective rank uses singular values $\sigma_i$ of centered embeddings:

$$
\mathcal{L}_{\mathrm{align}} = \mathbb{E} \Vert f(x) - f(x^{+}) \Vert^2, \qquad \mathcal{L}_{\mathrm{unif}} = \log \mathbb{E} e^{-2 \Vert f(x) - f(y) \Vert^2}
$$

$$
\mathrm{erank} = \exp\left( -\sum_i p_i \log p_i \right), \qquad p_i = \frac{\sigma_i}{\sum_j \sigma_j}
$$

**Example:**

```python
import torch
def erank(Z):
    s = torch.linalg.svdvals(Z - Z.mean(0))
    return round(torch.special.entr(s / s.sum()).sum().exp().item(), 2)
Z = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
print(erank(Z), erank(Z[:, :1] @ torch.ones(1, 2)))       # 2.0 1.0
unif = lambda X: round(torch.pdist(X).pow(2).mul(-2).exp().mean().log().item(), 3)
print(unif(Z), unif(torch.ones(4, 2)))  # -4.396 0.0
sim, y = torch.tensor([0.9, 0.7, 0.69]), torch.tensor([1, 0, 0])   # 3 neighbors
print(torch.bincount(y, (sim / 0.07).exp()).argmax().item(), torch.bincount(y).argmax().item())  # 1 0
```

**Gotchas & Edge Cases:**

- **Alignment alone is trivially optimal:** a constant encoder gets $\mathcal{L}_{\mathrm{align}} = 0$. Uniformity is then 0, its worst value, so read both.
- **Dimensional collapse hides from variance checks:** duplicated dimensions each have healthy variance while rank is 1, as above. Inspect the singular spectrum too.
- **Effective rank is bounded by the sample count:** $n$ centered samples have rank at most $n - 1$. Measure with many more samples than dimensions, and handle all-zero spectra, which give `nan`.
- **Weighted and majority kNN differ:** one very close neighbor outvotes two farther ones in the example. State $k$, the similarity and the weighting; DINO reports 20 neighbors working well.
- **Freeze really means freeze:** set `eval()` and `requires_grad_(False)`. Otherwise BatchNorm statistics drift on the probe data and the encoder is no longer the one claimed.
- **Probe recipes move the number:** feature layer, class token vs pooled patches, BatchNorm before the classifier, augmentation and learning-rate sweeps all matter. Compare only under one protocol.
- **Do not tune on the test split:** sweeping probe learning rate or $k$ on test data inflates results.
- **Cached features freeze augmentation:** precomputing embeddings makes probing fast but removes random crops, which changes results relative to on-the-fly protocols.
- **Global accuracy says little about dense quality:** a backbone can probe well on classification and poorly on segmentation or depth. Probe the task you care about.

**See:** [k-Nearest Neighbors](../01_classic_ml/instance_bayes.md#k-nearest-neighbors) · [Logistic Regression](../01_classic_ml/linear_models.md#logistic-regression) · [SVD and Low-Rank Approximation](../00_math/linear_algebra.md#svd-and-low-rank-approximation) · **Learn more:** [Alignment and Uniformity on the Hypersphere](https://arxiv.org/abs/2005.10242)
