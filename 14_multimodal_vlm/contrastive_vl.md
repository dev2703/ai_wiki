# Contrastive Vision-Language Models
> Scope: CLIP dual encoders, the SigLIP sigmoid loss, zero-shot classification and the modality gap, image-text retrieval and compositional limits, web-scale caption curation and scaling laws · **Related:** [vlm_architectures.md](vlm_architectures.md) · [vlm_tasks_eval.md](vlm_tasks_eval.md) · [self_supervised.md](../12_computer_vision/self_supervised.md) · [vision_transformers.md](../12_computer_vision/vision_transformers.md) · **Source:** primary papers linked in each card

### CLIP Dual-Encoder Contrastive Pretraining

**What:** CLIP trains an image encoder and a text encoder so that a matching image and caption score higher than every mismatched pair in the batch. The loss averages two cross-entropies over one $N \times N$ similarity matrix: images picking captions and captions picking images.

**Why/When:** The starting point for zero-shot classifiers, image-text search, text conditioning in image generators and the vision tower of many VLMs. InfoNCE itself is covered in its canonical card, linked below.

**Key eq:** Unit-norm image features $x_i$ and text features $y_j$, learned log-scale $t$ (initialized to $\ln(1/0.07)$, capped at $\ln 100$), logits $s_{ij}$:

$$
s_{ij} = e^{t} x_i^{\top} y_j, \qquad \mathcal{L} = -\frac{1}{2N} \sum_{i=1}^{N} \left( \log \frac{e^{s_{ii}}}{\sum_j e^{s_{ij}}} + \log \frac{e^{s_{ii}}}{\sum_j e^{s_{ji}}} \right)
$$

**Example:**

```python
import math, torch, torch.nn.functional as F
x = F.normalize(torch.tensor([[1., .2], [.1, 1.], [-1., .3]]), dim=1)   # image features
y = F.normalize(torch.tensor([[1., .6], [.5, 1.], [-1., 1.]]), dim=1)   # matching captions
t = torch.tensor(math.log(1 / 0.07))                                    # learned log-scale
def clip_loss(x, y):
    s, gold = t.exp() * x @ y.T, torch.arange(len(x))
    return (F.cross_entropy(s, gold) + F.cross_entropy(s.T, gold)) / 2
print(round(t.exp().item(), 2), round(clip_loss(x, y).item(), 4))  # 14.29 0.0128
p = torch.tensor(6., requires_grad=True)                                # drifted above ln(100)
p.exp().clamp(max=100).backward()
print(p.grad.item())  # 0.0
print(round(p.data.clamp_(max=math.log(100)).item(), 4), round(p.exp().item(), 2))  # 4.6052 100.0
```

**Gotchas & Edge Cases:**

- **Clamp the parameter, not the output:** `exp().clamp(max=100)` has zero gradient above the cap, as the example shows, so the scale cannot learn its way back down. Clamp the log-scale in place to $\ln 100 \approx 4.6052$ after each optimizer step.
- **Keep weight decay off the log-scale:** CLIP decays only weights that are not gains or biases. Decay pulls $t$ toward 0, which means a scale of 1 and a nearly flat softmax.
- **Gradient accumulation adds no negatives:** eight micro-batches of 512 are eight 512-way problems, not one 4,096-way problem. Encode everything once without gradients, compute the loss on the cached features, then encode again to backpropagate.
- **Duplicate captions put a floor under the loss:** two identical texts in a batch tie, so those image rows cannot go below $\ln 2 \approx 0.693$ and correct pairs get pushed apart. Deduplicate captions per batch, or treat equal texts as joint positives.
- **Long text is rejected or cut:** the released tokenizer has a context of 77 tokens including the start and end markers. Longer input raises an error, and `truncate=True` silently drops the tail instead.
- **The end token is found by `argmax`:** the reference text encoder pools at the position with the largest token ID. A new special token with a higher ID moves that position and quietly ruins the embedding of every text that contains it.
- **Activation mismatch loads without errors:** OpenAI checkpoints use QuickGELU, `x * sigmoid(1.702 * x)`. A model definition with standard GELU accepts the same weights and returns worse features.
- **Use the checkpoint's own preprocessing:** CLIP has its own channel mean and standard deviation, bicubic resizing and a center crop. ImageNet statistics shift every feature, and the crop hides objects near the border.
- **Only the pooled vectors are aligned:** the loss never compares patch tokens with text, so patch-text cosine maps are unreliable. LLaVA instead reads patch features from the layer before the last and trains a projector on them.
- **Compute logits in FP32:** near 0.3, adjacent BF16 values are 0.00195 apart, which becomes a step of 0.195 logits at scale 100. Cast features to float before the matrix product and the cross-entropy.

**See:** [Contrastive Learning and InfoNCE Loss](../12_computer_vision/self_supervised.md#contrastive-learning-and-infonce-loss) · [SigLIP Sigmoid Pairwise Contrastive Loss](#siglip-sigmoid-pairwise-contrastive-loss) · [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · **Learn more:** [CLIP](https://arxiv.org/abs/2103.00020) · [ALIGN](https://arxiv.org/abs/2102.05918) · [LLaVA](https://arxiv.org/abs/2304.08485)

---

### SigLIP Sigmoid Pairwise Contrastive Loss

**What:** SigLIP turns contrastive pretraining into independent yes/no decisions: for every image-text pair in the batch, do the two match? Each pair gets its own logistic loss, so no softmax over the whole batch is needed.

**Why/When:** Vision tower of VLMs such as LLaVA-OneVision and Idefics2, and the practical choice when memory limits the batch. In the paper its advantage over softmax is largest at small batch sizes and shrinks as the batch grows.

**Key eq:** Label $z_{ij} = 1$ for a matching pair and $-1$ otherwise, log-scale $t$, bias $b$, sigmoid $\sigma(\cdot)$; training starts at $e^{t} = 10$ and $b = -10$:

$$
\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{j=1}^{N} \log \sigma\left( z_{ij} \left( e^{t} x_i^{\top} y_j + b \right) \right)
$$

**Example:**

```python
import math, torch, torch.nn.functional as F
softplus = lambda v: math.log1p(math.exp(v))
init = lambda n, b: softplus(-b) + (n - 1) * softplus(b)                # per-image loss, cosines 0
print([round(init(16384, b), 1) for b in (-10, 0, 10)])  # [10.7, 11356.5, 163830.7]
x = F.normalize(torch.tensor([[1., .2], [.1, 1.], [-1., .3]]), dim=1)
y = F.normalize(torch.tensor([[1., .6], [.5, 1.], [-1., 1.]]), dim=1)
z = 2 * torch.eye(3) - 1                                                # +1 match, -1 otherwise
def pair_loss(cols):                                                    # any subset of captions
    return -F.logsigmoid(z[:, cols] * (10 * x @ y[cols].T - 10)).sum() / len(x)
whole, chunked = pair_loss([0, 1, 2]), sum(pair_loss([j]) for j in range(3))
print(round(whole.item(), 4), round(chunked.item(), 4))  # 1.2077 1.2077
print([round(v, 3) for v in (10 * x @ y.T - 10).sigmoid().sum(1).tolist()])  # [0.379, 0.384, 0.232]
```

**Gotchas & Edge Cases:**

- **The paper's equation and pseudocode disagree on the sign of $b$:** the displayed loss corresponds to logits $e^{t} x_i^{\top} y_j - b$, while the pseudocode adds $b$. Starting at $-10$ is right only for the added form. Mixing the two starts the example at 163830.7 instead of 10.7.
- **The bias carries the class imbalance:** each image has one match and $N - 1$ mismatches. Starting at $b = 0$ gives a loss of $N \ln 2$, which is 11356.5 at a batch size of 16,384, and the first steps only learn to say no.
- **CLIP's scale cap is not part of SigLIP:** the paper's pseudocode has no clamp, and the ten checkpoints Google released learned scales from 110 to 138. OpenCLIP's training loop caps every model at 100 after each step (as of 2026-12), so fine-tuning one of them there lowers its scale at once.
- **Divide by $N$, not $N^2$:** `BCEWithLogitsLoss` averages over all pairs by default, which shrinks loss and gradient by a factor of $N$. It also expects 0/1 labels, not $\pm 1$.
- **Scores do not sum to 1:** each score is a separate match probability, and the rows of the example sum to 0.379, 0.384 and 0.232. Use `sigmoid`, not `softmax`, and expect that no label or several labels may pass a threshold.
- **Probabilities reflect the training batch, not your task:** the bias was learned with one match per tens of thousands of pairs, so correct pairs can score well below 0.5. Choose thresholds on your own validation data.
- **No global softmax does not mean no communication:** without an exchange each GPU sees only its local negatives. The paper passes text chunks between devices and sums the partial losses, which is the chunked sum in the example.
- **Padding is part of the model:** text was trained padded to a fixed length, and the embedding is read from the last position. Dynamic padding changes the result, so pass `padding="max_length"`; SigLIP 2 uses 64 tokens of lowercased text.
- **SigLIP 2 needs its own tokenizer:** the fixed-resolution models keep SigLIP's architecture (the NaFlex variants do not), but weights and vocabulary both changed. New weights with the old tokenizer run and return meaningless text embeddings. A projector trained on the old features must be retrained too.
- **Bigger batches stop paying:** in the paper SigLIP peaks at a batch size of 32k, softmax needs 98k, and 307k hurts both.
- **Sum the loss in FP32:** at a batch size of 16,384 the raw sum is about 176,000 even with the good bias, above the FP16 maximum of 65,504.

**See:** [CLIP Dual-Encoder Contrastive Pretraining](#clip-dual-encoder-contrastive-pretraining) · [Collective Communication Primitives](../05_llm_systems/distributed_training.md#collective-communication-primitives) · [Vision-Language Connectors and Projector Designs](vlm_architectures.md#vision-language-connectors-and-projector-designs) · **Learn more:** [SigLIP](https://arxiv.org/abs/2303.15343) · [SigLIP 2](https://arxiv.org/abs/2502.14786)

---

### Zero-Shot Classification, Prompt Ensembling, and Modality Gap

**What:** A dual encoder becomes a classifier by embedding one prompt per class and choosing the class nearest to the image. Prompt ensembling averages several prompts per class. The modality gap is the offset between the image and text clusters, which keeps even correct cross-modal cosines low.

**Why/When:** Classification, tagging and filtering without labeled images. The gap explains why raw CLIP cosines cannot be read as confidence or mixed with image-image scores.

**Key eq:** Image feature $x$, class weight $w_c$ from $M$ unit-norm prompt features $y_{c,m}$, log-scale $t$, and the gap $\Delta$ as a difference of mean features:

$$
w_c = \frac{\sum_{m=1}^{M} y_{c,m}}{\Vert \sum_{m=1}^{M} y_{c,m} \Vert}, \qquad P(c \mid x) = \mathrm{softmax}_c\left( e^{t} x^{\top} w_c \right), \qquad \Delta = \mathbb{E}[x] - \mathbb{E}[y]
$$

**Example:**

```python
import torch, torch.nn.functional as F
raw = torch.tensor([[[10., 0.], [0., 1.]], [[.9, .4], [.9, .5]]])       # [class, prompt, dim]
x = F.normalize(torch.tensor([.7, .71]), dim=0)                         # one image of class 0
good = F.normalize(F.normalize(raw, dim=-1).mean(1), dim=-1)
bad = F.normalize(raw.mean(1), dim=-1)                                  # longest prompt dominates
print((good @ x).argmax().item(), (bad @ x).argmax().item())  # 0 1
print([round(v, 3) for v in (100 * torch.tensor([0.25, 0.22])).softmax(0).tolist()])  # [0.953, 0.047]
img = F.normalize(torch.tensor([[1., .4, .2], [1., -.4, .2]]), dim=1)   # image cluster
txt = F.normalize(torch.tensor([[.2, .4, 1.], [.2, -.4, 1.]]), dim=1)   # matching texts
print(round((img.mean(0) - txt.mean(0)).norm().item(), 2))  # 1.03
print([round(v.item(), 2) for v in (*(txt[0] @ img.T), txt[0] @ txt[1])])  # [0.47, 0.2, 0.73]
```

**Gotchas & Edge Cases:**

- **Normalize, average, normalize again:** averaging raw prompt features lets the longest vector decide, which flips the class in the example. Skipping the second normalization shrinks the logits of classes whose prompts disagree.
- **Correct CLIP matches score around 0.2 to 0.3:** a cosine of 0.25 is an angle of 75.5 degrees, so a rule such as "above 0.5 means match" rejects everything. LAION-5B set its cutoff for English pairs at only 0.28. Pick thresholds per checkpoint and per domain.
- **Softmax confidence is about the label set:** at scale 100, cosines of 0.25 and 0.22 become 0.953 and 0.047. Adding a class changes every probability, and some class always wins even if none fits.
- **Bare class names are ambiguous:** ImageNet contains both construction cranes and cranes that fly. Use a template such as `A photo of a {label}.` plus a domain hint such as `a type of pet`.
- **Ensemble embeddings, not probabilities:** averaged text features cost one dot product per class at inference, whatever the number of prompts. CLIP's 80 ImageNet prompts gained 3.5% over the single default prompt.
- **Prompt selection is model selection:** the CLIP authors state that they repeatedly queried full validation sets during development. Choose prompts on a held-out split, or the result is not zero-shot.
- **Do not mix modalities in one index:** in the example a text query scores 0.73 with an unrelated text and 0.47 with its own image. Search each modality separately, or normalize scores per modality before merging.
- **Closing the gap is not free accuracy:** in the paper, widening it moved CIFAR-10 accuracy from 0.9013 to 0.9081, while narrowing it moved EuroSAT from 0.5410 to 0.5645. Treat the shift as a hyperparameter to tune on validation data.
- **Training does not remove the gap:** random encoders already map each modality to its own narrow cone. In the paper a gap of 1.19 at initialization became 1.30 after training, and a model started with almost no gap still ended at 0.75. A gap alone is not evidence of a broken model.
- **Some domains fail outright:** the CLIP paper reports weak results on satellite scenes (EuroSAT), tumor patches (PatchCamelyon) and counting. Compare against a linear probe on a few labeled images before relying on zero-shot labels.

**See:** [CLIP Dual-Encoder Contrastive Pretraining](#clip-dual-encoder-contrastive-pretraining) · [Dot Product and Cosine Similarity](../00_math/linear_algebra.md#dot-product-and-cosine-similarity) · [Open-Vocabulary Detection and Detection Metrics](../12_computer_vision/detection.md#open-vocabulary-detection-and-detection-metrics) · **Learn more:** [Mind the Gap](https://arxiv.org/abs/2203.02053) · [CLIP](https://arxiv.org/abs/2103.00020) · [LAION-5B](https://arxiv.org/abs/2210.08402)

---

### Image-Text Retrieval, Hard Negatives, and Compositional Limits

**What:** A dual encoder retrieves by embedding images and captions separately and ranking by cosine. Random in-batch negatives usually mention different objects, so training rarely rewards word order or attribute binding. Hard negatives, such as the same words reordered, expose that gap and partly repair it.

**Why/When:** Image search, caption matching and first-stage retrieval before a reranker. It matters whenever candidates share the same objects, as in "red cube on a blue ball" against "blue cube on a red ball".

**Key eq:** Winoground scores two captions $C_0, C_1$ made of the same words against their images $I_0, I_1$ with a similarity $f$. The group score requires both lines:

$$
\mathrm{text}: \quad f(C_0, I_0) \gt f(C_1, I_0) \quad \land \quad f(C_1, I_1) \gt f(C_0, I_1)
$$

$$
\mathrm{image}: \quad f(C_0, I_0) \gt f(C_0, I_1) \quad \land \quad f(C_1, I_1) \gt f(C_1, I_0)
$$

**Example:**

```python
from itertools import permutations
def winoground(s):                                 # s[c][i]: score of caption c with image i
    text = s[0][0] > s[1][0] and s[1][1] > s[0][1]
    image = s[0][0] > s[0][1] and s[1][1] > s[1][0]
    return text, image, text and image
runs = [winoground([p[:2], p[2:]]) for p in permutations(range(4))]     # random scorer, no ties
print(len(runs), [sum(r[k] for r in runs) for k in range(3)])  # 24 [6, 6, 4]
vocab = ["horse", "eating", "grass"]
bag = lambda text: [text.split().count(w) for w in vocab]               # order-blind text encoder
print(bag("horse eating grass") == bag("grass eating horse"))  # True
print(winoground([[.31, .24], [.31, .24]]))  # (False, False, False)
```

**Gotchas & Edge Cases:**

- **Good Recall@K does not prove understanding:** the ARO authors shuffled every word in every caption, and models still kept most of their score: on Flickr30k, X-VLM's text Recall@1 fell from 0.967 to 0.869 and CLIP's from 0.784 to 0.587. Add a test whose candidates contain the same words.
- **Chance is not 50% on Winoground:** of the 24 possible orderings, 6 pass the text test, 6 the image test and 4 both, so chance is 25%, 25% and 16.67%. Humans reach 85.5% on the group score.
- **Ties must count as wrong:** an order-blind text encoder gives both captions the same score. `argmax` then returns the first index, which scores 100% whenever the correct caption is listed first. Compare strictly or shuffle the options.
- **Shuffled captions can be solved without the image:** "grass the eating horse is" is ungrammatical, so a language model alone rejects it. Report a text-only plausibility baseline next to the result.
- **NegCLIP's loss is not square:** with one generated negative caption per image the similarity matrix is $N \times 2N$. Score images against all $2N$ captions, and skip the text-to-image loss for the negatives, because they have no matching image.
- **Some swaps stay true:** "a dog next to a cat" and "a cat next to a dog" describe the same photo. Filter symmetric relations, or the loss pushes away a correct caption.
- **Generated negatives leave fingerprints:** odd phrasing lets the text encoder spot a negative without the image. Validate on a benchmark built with a different method, and check that zero-shot accuracy has not dropped.
- **One gold caption is an annotation shortcut:** other captions in the pool often fit the image too, so Recall@1 counts valid matches as errors. Report both directions and larger values of K.
- **Negation reads as a mention:** "a street without cars" still contains "cars", so car photos can rank high. Handle exclusions with a separate query or a filter.
- **Rerank when relations matter:** each caption is compressed to one vector before it meets an image. A cross-encoder or VLM over the top candidates can check relations, at one forward pass per candidate.

**See:** [Ranking and Retrieval Metrics](../09_evaluation/gen_retrieval_metrics.md#ranking-and-retrieval-metrics) · [Cross-Encoder Reranking and Query Rewriting](../10_agentic_ai/rag.md#cross-encoder-reranking-and-query-rewriting) · [Spatial Reasoning and Compositional Vision Blind Spots](vlm_tasks_eval.md#spatial-reasoning-and-compositional-vision-blind-spots) · **Learn more:** [Winoground](https://arxiv.org/abs/2204.03162) · [ARO and NegCLIP](https://arxiv.org/abs/2210.01936)

---

### Web-Scale Caption Data Curation and Scaling Laws

**What:** Web-scale training sets start as billions of noisy alt-text pairs. Text rules, image checks, deduplication and a score from an existing CLIP model cut them down. Zero-shot error then falls as a power law in training compute, with an exponent that depends on the data and the task.

**Why/When:** Deciding how strictly to filter, how many samples to train on and how large a model to use, for CLIP-style encoders or a VLM's caption corpus.

**Key eq:** Error $E$ at compute $C$ (cost per sample times samples seen) with fitted constants $\beta_{\mathrm{fit}}$ and $\alpha_{\mathrm{fit}} \lt 0$; a CLIP filter with image encoder $f$, text encoder $g$ and cutoff $\kappa$:

$$
E(C) = \beta_{\mathrm{fit}} C^{\alpha_{\mathrm{fit}}}, \qquad \frac{E(kC)}{E(C)} = k^{\alpha_{\mathrm{fit}}}, \qquad \mathrm{keep}(I, c) = \mathbf{1}\left[ \cos(f(I), g(c)) \ge \kappa \right]
$$

**Example:**

```python
rows = [("dog on a beach", "h1", .31), ("IMG_2031.jpg", "h2", .12), ("sale", "h3", .30),
        ("dog on a beach", "h1", .31), ("chart of rainfall by month", "h4", .26)]
def curate(rows, cut):                             # 3+ words as in ALIGN, CLIP score, unique hash
    return {h: c for c, h, s in rows if len(c.split()) >= 3 and s >= cut}
print(len(curate(rows, .28)), len(curate(rows, .25)))  # 1 2
slopes = [-0.11, -0.16]                            # zero-shot ImageNet: LAION-trained, OpenAI
left_after_10x = [round(10 ** a, 3) for a in slopes]
compute_to_halve = [round(2 ** (-1 / a)) for a in slopes]
print(left_after_10x, compute_to_halve)  # [0.776, 0.692] [545, 76]
print(round(12.8 / 1.4, 1))  # 9.1
```

**Gotchas & Edge Cases:**

- **A cutoff belongs to its scoring model:** LAION-5B kept English pairs above 0.28 under CLIP ViT-B/32 and other languages above 0.26 under a multilingual CLIP. The same number under another checkpoint keeps a different share of the pool. Filter by retained fraction and check downstream accuracy.
- **Stricter is not always better:** at DataComp's small scale, keeping the top 30% by CLIP score gave 0.051 ImageNet accuracy, and also requiring an image-based filter gave only 0.039. At the large scale the stricter set won, 0.631 against 0.578.
- **Samples seen is not dataset size:** DataComp-1B keeps 1.4B of 12.8B pairs but still trains on 12.8B samples, so each pair repeats about 9.1 times. Report both numbers.
- **Exponents do not transfer:** on ImageNet the fitted exponent is $-0.11$ for LAION-trained models and $-0.16$ for OpenAI's. On COCO retrieval the order reverses, $-0.08$ against $-0.05$. The training data decides which task scales.
- **Small exponents are expensive:** at $-0.11$, halving the error takes 545 times the compute, and at $-0.16$ it takes 76 times. Extrapolating that far is unsafe, because unique data or samples seen can become the bottleneck first.
- **CLIP filters inherit CLIP's blind spots:** pairs the scorer cannot judge, such as rare languages or fine relations, get low scores and disappear. The Data Filtering Networks paper also shows that the more accurate model is not always the better filter.
- **Rendered text games the score:** a picture of the word "dog" matches the caption "dog". Detect text regions or cap their share, otherwise the encoder learns to read instead of see.
- **Link lists rot:** LAION ships URLs and metadata, not images, so a later download gives a smaller and different dataset. Store content hashes and the download success rate, because the image behind a URL can also be swapped.
- **Exact hashes miss near-duplicates:** resized or recompressed copies of evaluation images survive. Search with perceptual hashes or embeddings against every test set you plan to report.
- **Safety filtering is your job:** LAION-5B was taken offline in December 2023 after Stanford researchers found links to suspected child sexual abuse material, and a cleaned Re-LAION-5B followed in August 2024. Start from cleaned releases and scan again after download.

**See:** [Neural Scaling Laws and Chinchilla](../04_llm_training/pretraining_scaling.md#neural-scaling-laws-and-chinchilla) · [Benchmark Contamination and Data Leakage](../09_evaluation/eval_design.md#benchmark-contamination-and-data-leakage) · [CLIP Dual-Encoder Contrastive Pretraining](#clip-dual-encoder-contrastive-pretraining) · **Learn more:** [DataComp](https://arxiv.org/abs/2304.14108) · [Reproducible scaling laws](https://arxiv.org/abs/2212.07143) · [LAION-5B](https://arxiv.org/abs/2210.08402) · [Re-LAION-5B](https://laion.ai/blog/relaion-5b/) · [Data Filtering Networks](https://arxiv.org/abs/2309.17425) · [ALIGN](https://arxiv.org/abs/2102.05918)
