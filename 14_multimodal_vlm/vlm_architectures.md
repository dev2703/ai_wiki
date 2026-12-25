# VLM Architectures and Training
> Scope: connectors between vision encoder and language model, high-resolution and native-resolution inputs, cross-attention vs early fusion, video tokens and time positions, unified understanding and generation, training stages and data mixing · **Related:** [contrastive_vl.md](contrastive_vl.md) · [vlm_tasks_eval.md](vlm_tasks_eval.md) · [vision_transformers.md](../12_computer_vision/vision_transformers.md) · [attention.md](../03_transformers/attention.md) · **Source:** primary papers linked in each card

### Vision-Language Connectors and Projector Designs

**What:** A connector turns vision-encoder features into vectors that a language model can read as tokens. An MLP keeps one token per patch, pixel shuffle first merges neighboring patches, and query-based resamplers such as the Q-Former compress any input to a fixed number of tokens.

**Why/When:** Every VLM assembled from a pretrained encoder and a pretrained LLM needs one. The choice fixes the number of visual tokens, which drives prefill cost and how much fine detail survives.

**Key eq:** Patch features $V \in \mathbb{R}^{N_v \times d_v}$ on an $h \times w$ grid, LLM width $d$, merge factor $r$, $M$ learned queries $Q$. From left to right: MLP, pixel shuffle, resampler:

$$
\mathrm{GELU}(V W_1) W_2 \in \mathbb{R}^{N_v \times d}, \qquad \mathbb{R}^{h \times w \times d_v} \to \mathbb{R}^{\frac{h}{r} \times \frac{w}{r} \times r^2 d_v}, \qquad \mathrm{CrossAttn}(Q, V) \in \mathbb{R}^{M \times d}
$$

**Example:**

```python
import torch
from torch import nn
v = torch.zeros(1, 576, 1024)                      # LLaVA-1.5: 24 x 24 CLIP patches at 336 px
mlp = nn.Sequential(nn.Linear(1024, 4096), nn.GELU(), nn.Linear(4096, 4096))
print(tuple(mlp(v).shape), sum(p.numel() for p in mlp.parameters()))  # (1, 576, 4096) 20979712
def shuffle(x, r=2):                               # [B, H, W, C] -> [B, H/r, W/r, r*r*C]
    B, H, W, C = x.shape
    x = x.reshape(B, H // r, r, W // r, r, C).transpose(2, 3)
    return x.reshape(B, H // r, W // r, r * r * C)
ids = torch.arange(16).reshape(1, 4, 4, 1)         # patch ids on a 4 x 4 grid
print(shuffle(ids)[0, 0, 0].tolist(), ids.reshape(1, 4, 4)[0, 0].tolist())  # [0, 1, 4, 5] [0, 1, 2, 3]
print(tuple(shuffle(torch.zeros(1, 32, 32, 3200)).shape))  # (1, 16, 16, 12800)
```

**Gotchas & Edge Cases:**

- **A plain reshape is not pixel shuffle:** reshaping to groups of four merges patches 0, 1, 2, 3 of one row, while a real 2 × 2 merge groups 0, 1, 4, 5. Both run and both train, but the first discards vertical neighborhoods. In PyTorch the matching op is `nn.PixelUnshuffle`, with a different channel order; `nn.PixelShuffle` does the opposite and quadruples the token count.
- **Remove the class token before grid operations:** a 24 × 24 grid with a class token has 577 vectors. Reshaping fails, or every patch shifts by one if a token is dropped from the wrong end.
- **The last encoder layer is often the wrong one:** LLaVA reads CLIP patch features from the layer before the last, which scored 0.96 points higher in its ScienceQA ablation, and BLIP-2 removes the final ViT layer.
- **Check the scale of projected features:** a fresh MLP can emit vectors far larger than the LLM's text embeddings and dominate attention early on. Compare RMS values; InternVL puts a LayerNorm in front of its MLP.
- **Compression hurts dense images first:** a few dozen tokens can describe a photo but lose most of a document page. Idefics2 saw no gain above 64 pooled tokens, while MM1 ranked token count and resolution among the most important choices. Test on your own OCR data.
- **Query tokens have no fixed location:** resampler outputs are learned slots rather than grid cells, which makes boxes and points harder to predict. Add 2D position embeddings to the keys, or keep patch tokens for grounding.
- **A Q-Former needs its own pretraining:** BLIP-2 first trains it with contrastive, matching and captioning losses against a frozen image encoder and only then connects the LLM. A random Q-Former in a projector-style recipe skips that step.
- **Visual tokens are the serving bill:** at 576 tokens each, ten images use 5,760 tokens of context and KV cache before any text.
- **The projector belongs to one encoder:** another checkpoint, layer or resolution with the same width loads without errors and yields noise. Retrain the projector after any change.
- **Odd grids break merging:** a SigLIP encoder with 14 px patches at 384 px gives 27 × 27 = 729 tokens, which a factor of 2 does not divide. For video frames LLaVA-OneVision interpolates this grid to 14 × 14 = 196 tokens.

**See:** [Cross-Attention](../03_transformers/attention.md#cross-attention) · [Patch Embeddings and Standard ViT Architecture](../12_computer_vision/vision_transformers.md#patch-embeddings-and-standard-vit-architecture) · [KV Cache Mechanics and Memory Sizing](../05_llm_systems/inference_serving.md#kv-cache-mechanics-and-memory-sizing) · **Learn more:** [LLaVA-1.5](https://arxiv.org/abs/2310.03744) · [BLIP-2](https://arxiv.org/abs/2301.12597) · [LLaVA](https://arxiv.org/abs/2304.08485) · [Idefics2](https://arxiv.org/abs/2405.02246) · [MM1](https://arxiv.org/abs/2403.09611) · [InternVL 1.5](https://arxiv.org/abs/2404.16821) · [LLaVA-OneVision](https://arxiv.org/abs/2408.03326)

---

### High-Resolution Tiling, AnyRes, and Native-Resolution VLMs

**What:** A fixed low-resolution input erases small text and objects. Tiling (AnyRes, dynamic tiling) resizes the image to the best-fitting grid of encoder-sized tiles and adds a small overview image. Native-resolution encoders accept any size instead, so the token count follows the pixel count.

**Why/When:** Documents, charts, screenshots and small objects. This is the main setting that trades visual detail for tokens and latency.

**Key eq:** Tile side $S$, patch size $P$, merge factor $r$, a grid of $a \times b$ tiles, and image sides $H', W'$ after rounding to multiples of $Pr$. The overview term is InternVL's rule, which skips the overview for a single tile; LLaVA's AnyRes always adds it:

$$
N_{\mathrm{tiled}} = \left( \frac{S}{P r} \right)^2 \left( ab + \mathbf{1}[ ab \gt 1 ] \right), \qquad N_{\mathrm{native}} = \frac{H'}{P r} \cdot \frac{W'}{P r}
$$

**Example:**

```python
S, MAX = 448, 12                                   # InternVL 1.5: 448 px tiles, at most 12
grids = sorted(((a, b) for a in range(1, MAX + 1) for b in range(1, MAX + 1) if a * b <= MAX),
               key=lambda g: g[0] * g[1])          # (columns, rows)
def best(w, h):                                    # closest aspect ratio, ties by input area
    pick, gap = (1, 1), float("inf")
    for a, b in grids:
        d = abs(w / h - a / b)
        if d < gap or (d == gap and w * h > 0.5 * S * S * a * b): pick, gap = (a, b), d
    return pick
tokens = lambda g: 256 * (g[0] * g[1] + (g[0] * g[1] > 1))              # plus one overview tile
print(len(grids), best(800, 1300), tokens(best(800, 1300)), tokens((3, 4)))  # 35 (2, 3) 1792 3328
print(best(1920, 1080), tokens(best(1920, 1080)), round(1920 / 28) * round(1080 / 28))  # (4, 2) 2304 2691
```

**Gotchas & Edge Cases:**

- **Tokens grow with tiles:** each 448 px tile costs 256 tokens in InternVL 1.5, so 12 tiles plus the overview take 3,328 and 40 tiles take 10,496. Cap the grid by context budget, not by image size.
- **Tiling schemes resize differently:** InternVL fills its grid, so a 1920 × 1080 screenshot becomes a 4 × 2 grid of 1792 × 896 pixels, which stretches width against height by 12.5%. LLaVA's AnyRes keeps the aspect ratio, picks the grid that preserves the most pixels and pads the rest. Map coordinates back with separate x and y factors in the first case, and by removing the padding offset and then dividing by the one shared scale in the second.
- **Size changes the grid, not only shape:** equal ratios tie, and InternVL's code takes the larger grid when the image covers more than half its area. A square image gets 1 tile at 448 px and 9 tiles at 2000 px.
- **Keep the overview tile:** crops alone lose the global layout, and an object on a tile border appears only in pieces.
- **Tell the model where rows end:** flattening a grid into a sequence hides its width. LLaVA-1.5-HD adds a special token after each row of features, and training and inference code must insert it identically.
- **Upscaling small images helps only up to a point:** in Qwen2-VL's tests a moderately higher minimum size improved InfoVQA, HallusionBench and OCRBench, but a too high one sharply reduced OCRBench. A blow-up to 9 tiles plus overview also costs ten times the tokens of a single tile. Tune the minimum on validation data.
- **Native resolution needs both limits:** Qwen2-VL's experiments bound images between 100 and 16,384 tokens with `min_pixels` and `max_pixels`. Without a cap one large photo can exhaust memory, and without a floor a tiny image gets almost no tokens.
- **Rounding moves coordinates:** with 28 px units a height of 1080 becomes 1092, so boxes drawn on the original are off by up to 12 px at the bottom edge. Rescale by the actual resized size.
- **Training and test grids can differ:** InternVL 1.5 trains with up to 12 tiles and tests with up to 40. State the tile limit with every score, and pick it per task on validation data.
- **Token counts vary inside a batch:** memory follows the largest image, not the average. Group samples by token count or pack them as in NaViT, with masks that keep images apart.

**See:** [Dynamic Resolution, NaViT, and Register Tokens](../12_computer_vision/vision_transformers.md#dynamic-resolution-navit-and-register-tokens) · [2D Positional Embeddings, Interpolation, and 2D RoPE](../12_computer_vision/vision_transformers.md#2d-positional-embeddings-interpolation-and-2d-rope) · [Document OCR, Charts, and Structured Visual Parsing](vlm_tasks_eval.md#document-ocr-charts-and-structured-visual-parsing) · **Learn more:** [InternVL 1.5](https://arxiv.org/abs/2404.16821) · [Qwen2-VL](https://arxiv.org/abs/2409.12191) · [LLaVA-OneVision](https://arxiv.org/abs/2408.03326) · [LLaVA-1.5](https://arxiv.org/abs/2310.03744)

---

### Cross-Attention vs Decoder-Only Early Fusion VLMs

**What:** There are two main ways to give an image to a language model. Cross-attention VLMs keep text in the main sequence and read visual features through added layers. Decoder-only VLMs place visual tokens inside the sequence, so ordinary self-attention handles both.

**Why/When:** The choice decides how much context images use, which weights must be trained and how the KV cache behaves. Flamingo adds layers; LLaVA, Qwen2-VL and InternVL place tokens in the sequence.

**Key eq:** Attention pairs per layer for $N_t$ text and $N_v$ visual tokens (before causal and per-image masking), and Flamingo's gated layer with text states $h$, visual tokens $X$ and gate $\alpha_{\mathrm{xattn}}$ initialized to 0:

$$
A_{\mathrm{cross}} = N_t^2 + N_t N_v, \qquad A_{\mathrm{concat}} = (N_t + N_v)^2, \qquad h \leftarrow h + \tanh(\alpha_{\mathrm{xattn}}) \mathrm{CrossAttn}(h, X)
$$

**Example:**

```python
import torch
IMG = -1                                           # image marker inside the text stream
ids = torch.tensor([5, IMG, 7, 8, IMG, 9])
seen = (ids == IMG).cumsum(0)                      # images seen so far, per text position
allow = seen[:, None] == torch.arange(1, 3)        # [text, image]: only the latest image
print(seen.tolist())  # [0, 1, 1, 1, 2, 2]
print(allow.T.int().tolist())  # [[0, 1, 1, 1, 0, 0], [0, 0, 0, 0, 1, 1]]
attn = torch.zeros(6, 2).masked_fill(~allow, float("-inf")).softmax(-1)
print(attn[0].tolist())  # [nan, nan]
print(attn.masked_fill(~allow.any(-1, keepdim=True), 0.)[0].tolist())  # [0.0, 0.0]
Nt, Nv = 500, 10 * 576                             # ten images at 576 tokens each
print(Nt * Nt + Nt * Nv, (Nt + Nv) ** 2)  # 3130000 39187600
```

**Gotchas & Edge Cases:**

- **"Early fusion" has two meanings:** in Chameleon it means training on mixed image and text tokens from the start. Others use it for any model that concatenates projected patches, which Idefics2 calls fully autoregressive. Compare encoders and vocabularies, not labels.
- **The winner depends on freezing:** in Idefics2's ablation cross-attention scored 66.7 against 60.3 with frozen backbones, but the fully autoregressive design won 69.5 to 67.3 once LoRA adapted them. Quote the condition with the number.
- **Flamingo text sees one image directly:** each text token cross-attends only to the latest preceding image. Earlier images reach it through text self-attention, so multi-image comparison relies on that indirect path.
- **Text before the first image has no keys:** a fully masked row is NaN in a plain softmax, as in the example, but zeros in PyTorch 2.10's `scaled_dot_product_attention` on CPU. Zero that output yourself or add a learned empty-image token, so the result does not depend on the kernel.
- **Do not remove the zero gate:** at initialization the added layer is an identity, so the frozen LM still works. Without it Flamingo reports a 4.2% lower overall score and unstable training.
- **Added layers cost training time:** inserting cross-attention at every fourth block instead of every block sped up Flamingo's training by 66% and lowered the overall score by 1.9%.
- **In-sequence images consume context:** ten images at 576 tokens use 5,760 positions, and every layer keeps their keys and values for the whole generation. In the example concatenation needs 12.5 times as many attention pairs.
- **Placeholder and feature counts must agree:** processors expand one image marker into hundreds of repeated IDs. If the encoder returns a different number, the copy fails or shifts every later feature. Assert equality per image.
- **Prefix caches must hash the image:** all images expand to the same placeholder IDs, so a cache keyed only on token IDs can serve another request's image. vLLM adds a hash of the multimodal input to the block key.
- **Question position changes what patches know:** under a causal mask, patches placed before the question are processed without it. Putting the question first makes them question-aware but prevents reuse of the image prefix across questions.

**See:** [Cross-Attention](../03_transformers/attention.md#cross-attention) · [Prefix Caching and RadixAttention](../05_llm_systems/inference_serving.md#prefix-caching-and-radixattention) · [Unified Multimodal Understanding and Generation](#unified-multimodal-understanding-and-generation) · **Learn more:** [Flamingo](https://arxiv.org/abs/2204.14198) · [Idefics2](https://arxiv.org/abs/2405.02246) · [vLLM prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching.html) · [Chameleon](https://arxiv.org/abs/2405.09818)

---

### Video Tokenization, Frame Sampling, and Temporal Encoding

**What:** A video VLM samples frames, encodes them, merges tokens to fit a budget and gives each token a time position. Frame rate, tokens per frame and clip length all draw on the same context window, so raising one lowers another.

**Why/When:** Clip question answering, event localization, long-video summaries and robot observation histories.

**Key eq:** Clip of $L$ seconds at $f$ frames per second, $k$ frames merged per time step, frame size $H \times W$, merged patch side $M$, token budget $B$. M-RoPE gives each token positions $(p_t, p_h, p_w)$ and resumes text after the largest one so far:

$$
N_{\mathrm{vis}} = \frac{L f}{k} \cdot \frac{H}{M} \cdot \frac{W}{M} \le B, \qquad p_{\mathrm{text}} = 1 + \max(p_t, p_h, p_w)
$$

**Example:**

```python
import torch
def mrope(before, T, H, W, after):                 # ids [3, L] for (time, height, width)
    text = torch.arange(before).repeat(3, 1)
    axes = torch.meshgrid(torch.arange(T), torch.arange(H), torch.arange(W), indexing="ij")
    vid = torch.stack(axes).flatten(1) + before
    return torch.cat([text, vid, torch.arange(after).repeat(3, 1) + vid.max() + 1], 1)
ids = mrope(3, 2, 2, 4, 2)                         # 3 text, 2 x 2 x 4 video, 2 text tokens
print(ids[:, [3, 18, 19]].T.tolist())  # [[3, 3, 3], [4, 4, 6], [7, 7, 7]]
next_pos = ids.max().item() + 1
print(ids.shape[1], next_pos, next_pos - ids.shape[1])  # 21 9 -12
steps = 600 * 2 // 2                               # 10 minutes, 2 fps, 2 frames per time step
print(steps, 16384 // steps, (448 // 28) ** 2)  # 600 27 256
```

**Gotchas & Edge Cases:**

- **A fixed frame count hides speed:** 32 frames cover a 10 second clip at 3.2 fps, but a one hour video at one frame per 112.5 seconds. Pass timestamps, or questions about duration and speed cannot be answered.
- **Short events fall between samples:** at 1 fps an event lasting 0.3 seconds is missed 70% of the time. Sample densely around candidate moments instead of everywhere.
- **Long clips leave little per frame:** ten minutes at 2 fps is 600 merged steps, so a budget of 16,384 leaves 27 tokens per step, while a 448 px frame pair needs 256. Small text in such a video is unreadable.
- **Merged time steps need an even frame count:** Qwen2-VL merges two frames per step and feeds a still image as two identical frames. Its preprocessing rounds the frame count to a multiple of 2; custom loaders must do the same.
- **The next text position is not the token count:** the example has 21 tokens, but the next position is 9. Decoding must add the stored offset, here $-12$, to the cache length. Using the length alone shifts every generated token.
- **A frame index is not seconds:** Qwen2-VL raises the time position by 1 per step, so one clip sampled at 1 and 2 fps gets different positions. Write timestamps as text, or scale the positions by real time.
- **Learned time tables do not extrapolate:** Flamingo trained on 8 frames at 1 fps and linearly interpolated its temporal embeddings to read 30 frames at 3 fps. Indexing past the table fails or reuses wrong entries.
- **Per-frame encoders do not see motion:** LLaVA-OneVision encodes up to 32 frames separately at 196 tokens each, 6,272 in total, so the language model has to infer motion by comparing frames.
- **Variable frame rates break index math:** phone and screen recordings have uneven frame spacing. Select frames by presentation timestamp, not by index divided by the nominal rate.
- **Many video questions need one frame:** add a middle-frame run and a shuffled-frame run. If scores barely move, the benchmark is not testing time.

**See:** [Rotary Position Embedding](../03_transformers/embeddings_positional.md#rotary-position-embedding) · [2D Positional Embeddings, Interpolation, and 2D RoPE](../12_computer_vision/vision_transformers.md#2d-positional-embeddings-interpolation-and-2d-rope) · [High-Resolution Tiling, AnyRes, and Native-Resolution VLMs](#high-resolution-tiling-anyres-and-native-resolution-vlms) · [World Models](../16_world_models/README.md) · **Learn more:** [Qwen2-VL](https://arxiv.org/abs/2409.12191) · [LLaVA-OneVision](https://arxiv.org/abs/2408.03326) · [Flamingo](https://arxiv.org/abs/2204.14198)

---

### Unified Multimodal Understanding and Generation

**What:** A unified model both reads and produces images. Discrete designs such as Chameleon turn images into codebook tokens and train one softmax over text and image codes. Hybrid designs such as Transfusion keep text autoregressive and denoise continuous image latents with the same transformer.

**Why/When:** Interleaved image-text generation, instruction-based editing and assistants that answer with pictures. VQ codes, diffusion and flow matching have their own cards, linked below.

**Key eq:** Transfusion adds a diffusion loss with weight $\lambda_{\mathrm{img}}$ (5 in the paper). Position $i$ may attend to $j$ when $j$ is not later, or when both are patches of one image, with image index $m = 0$ for text:

$$
\mathcal L = \mathcal L_{\mathrm{LM}} + \lambda_{\mathrm{img}} \mathcal L_{\mathrm{DDPM}}, \qquad \mathrm{allow}(i, j) = (j \le i) \lor (m_i = m_j \gt 0)
$$

**Example:**

```python
import math, torch
img = torch.tensor([0, 0, 1, 1, 1, 0, 2, 2])       # 0 = text, k = patch of image k
allow = torch.ones(8, 8, dtype=torch.bool).tril() | ((img[:, None] == img) & (img > 0))
print(allow[1].int().tolist())  # [1, 1, 0, 0, 0, 0, 0, 0]
print(allow[2].int().tolist())  # [1, 1, 1, 1, 1, 0, 0, 0]
print(allow[5].int().tolist())  # [1, 1, 1, 1, 1, 1, 0, 0]
bits = 1024 * int(math.log2(8192))                 # Chameleon: 1024 codes for a 512 px image
print(bits, round(512 * 512 * 24 / bits))  # 13312 473
image_share = 1024 / (1024 + 30)                   # one image next to a 30-token caption
print(round(image_share, 3))  # 0.972
```

**Gotchas & Edge Cases:**

- **The tokenizer sets the quality ceiling:** 1,024 codes from a codebook of 8,192 carry 13,312 bits for a 512 × 512 image, 473 times less than raw pixels. Chameleon names text-heavy images as a core weakness, which caps its OCR. Inspect reconstructions before training anything.
- **Images dominate a token-averaged loss:** one Chameleon image next to a 30-token caption is 97.2% of the tokens. Normalize the loss per modality, or the text side is hardly trained.
- **Mixed modalities destabilize a shared softmax:** Chameleon traced late divergence to slowly growing norms, as text and image logits compete, and relied on QK-Norm with dropout or reordered norms. Runs without image generation did not diverge.
- **Attention is bidirectional only inside one image:** this mask improved FID from 61.3 to 20.3 in Transfusion's linear-patch variant. A wrong image boundary leaks future text, so print a few rows as in the example.
- **Overwrite during denoising, do not append:** every denoising step reprocesses the same image positions. Appending them to the KV cache leaves stale noisy patches in context. Cache only the finished image.
- **Noise hides what the caption describes:** when an image precedes its caption, a high noise level leaves nothing to read. Transfusion limits noise to half of the schedule in that case, which raised captioning CIDEr from 25.4 to 29.4 in its 0.76B model.
- **Enforce the image grammar:** after the begin-of-image token the model must emit exactly the expected number of codes. Mask text logits inside an image and image logits outside, or one stray token shifts the whole raster.
- **Each modality needs its own sampler:** greedy decoding suits short answers but tends to give flat, repetitive images. Keep separate temperature and top-k settings, and count classifier-free guidance as two passes per step.
- **One feature space serves two goals badly:** understanding favors semantic features, while reconstruction needs pixel detail. Re-check both directions after any encoder change, because gains in one often cost the other.
- **Preprocessing cuts content:** Chameleon center-crops images to 512 × 512 in pretraining and in its released inference code, so the edges of a wide page are lost. The paper pads prompt images only during fine-tuning.

**See:** [VQ-VAE and Discrete Codebook Collapse](../11_generative_models/autoencoders_vae.md#vq-vae-and-discrete-codebook-collapse) · [Forward Noising and DDPM Reverse Process](../11_generative_models/diffusion.md#forward-noising-and-ddpm-reverse-process) · [Conditional Flow Matching Objective](../11_generative_models/flow_matching.md#conditional-flow-matching-objective) · [Logit Soft-Capping and z-Loss](../03_transformers/prediction_heads.md#logit-soft-capping-and-z-loss) · **Learn more:** [Chameleon](https://arxiv.org/abs/2405.09818) · [Transfusion](https://arxiv.org/abs/2408.11039)

---

### VLM Training Stages and Multimodal Data Mixing

**What:** VLM training is staged. A new connector is first aligned with the pretrained parts, then the model sees large caption and interleaved corpora, then instruction data. Each stage fixes which modules train, their learning rates, the image resolution and the data mix.

**Why/When:** Building a VLM from parts or fine-tuning one. Many failures here are silent: wrong loss masks, wrong mixing ratios or a damaged language model.

**Key eq:** Loss mask $m_t = 1$ only on answer tokens, visual input $V$; dataset $k$ is sampled with weight $w_k$ and has $\bar n_k$ answer tokens per sample on average:

$$
\mathcal{L} = -\frac{\sum_t m_t \log p_{\theta}(y_t \mid y_{\lt t}, V)}{\sum_t m_t}, \qquad \mathrm{share}_k = \frac{w_k \bar n_k}{\sum_j w_j \bar n_j}
$$

**Example:**

```python
import torch, torch.nn.functional as F
answer = [21, 22, 2]                               # two tokens plus end-of-sequence
ids = torch.tensor([11, 12] + [0] * 4 + [13, 14] + answer)              # prompt, image slots, question
labels = ids.clone()
labels[:-len(answer)] = -100                       # no loss on prompt or image positions
logits = torch.zeros(len(ids), 32)
loss = lambda lab: F.cross_entropy(logits[:len(lab) - 1], lab[1:]).item()
print(int((labels[1:] != -100).sum()), round(loss(labels), 4))  # 3 3.4657
print(loss(labels[:8]))  # nan
n = torch.tensor([30., 400.])                      # answer tokens: caption vs document sample
w = torch.tensor([.5, .5])                         # equal sampling by example
print([round(v, 2) for v in (w * n / (w * n).sum()).tolist()])  # [0.07, 0.93]
```

**Gotchas & Edge Cases:**

- **Warm up a random projector alone:** early gradients through an untrained connector push noise into a pretrained LLM. LLaVA first trains only the projector on 595K caption pairs, then the projector and LLM on 158K instruction samples.
- **Stage order differs between recipes:** LLaVA and LLaVA-OneVision begin with the projector, InternVL 1.5 with the vision encoder plus MLP, and Qwen2-VL with the vision encoder, which it freezes again for instruction tuning. Copy a whole recipe, not one stage.
- **Truncation can remove the answer:** LLaVA's code cuts sequences after expanding image tokens, so a long visual prompt can leave no supervised token. The mean over zero targets is NaN, as in the example. Drop such samples and log how many.
- **Sampling ratios are not loss ratios:** equal sampling of 30-token captions and 400-token document answers puts 93% of the loss on documents. Define the mix in answer tokens, or weight the losses.
- **Use a smaller learning rate for the vision encoder:** LLaVA-OneVision sets it 5 times smaller than the LLM's. One global rate can overwrite pretrained visual features.
- **Full unfreezing can diverge:** Idefics2 could not stabilize its fully autoregressive model with all weights free, even at much lower learning rates. LoRA on the pretrained backbones fixed it.
- **Data types are not interchangeable:** in MM1's ablations captions mattered most for zero-shot results, while interleaved and text-only data mattered most for few-shot and text-only results. It settled on a 5:5:1 mix of captions, interleaved documents and text.
- **Short-answer data changes chat style:** training on one-word VQA labels yields one-word replies. LLaVA-1.5 appends "Answer the question using a single word or phrase." to such samples, which ties the style to the instruction.
- **Text-only batches leave the visual modules without gradients:** distributed training can then hang or fail on unused parameters. LLaVA attaches a blank image to text-only samples, so every step also runs the projector.
- **Mixed batches waste compute on padding:** one image sample pads every text sample beside it by hundreds of positions. LLaVA-1.5 draws each batch from a single modality and trains 25% faster with the same final result.

**See:** [SFT Objective and Completion-Only Masking](../04_llm_training/sft.md#sft-objective-and-completion-only-masking) · [Multi-Task SFT Data Mixing](../04_llm_training/sft.md#multi-task-sft-data-mixing) · [Catastrophic Forgetting and Alignment Tax](../04_llm_training/sft.md#catastrophic-forgetting-and-alignment-tax) · [LoRA Formulation and Scaling](../04_llm_training/peft.md#lora-formulation-and-scaling) · **Learn more:** [LLaVA](https://arxiv.org/abs/2304.08485) · [MM1](https://arxiv.org/abs/2403.09611) · [Idefics2](https://arxiv.org/abs/2405.02246) · [LLaVA-1.5](https://arxiv.org/abs/2310.03744) · [LLaVA-OneVision](https://arxiv.org/abs/2408.03326) · [InternVL 1.5](https://arxiv.org/abs/2404.16821) · [Qwen2-VL](https://arxiv.org/abs/2409.12191)
