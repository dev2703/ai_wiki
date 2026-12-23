# Vision Transformers
> Scope: patch embeddings and ViT, 2D positions and RoPE, windowed hierarchies, native resolution and registers, conv hybrids and attention pooling · **Related:** [cnns.md](cnns.md) · [detection.md](detection.md) · [self_supervised.md](self_supervised.md) · [attention.md](../03_transformers/attention.md)

### Patch Embeddings and Standard ViT Architecture

**What:** A Vision Transformer (ViT) cuts an image into non-overlapping patches, projects each to a token, adds position information and runs a standard Transformer encoder. A class token or pooled patch tokens feed the head.

**Why/When:** The default image encoder in CLIP, SigLIP, DINOv2, MAE and most vision-language models.

**Key eq:** Image $H \times W$, patch size $P$, channels $C$, width $D$, patch projection $E \in \mathbb{R}^{D \times P^2 C}$:

$$
N = \frac{H W}{P^2}, \qquad z_0 = [x_{\mathrm{cls}}; E x_1; \ldots; E x_N] + E_{\mathrm{pos}} \in \mathbb{R}^{(N+1) \times D}
$$

**Example:**

```python
import torch
import torch.nn.functional as F
from torchvision.models import vit_b_16
x, conv = torch.randn(1, 3, 224, 224), torch.nn.Conv2d(3, 768, 16, stride=16)
a = conv(x).flatten(2).transpose(1, 2)                      # [B, N, D]
b = F.linear(F.unfold(x, 16, stride=16).transpose(1, 2), conv.weight.flatten(1), conv.bias)
print(tuple(a.shape), torch.allclose(a, b, atol=1e-5))  # (1, 196, 768) True
m = vit_b_16(weights=None)
print(tuple(m.encoder.pos_embedding.shape))  # (1, 197, 768)
print(sum(p.numel() for p in m.parameters()))  # 86567656
```

**Gotchas & Edge Cases:**

- **Non-divisible sizes:** a $16 \times 16$ stride-16 conv silently drops the right and bottom remainder. A $230 \times 230$ input still gives 196 tokens. Resize or pad first.
- **Token count is quadratic in resolution:** $224 \to 448$ pixels gives 196 to 784 patches, and global attention cost grows about 16 times.
- **Flatten order:** `flatten(2).transpose(1, 2)` yields row-major patches with channel-first flattening inside each patch. A checkpoint that used channel-last patch pixels needs its projection weights permuted.
- **CLS offset:** dense heads must drop the class token (and any registers) before reshaping to `[B, D, H/P, W/P]`. An off-by-one shifts every feature.
- **Normalization stats differ:** ViT checkpoints use `0.5/0.5`, ImageNet mean and std, or CLIP statistics. The wrong one runs without error and loses accuracy.
- **Data appetite:** plain ViT trails ResNets on mid-sized data without strong augmentation or distillation. DeiT closes the gap on ImageNet-1k with a recipe and a distillation token.
- **Pre-norm and final norm:** ViT uses pre-norm blocks, so the final LayerNorm is required. Taking features before it gives badly scaled tokens.
- **Patch size is part of the checkpoint:** changing $P$ requires resampling the projection kernel, not only the position table, and naive bilinear resizing changes token magnitudes.

**See:** [Scaled Dot-Product Attention](../03_transformers/attention.md#scaled-dot-product-attention) · [Pre-Norm vs Post-Norm](../03_transformers/transformer_block.md#pre-norm-vs-post-norm) · [2D Positional Embeddings, Interpolation, and 2D RoPE](#2d-positional-embeddings-interpolation-and-2d-rope) · **Learn more:** [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929) · [DeiT](https://arxiv.org/abs/2012.12877)

---

### 2D Positional Embeddings, Interpolation, and 2D RoPE

**What:** Patch tokens need 2D positions. Learned absolute tables are resized as a 2D grid when resolution changes. 2D rotary embedding (RoPE) instead rotates query and key channels by row and column angles, so attention scores depend on relative offsets.

**Why/When:** Fine-tuning at higher resolution, dense prediction, and variable aspect ratios, where absolute tables generalize poorly.

**Key eq:** Axial 2D RoPE on patch $(r, c)$: half of the channel pairs rotate by $c \omega_t$, half by $r \omega_t$, with vision base 100 and head width $d_h$:

$$
\omega_t = 100^{-4t / d_h}, \quad t = 0, \ldots, d_h / 4 - 1, \qquad (R_p q)^\top (R_{p'} k) = q^\top R_{p' - p} k
$$

**Example:**

```python
import torch
import torch.nn.functional as F
def rope(v, r, c):                                       # v: [..., 2 freqs, x/y, pair]
    ang = torch.stack([c * w, r * w], -1)
    z = torch.view_as_complex(v.contiguous())
    return torch.view_as_real(z * torch.polar(torch.ones_like(ang), ang))
torch.manual_seed(0); w = 100 ** (-torch.arange(2) / 2); q, k = torch.randn(2, 2, 2, 2)
s = lambda a, b: (rope(q, *a) * rope(k, *b)).sum()
print(torch.allclose(s((1, 2), (4, 7)), s((11, 22), (14, 27)), atol=1e-4))  # True
pos = torch.randn(1, 8, 14, 14)                          # [1, D, H, W] grid without CLS
print(tuple(F.interpolate(pos, size=(24, 24), mode="bicubic").shape))  # (1, 8, 24, 24)
```

**Gotchas & Edge Cases:**

- **Interpolate in 2D:** resizing the flattened $[N, D]$ table as a 1D sequence mixes row ends with the next row's start. Reshape to $[D, H, W]$, resize, then flatten.
- **Exclude CLS:** split off the class (and register) positions before interpolation and concatenate them back afterwards.
- **`align_corners` mismatch:** torchvision's `interpolate_embeddings` uses bicubic with `align_corners=True`, while the `F.interpolate` default is `False`. Features differ slightly between code bases.
- **Non-square grids:** helpers that take $\sqrt{N}$ fail or scramble positions for rectangular inputs. Store the grid height and width explicitly.
- **Axis order:** $(r, c)$ versus $(x, y)$ swaps silently. A square test image will not expose it, so test with a non-square grid.
- **Axial blind spot:** each axial frequency sees only one axis, so diagonal relations are weak. RoPE-Mixed learns frequencies that combine both axes.
- **Base differs from text:** the 1D language default is 10000; the RoPE-ViT axial baseline uses 100, since image grids are short.
- **Resolution change for RoPE:** raw indices at higher resolution reach angles never trained on. Some models rescale coordinates to a fixed range instead; follow the checkpoint's convention.
- **Apply only to patches:** class and register tokens have no spatial position, so leave their queries and keys unrotated.

**See:** [Rotary Position Embedding](../03_transformers/embeddings_positional.md#rotary-position-embedding) · [Learned Positional Embeddings](../03_transformers/embeddings_positional.md#learned-positional-embeddings) · [Dynamic Resolution, NaViT, and Register Tokens](#dynamic-resolution-navit-and-register-tokens) · **Learn more:** [RoPE for Vision Transformer](https://arxiv.org/abs/2403.13298)

---

### Hierarchical Vision Transformers and Window Attention

**What:** Hierarchical ViTs such as Swin attend inside local $M \times M$ windows and merge patches between stages, giving CNN-like feature pyramids with linear cost in image size. Shifting the windows in alternate blocks lets information cross window borders.

**Why/When:** Backbones for detection and segmentation at high resolution; SAM-style encoders also use windowed blocks.

**Key eq:** Cost for an $h \times w$ patch grid with width $C$ (global vs windowed, softmax omitted):

$$
\Omega_{\mathrm{MSA}} = 4 h w C^2 + 2 (h w)^2 C, \qquad \Omega_{\mathrm{WMSA}} = 4 h w C^2 + 2 M^2 h w C
$$

**Example:**

```python
import torch
h = w = 56; C = 96; M = 7                                # Swin-T stage 1 at 224 pixels
full, win = 4*h*w*C**2 + 2*(h*w)**2*C, 4*h*w*C**2 + 2*M*M*h*w*C
print(f"{full/1e9:.2f} {win/1e9:.2f} {full/win:.1f}")  # 2.00 0.15 13.8
x = torch.arange(56 * 56).reshape(1, 56, 56, 1)
win_x = x.view(1, 8, M, 8, M, 1).permute(0, 1, 3, 2, 4, 5).reshape(-1, M * M, 1)
print(tuple(win_x.shape), win_x[0, :8, 0].tolist())  # (64, 49, 1) [0, 1, 2, 3, 4, 5, 6, 56]
s = torch.roll(x, shifts=(-3, -3), dims=(1, 2))
print(s[0, 0, 0, 0].item(), s[0, -1, -1, 0].item())  # 171 114
```

**Gotchas & Edge Cases:**

- **Cyclic shift needs a mask:** `torch.roll` wraps opposite image edges into one window. Without the attention mask, unrelated regions attend to each other and nothing errors.
- **Reverse the shift:** roll back by $+\lfloor M/2 \rfloor$ after attention, and undo window partitioning in the same permutation order.
- **Divisibility:** feature maps must be padded to multiples of $M$. torchvision pads on the right and bottom, and padded tokens can then be attended to unless you mask them.
- **Window covers the map:** if $M$ is at least the feature size, shifting is disabled and attention is effectively global.
- **Window size changes checkpoints:** the relative position bias table has $(2M - 1)^2$ entries per head and must be interpolated for a new $M$.
- **Merging doubles channels:** patch merging concatenates $2 \times 2$ neighbors to $4C$, then projects to $2C$. Odd sizes need padding first.
- **Linear is not free:** cost is linear in pixels only with $M$ fixed. Scaling $M$ with resolution restores quadratic growth.
- **Limited context per block:** reach grows by only about one window per regular and shifted block pair, so shallow models can miss long-range relations.
- **Layout:** torchvision Swin keeps feature maps as `[B, H, W, C]`, so an FPN needs a `permute` to NCHW.

**See:** [CNN Feature Pyramids and Multi-Scale Representations](cnns.md#cnn-feature-pyramids-and-multi-scale-representations) · [ALiBi and Relative Position Biases](../03_transformers/embeddings_positional.md#alibi-and-relative-position-biases) · [Promptable Segmentation and SAM Architecture](segmentation.md#promptable-segmentation-and-sam-architecture) · **Learn more:** [Swin Transformer](https://arxiv.org/abs/2103.14030)

---

### Dynamic Resolution, NaViT, and Register Tokens

**What:** NaViT packs patches from images of different sizes and aspect ratios into one sequence, with masks and factorized positions, instead of resizing to a square. Register tokens are extra learned tokens that absorb global computation, removing high-norm artifacts from patch features.

**Why/When:** Document, chart and OCR inputs in multimodal models need native aspect ratio; registers help dense prediction and attention maps.

**Key eq:** Tokens for image $i$, and the block mask $A$ for a packed sequence with image index $g(\cdot)$:

$$
N_i = \left\lfloor \frac{H_i}{P} \right\rfloor \left\lfloor \frac{W_i}{P} \right\rfloor, \qquad A_{ab} = \mathbf{1}[g(a) = g(b)]
$$

**Example:**

```python
import torch
import torch.nn.functional as F
print([(h // 16) * (w // 16) for h, w in [(224, 224), (480, 640), (1024, 256)]])  # [196, 1200, 1024]
torch.manual_seed(0); a, b = torch.randn(1, 3, 8), torch.randn(1, 5, 8)
g = torch.tensor([0] * 3 + [1] * 5); x = torch.cat([a, b], 1)
y = F.scaled_dot_product_attention(x, x, x, attn_mask=g[:, None] == g[None, :])
print(torch.allclose(y[:, :3], F.scaled_dot_product_attention(a, a, a)))  # True
tok = torch.zeros(1, 1 + 4 + 196, 768)                   # [CLS] + 4 registers + patches
cls, reg, patch = tok.split([1, 4, 196], dim=1)
print(patch.shape[1], int(patch.shape[1] ** 0.5))  # 196 14
```

**Gotchas & Edge Cases:**

- **Mask the packed images:** without the block-diagonal mask, images in one pack attend to each other, so outputs depend on batch mates.
- **Pooling must be masked too:** averaging over padding tokens dilutes embeddings, and more so for small images.
- **Mask semantics:** in `F.scaled_dot_product_attention` a boolean `True` means attend, while `nn.MultiheadAttention`'s `key_padding_mask` uses `True` to ignore.
- **All-masked rows:** a padding query with no allowed key can yield NaN or garbage. Let padding attend to itself and drop it from outputs.
- **Position tables:** factorized $x$ and $y$ embeddings cover unseen aspect ratios. NaViT also studies fractional coordinates, which normalize by side length and partially obscure the original aspect ratio.
- **Artifacts depend on the model:** the registers paper saw high-norm outliers in DeiT-III, OpenCLIP and DINOv2, but not DINO. In DINOv2 they were about 2.37% of tokens.
- **Registers are discarded:** drop them from the output before reshaping to a grid. Token order differs between code bases, so check it rather than assuming.
- **Load shape:** adding registers changes checkpoint keys and sequence length, so `strict=False` loading can leave them untrained.
- **Throughput:** variable lengths hurt static-shape compilers. Pack to a fixed budget or bucket by length.

**See:** [Causal and Padding Masks](../03_transformers/attention.md#causal-and-padding-masks) · [Attention Sinks and Sliding Window](../03_transformers/attention.md#attention-sinks-and-sliding-window) · [Sequence Packing and Attention Masking](../04_llm_training/sft.md#sequence-packing-and-attention-masking) · **Learn more:** [NaViT: Patch n' Pack](https://arxiv.org/abs/2307.06304) · [Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588)

---

### Hybrid Conv-Transformer Backbones and Attention Pooling

**What:** Hybrids use convolutions for early, local processing and attention for global mixing, for example a small stack of stride-2 $3 \times 3$ convolutions in place of the patchify layer. Attention pooling replaces the class token with a learned query that weights the patch tokens.

**Why/When:** More stable ViT training, smaller-data regimes, and SigLIP-style or NaViT-style image embeddings.

**Key eq:** Learned query $u$, patch tokens $z_i$, projections $W_K, W_V$, head width $d$:

$$
\alpha_i = \mathrm{softmax}_i \left( \frac{u^\top W_K z_i}{\sqrt{d}} \right), \qquad h = \sum_{i=1}^{N} \alpha_i W_V z_i
$$

**Example:**

```python
import torch
from torch import nn
layers, c = [], 3
for out in (48, 96, 192, 384):                           # four stride-2 convs: total stride 16
    layers += [nn.Conv2d(c, out, 3, 2, 1, bias=False), nn.BatchNorm2d(out), nn.ReLU()]; c = out
tok = nn.Sequential(*layers, nn.Conv2d(c, 384, 1))(torch.randn(2, 3, 224, 224)).flatten(2).mT
print(tuple(tok.shape))  # (2, 196, 384)
u = torch.zeros(2, 1, 384)                               # zero query gives uniform weights
h = nn.functional.scaled_dot_product_attention(u, tok, tok)
print(tuple(h.shape), torch.allclose(h[:, 0], tok.mean(1), atol=1e-5))  # (2, 1, 384) True
```

**Gotchas & Edge Cases:**

- **Keep the stride total:** the stem must reduce by the same factor as the patch size, or position tables and token counts no longer match.
- **BatchNorm in the stem:** it couples samples and keeps running statistics, unlike the rest of the ViT. Watch `eval()` mode, small batches and frozen fine-tuning.
- **Compute parity:** Xiao et al. removed one Transformer block to offset the stem. Comparing without that adjustment overstates the gain.
- **Padding masks through convs:** masks must be downsampled with the same strides, and convolutions still mix padded pixels into border tokens.
- **Masked image modeling:** overlapping conv stems leak information from masked patches into visible ones, so MAE-style pretraining prefers non-overlapping patches or sparse convolutions.
- **Attention pooling adds parameters:** the head is part of the pretrained model. Replacing it with mean pooling changes the embedding space used for retrieval.
- **Query scale:** an untrained or near-zero query is just mean pooling, so verify that the head weights actually loaded.
- **Attention weights are not explanations:** high $\alpha_i$ on a background patch can reflect artifact tokens that carry global information.

**See:** [Cross-Attention](../03_transformers/attention.md#cross-attention) · [ResNet, Bottlenecks, and Inductive Biases](cnns.md#resnet-bottlenecks-and-inductive-biases) · [Masked Image Modeling and MAE](self_supervised.md#masked-image-modeling-and-mae) · **Learn more:** [Early Convolutions Help Transformers See Better](https://arxiv.org/abs/2106.14881)
