# Convolutional Networks
> Scope: convolution arithmetic and receptive fields, efficient and dilated convolutions, resampling, ResNet, ConvNeXt, feature pyramids · **Related:** [vision_transformers.md](vision_transformers.md) · [detection.md](detection.md) · [segmentation.md](segmentation.md) · [README.md](README.md)

### 2D Convolutions, Stride, Padding, and Receptive Field

**What:** A 2D convolution slides a small learned filter over a feature map, sharing weights across positions. Stride sets the step, padding sets the border, and the receptive field is the input region that can influence one output unit. Deep learning layers compute cross-correlation (no kernel flip).

**Why/When:** Every CNN, ViT patch stem, VAE and diffusion U-Net relies on this shape arithmetic. Receptive field decides whether a unit can see enough context.

**Key eq:** Input size $H$, kernel $k$, padding $p$, stride $s$, dilation $d$; receptive field $r_l$ and input-pixel jump $j_l$ after layer $l$, with $r_0 = j_0 = 1$:

$$
H_{\mathrm{out}} = \left\lfloor \frac{H + 2p - d(k - 1) - 1}{s} \right\rfloor + 1, \qquad r_l = r_{l-1} + d_l (k_l - 1) j_{l-1}, \qquad j_l = s_l j_{l-1}
$$

**Example:**

```python
import torch
x = torch.zeros(1, 3, 224, 224)
conv = torch.nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
pool = torch.nn.MaxPool2d(3, stride=2, padding=1)
print(tuple(conv(x).shape), tuple(pool(conv(x)).shape))  # (1, 64, 112, 112) (1, 64, 56, 56)
print(conv.weight.numel())  # 9408
r, j = 1, 1
for k, s in [(7, 2), (3, 2), (3, 1), (3, 1)]:   # ResNet stem, then two 3x3 layers
    r, j = r + (k - 1) * j, j * s
print(r, j)  # 27 4
```

**Gotchas & Edge Cases:**

- **Flip convention:** `nn.Conv2d` computes cross-correlation. It makes no difference for learned weights, but porting a hand-designed Sobel or a signal-processing kernel without flipping changes the sign or direction of the response.
- **Floor drops pixels:** with $H = 224$, $k = 3$, $s = 2$, $p = 0$ the output is 111 and the last input column is never read. A later transposed conv then returns 223, not 224.
- **`padding='same'` needs stride 1:** PyTorch raises for `padding='same'` with `stride > 1`. TensorFlow `SAME` with stride 2 pads asymmetrically (more on the bottom and right), so ported weights need an explicit `F.pad`.
- **Even kernels cannot pad symmetrically:** a stride-1 layer with $k = 4$ gives $H - 1$ at $p = 1$ and $H + 1$ at $p = 2$. Keeping size needs uneven padding and introduces a half-pixel shift.
- **Zero padding leaks position:** border units see constant zeros, so a CNN is not exactly translation equivariant and can learn absolute location. `reflect` or `replicate` padding reduces edge artifacts in dense prediction.
- **Stride breaks shift equivariance:** subsampling aliases, so a 1-pixel input shift can change the output a lot. Blur before downsampling when stability matters.
- **Theoretical vs effective field:** $r_l$ is an upper bound. Measured influence is concentrated near the center and covers only part of that box, so adding one more layer may not add usable context.
- **Bias before BatchNorm is redundant:** the norm subtracts the mean and adds its own shift. Use `bias=False` there, and keep the bias when no norm follows.
- **Layout:** `Conv2d` wants `[B, C, H, W]` and stores weights as `[C_out, C_in/groups, kH, kW]`. TensorFlow uses `[kH, kW, C_in, C_out]`, so weight conversion needs `permute(3, 2, 0, 1)`.

**See:** [Weight Tying and Parameter Sharing](../02_deep_learning/nn_basics.md#weight-tying-and-parameter-sharing) · [Batch Normalization](../02_deep_learning/regularization_norm.md#batch-normalization) · [Depthwise Separable, Dilated, and Grouped Convolutions](#depthwise-separable-dilated-and-grouped-convolutions) · **Learn more:** [torch.nn.Conv2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html)

---

### Depthwise Separable, Dilated, and Grouped Convolutions

**What:** Grouped convolution splits channels into $g$ independent convolutions. Depthwise convolution is the case $g = C_{\mathrm{in}}$; following it with a $1 \times 1$ pointwise convolution gives a depthwise separable layer. Dilation spaces the kernel taps apart, widening the receptive field without extra parameters.

**Why/When:** Mobile backbones (MobileNet, EfficientNet), ResNeXt and ConvNeXt use groups to save compute. Dilation keeps resolution in segmentation and audio models.

**Key eq:** Parameters without bias, and the separable cost relative to a standard $k \times k$ layer:

$$
P_{\mathrm{group}} = \frac{k^2 C_{\mathrm{in}} C_{\mathrm{out}}}{g}, \qquad \frac{P_{\mathrm{sep}}}{P_{\mathrm{std}}} = \frac{1}{C_{\mathrm{out}}} + \frac{1}{k^2}, \qquad k_{\mathrm{eff}} = d(k - 1) + 1
$$

**Example:**

```python
from torch import nn
n = lambda m: sum(p.numel() for p in m.parameters())
std = nn.Conv2d(256, 256, 3, padding=1, bias=False)
dw = nn.Conv2d(256, 256, 3, padding=1, groups=256, bias=False)
pw = nn.Conv2d(256, 256, 1, bias=False)
grp = nn.Conv2d(256, 256, 3, padding=1, groups=32, bias=False)
print(n(std), n(dw) + n(pw), n(grp))  # 589824 67840 18432
print(round(n(std) / (n(dw) + n(pw)), 2))  # 8.69
print([d * (3 - 1) + 1 for d in (1, 2, 4)])  # [3, 5, 9]
```

**Gotchas & Edge Cases:**

- **Divisibility:** `groups` must divide both `in_channels` and `out_channels`, or construction raises. Width multipliers often produce odd channel counts, so round to a multiple of 8.
- **FLOPs are not latency:** depthwise layers have low arithmetic intensity and are memory-bound on GPUs, so an 8.7 times FLOP cut can give far less speedup. Benchmark on the target device.
- **No channel mixing:** depthwise and grouped layers never exchange information across groups. Without a pointwise layer or channel shuffle, groups stay isolated through the whole stack.
- **Dilation needs matching padding:** to keep size at stride 1 with $k = 3$, set `padding=d`. Leaving `padding=1` shrinks each side by $d - 1$ pixels.
- **Gridding:** stacking several layers with the same dilation $d > 1$ samples only a sparse lattice of inputs. Three $k = 3$, $d = 2$ layers span 13 pixels in 1D but touch only the 7 even offsets. Mix rates such as 1, 2, 3.
- **Effective size is not tap count:** a $3 \times 3$ kernel at $d = 4$ spans $9 \times 9$ but still reads 9 values, so fine detail between taps is invisible to that layer.
- **Weight decay on depthwise filters:** each output channel owns only $k^2$ weights. The MobileNet authors found very little or no decay was important on these filters.
- **Pointwise dominates cost:** in the example the $1 \times 1$ layer holds 65,536 of 67,840 parameters, so shrinking the depthwise kernel saves almost nothing.

**See:** [2D Convolutions, Stride, Padding, and Receptive Field](#2d-convolutions-stride-padding-and-receptive-field) · [Parameter and FLOP Accounting](../03_transformers/transformer_block.md#parameter-and-flop-accounting) · [Arithmetic Intensity and Roofline Model](../05_llm_systems/gpu_fundamentals.md#arithmetic-intensity-and-roofline-model) · **Learn more:** [MobileNets](https://arxiv.org/abs/1704.04861) · [Dilated Convolutions](https://arxiv.org/abs/1511.07122)

---

### Pooling, Transposed Convolutions, and Checkerboard Artifacts

**What:** Pooling downsamples by taking a max or mean over windows. A transposed convolution upsamples by scattering each input value through a kernel; it is the adjoint of convolution, not its inverse. Uneven overlap between scattered kernels produces periodic checkerboard patterns.

**Why/When:** Classifier heads (global average pooling), and upsampling in segmentation decoders, GAN generators and autoencoders.

**Key eq:** Kernel $k$, stride $s$, padding $p$, output padding $p_{\mathrm{out}}$, dilation $d$:

$$
H_{\mathrm{out}} = (H - 1) s - 2p + d(k - 1) + p_{\mathrm{out}} + 1
$$

**Example:**

```python
import torch
import torch.nn.functional as F
def overlap(k, p):                 # all-ones input and kernel counts writes per pixel
    return F.conv_transpose2d(torch.ones(1, 1, 3, 3), torch.ones(1, 1, k, k), stride=2, padding=p)[0, 0]
print(overlap(3, 0)[2].int().tolist())  # [2, 2, 4, 2, 4, 2, 2]
print(overlap(4, 1)[2].int().tolist())  # [2, 4, 4, 4, 4, 2]
up = F.interpolate(torch.ones(1, 1, 3, 3), scale_factor=2, mode="nearest")
print(F.conv2d(up, torch.ones(1, 1, 3, 3), padding=1)[0, 0, 2].int().tolist())  # [6, 9, 9, 9, 9, 6]
x = torch.arange(16.0).reshape(1, 1, 4, 4)
print(F.max_pool2d(x, 2).flatten().tolist(), F.adaptive_avg_pool2d(x, 1).item())  # [5.0, 7.0, 13.0, 15.0] 7.5
```

**Gotchas & Edge Cases:**

- **Kernel not divisible by stride:** $k = 3$, $s = 2$ writes some pixels more often than others in each axis, and the 2D pattern is the product of both. $k = 4$, $s = 2$ is even in the interior.
- **Divisible is not immune:** training can still learn uneven weights with $k = 4$. Resize (nearest or bilinear) followed by a normal convolution removes the structural bias.
- **Ambiguous output size:** with $k = 3$, $p = 1$, stride-2 convolutions map both 7 and 8 pixels to 4. Pass `output_padding` or `output_size` to choose. `output_padding` only extends one side of the computed output; it does not zero-pad it.
- **Border falloff:** edge pixels receive fewer contributions (2 vs 4 above), even when the interior is uniform. Crop or pad before comparing border quality.
- **`align_corners`:** bilinear interpolation with `True` and `False` places samples differently. Mixing them between training and export shifts masks by a fraction of a pixel.
- **Max pool gradient is sparse:** only the winner in each window gets gradient. Ties and near-ties make the routing unstable under tiny input changes.
- **Average pooling and padding:** `AvgPool2d` defaults to `count_include_pad=True`, so zero padding pulls border averages down.
- **Global pooling discards position:** mean over $H \times W$ is shift-invariant, which helps classification and hurts counting or localization heads.
- **Adaptive pooling export:** `AdaptiveAvgPool2d` uses uneven, possibly overlapping windows when the size does not divide evenly, and some exporters reject that case.

**See:** [U-Net, Skip Connections, and Dense Decoders](segmentation.md#u-net-skip-connections-and-dense-decoders) · [Conditional GANs, StyleGAN, and PatchGAN](../11_generative_models/gans.md#conditional-gans-stylegan-and-patchgan) · **Learn more:** [Deconvolution and Checkerboard Artifacts](https://distill.pub/2016/deconv-checkerboard/) · [torch.nn.ConvTranspose2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.ConvTranspose2d.html)

---

### ResNet, Bottlenecks, and Inductive Biases

**What:** A residual block adds its input to a learned correction, so identity is easy to represent and gradients have a direct path. The bottleneck block reduces channels with $1 \times 1$, applies $3 \times 3$, then expands. CNNs build in locality and weight sharing, which helps with limited data.

**Why/When:** ResNet-50 is a widely used baseline and pretrained backbone for detection, segmentation and robotics encoders. Residual paths also underpin Transformers.

**Key eq:** Shortcut projection $W_s$ only when shape changes; equivariance to integer translation $T$ holds for stride-1 convolution away from borders:

$$
y = F(x) + x, \qquad y = F(x) + W_s x, \qquad \mathrm{conv}(T x) = T \mathrm{conv}(x)
$$

**Example:**

```python
import torch
from torchvision.models.resnet import Bottleneck, resnet50
b = Bottleneck(256, 64).eval()
print(sum(m.weight.numel() for m in (b.conv1, b.conv2, b.conv3)))  # 69632
print(2 * 3 * 3 * 256 * 256)  # 1179648
net = resnet50(weights=None)
print(sum(p.numel() for p in net.parameters()))  # 25557032
print(net.layer2[0].conv1.stride, net.layer2[0].conv2.stride)  # (1, 1) (2, 2)
torch.nn.init.zeros_(b.bn3.weight)
x = torch.randn(2, 256, 8, 8)
print(torch.equal(b(x), x.relu()))  # True
```

**Gotchas & Edge Cases:**

- **ResNet v1 vs v1.5:** the original paper strides in the first $1 \times 1$; torchvision strides in the $3 \times 3$. Weights load either way (same shapes) but features and accuracy differ.
- **FLOP convention:** the paper counts multiply-adds (ResNet-50 is 3.8 billion at $224 \times 224$). Tools that count multiplies and adds separately report about twice that.
- **Post-addition ReLU:** the v1 block is not a pure identity path, as the zeroed example shows (${y = \mathrm{ReLU}(x)}$). Pre-activation (v2) blocks keep the shortcut clean.
- **Zero-init is optional:** torchvision defaults to `zero_init_residual=False`. Turning it on zeroes the last BatchNorm scale in each block and often helps large-batch training.
- **BatchNorm in frozen backbones:** detection with 1–2 images per GPU gives noisy statistics. Freeze them or use GroupNorm; `requires_grad=False` alone does not stop running-stat updates.
- **In-place ReLU:** `relu_` on the tensor that is also the shortcut silently changes the identity branch or breaks autograd.
- **Depth without residuals degrades training:** the original degradation was higher training error for deeper plain nets, so it was not overfitting.
- **Bias is data-dependent:** locality helps with small datasets, while ViTs with large pretraining or strong augmentation can match or beat CNNs. Equivariance does not include rotation or scale.

**See:** [Residual Connections and Highway Paths](../02_deep_learning/training_dynamics.md#residual-connections-and-highway-paths) · [Batch Normalization](../02_deep_learning/regularization_norm.md#batch-normalization) · [Patch Embeddings and Standard ViT Architecture](vision_transformers.md#patch-embeddings-and-standard-vit-architecture) · **Learn more:** [Deep Residual Learning](https://arxiv.org/abs/1512.03385)

---

### Modern ConvNets and ConvNeXt Design

**What:** ConvNeXt modernizes ResNet with Transformer-era choices while staying fully convolutional: a patchify stem, stage depths like Swin, a large depthwise kernel, LayerNorm, an inverted $4 \times$ MLP with one GELU, separate downsampling layers, and a strong training recipe.

**Why/When:** A drop-in backbone when you want Transformer-level accuracy with convolutional efficiency on dense tasks and variable resolutions.

**Key eq:** Block with depthwise $7 \times 7$ convolution and LayerScale vector $\gamma_{\mathrm{LS}}$ (initialized to $10^{-6}$), applied elementwise per channel:

$$
y = x + \gamma_{\mathrm{LS}} \odot W_2 \mathrm{GELU}(W_1 \mathrm{LN}(\mathrm{DWConv}_{7 \times 7}(x)))
$$

**Example:**

```python
import torch
from torchvision.models import convnext_tiny
from torchvision.models.convnext import CNBlock
n = lambda m: sum(p.numel() for p in m.parameters())
blk = CNBlock(96, layer_scale=1e-6, stochastic_depth_prob=0.0).eval()
print(n(blk), n(blk.block[0]), n(blk.block[3]) + n(blk.block[5]))  # 79296 4800 74208
x = torch.randn(1, 96, 56, 56)
print(tuple(blk(x).shape), (blk(x) - x).abs().max().item() < 1e-4)  # (1, 96, 56, 56) True
m = convnext_tiny(weights=None)
print([len(m.features[i]) for i in (1, 3, 5, 7)], n(m))  # [3, 3, 9, 3] 28589128
```

**Gotchas & Edge Cases:**

- **Layout changes mid-block:** torchvision permutes to `[B, H, W, C]` for LayerNorm and Linear, then back. Applying `nn.LayerNorm(C)` directly to NCHW normalizes the width axis or raises.
- **This LayerNorm is per position:** it normalizes over channels only, not over $C, H, W$. The downsampling `LayerNorm2d` does the same.
- **`eps` differs:** ConvNeXt uses $10^{-6}$, while `nn.LayerNorm` defaults to $10^{-5}$. Re-implementations that use the default drift from pretrained outputs.
- **Forgetting LayerScale:** omitting $\gamma_{\mathrm{LS}}$ leaves parameters unused when loading checkpoints, and `strict=False` hides it.
- **Recipe effect:** much of the gain over old ResNets comes from AdamW, 300 epochs, Mixup, CutMix, RandAugment and stochastic depth. Compare architectures under one recipe.
- **Stride-32 divisibility:** the stem and three downsamplers use non-overlapping windows, so sizes not divisible by 32 silently drop edge pixels.
- **ConvNeXt V2 is different:** it removes LayerScale and adds Global Response Normalization, so V1 and V2 weights are not interchangeable.
- **Large kernels and padding:** a $7 \times 7$ kernel needs `padding=3`, and border pixels then see many zeros, which matters on tiny late-stage maps (a $7 \times 7$ map at $224$ input).

**See:** [Layer Normalization](../02_deep_learning/regularization_norm.md#layer-normalization) · [Dropout and DropPath](../02_deep_learning/regularization_norm.md#dropout-and-droppath) · [Hierarchical Vision Transformers and Window Attention](vision_transformers.md#hierarchical-vision-transformers-and-window-attention) · **Learn more:** [A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545)

---

### CNN Feature Pyramids and Multi-Scale Representations

**What:** Early CNN stages are high-resolution but semantically weak; late stages are coarse but semantically strong. A Feature Pyramid Network (FPN) upsamples coarse maps top-down and adds $1 \times 1$ lateral projections, giving every level strong semantics at its own resolution.

**Why/When:** Standard neck in Faster R-CNN, RetinaNet and Mask R-CNN, and the answer to large object-scale variation and small-object recall.

**Key eq:** Bottom-up maps $C_l$ at stride $2^l$ (top level base case ${M_5 = \mathrm{Conv}_ {1 \times 1}(C_5)}$); RoI of size $w \times h$ assigned to level $k$ with $k_0 = 4$:

$$
M_l = \mathrm{Conv}_{1 \times 1}(C_l) + \mathrm{Up}_{2 \times}(M_{l+1}), \qquad P_l = \mathrm{Conv}_{3 \times 3}(M_l), \qquad k = \left\lfloor k_0 + \log_2 \frac{\sqrt{w h}}{224} \right\rfloor
$$

**Example:**

```python
import torch, math
from torchvision.ops import FeaturePyramidNetwork
sizes = {"c2": (256, 64), "c3": (512, 32), "c4": (1024, 16), "c5": (2048, 8)}
feats = {name: torch.randn(1, c, h, h) for name, (c, h) in sizes.items()}
out = FeaturePyramidNetwork([256, 512, 1024, 2048], 256)(feats)
print([tuple(v.shape[1:]) for v in out.values()][:2])  # [(256, 64, 64), (256, 32, 32)]
print([v.shape[-1] for v in out.values()])  # [64, 32, 16, 8]
level = lambda s: min(5, max(2, math.floor(4 + math.log2(s / 224))))
print([level(s) for s in (32, 112, 223, 224, 448)])  # [2, 3, 3, 4, 5]
```

**Gotchas & Edge Cases:**

- **Odd sizes misalign:** upsampling by exactly 2 can differ by one pixel from the lateral map. Interpolate to the lateral's `shape[-2:]` (torchvision does) instead of using `scale_factor=2`.
- **Pad to the stride:** detectors pad inputs to a multiple of 32 so that all levels align. Keep the unpadded size to clip boxes and masks.
- **P6 and P7 differ by detector:** FPN's $P_6$ is a stride-2 subsample of $P_5$ used by the proposal network; RetinaNet computes $P_6$ and $P_7$ with stride-2 convolutions and drops $P_2$.
- **Level boundaries are sharp:** a 223-pixel box goes to level 3 and a 224-pixel box to level 4. torchvision adds a small `eps` inside the floor to stabilize exact powers of two.
- **Clamp the level:** tiny or huge boxes fall outside the available range, so an unclamped index reads the wrong map or crashes.
- **Resolution cost:** $P_2$ has 64 times the positions of $P_5$. Heads on $P_2$ dominate memory and anchor count.
- **Fusion by plain addition:** levels contribute equally even when one is noisy. PANet adds a bottom-up path, and BiFPN learns fusion weights.
- **Shared head scale:** one head runs on every level, so features need a common channel width (256) and comparable statistics. BatchNorm statistics mixed across levels can misbehave.

**See:** [Two-Stage vs One-Stage Detectors](detection.md#two-stage-vs-one-stage-detectors) · [Mask R-CNN, Mask2Former, and Query-Based Masks](segmentation.md#mask-r-cnn-mask2former-and-query-based-masks) · **Learn more:** [Feature Pyramid Networks](https://arxiv.org/abs/1612.03144)
