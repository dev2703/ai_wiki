# Image Segmentation
> Scope: semantic, instance and panoptic tasks, U-Net dense decoders, segmentation losses, mask-classification models, promptable segmentation and SAM · **Related:** [detection.md](detection.md) · [cnns.md](cnns.md) · [vision_transformers.md](vision_transformers.md) · [self_supervised.md](self_supervised.md)

### Semantic, Instance, and Panoptic Segmentation

**What:** Semantic segmentation gives every pixel a class. Instance segmentation returns a separate mask, class and score per countable object. Panoptic segmentation assigns every pixel one class and, for countable "things", one instance id, with no overlaps; amorphous "stuff" has no instances.

**Why/When:** Task choice fixes the label format, output head and metric: mIoU for semantic, mask AP for instance and Panoptic Quality (PQ) for panoptic.

**Key eq:** Predicted and true segments of one class match when $\mathrm{IoU} \gt 0.5$, which makes the matching unique:

$$
\mathrm{IoU} = \frac{TP}{TP + FP + FN}, \qquad \mathrm{PQ} = \frac{\sum_{(p, g) \in \mathrm{TP}} \mathrm{IoU}(p, g)}{\lvert \mathrm{TP} \rvert + \frac{1}{2} \lvert \mathrm{FP} \rvert + \frac{1}{2} \lvert \mathrm{FN} \rvert} = \mathrm{SQ} \cdot \mathrm{RQ}
$$

**Example:**

```python
import numpy as np
gt = np.array([0] * 8 + [1] * 2); pred = np.array([0] * 9 + [1])
cm = np.bincount(2 * gt + pred, minlength=4).reshape(2, 2)      # rows = truth
iou = np.diag(cm) / (cm.sum(0) + cm.sum(1) - np.diag(cm))
print(float((gt == pred).mean()), iou.round(3).tolist(), round(float(iou.mean()), 3))  # 0.9 [0.889, 0.5] 0.694
tp_iou, fp, fn = [0.9, 0.6], 1, 0                               # matched segments of one class
sq = sum(tp_iou) / len(tp_iou)
rq = len(tp_iou) / (len(tp_iou) + 0.5 * fp + 0.5 * fn)
print(round(sq, 3), round(rq, 3), round(sq * rq, 3))  # 0.75 0.8 0.6
```

**Gotchas & Edge Cases:**

- **Pixel accuracy flatters the majority class:** the example scores 0.9 accuracy while the rare class has IoU 0.5. Report per-class IoU.
- **Accumulate the confusion matrix over the dataset:** averaging per-image IoU gives a different number and weights small images and rare classes differently.
- **Absent classes give 0/0:** a class in neither prediction nor truth must be excluded from the mean, not counted as 0 or 1. Libraries differ.
- **Exclude ignore pixels everywhere:** a label such as 255 must be dropped from loss and metric. It also indexes out of range in a `bincount` confusion matrix.
- **Resize label maps with nearest-neighbor only:** bilinear interpolation of class ids invents classes on boundaries.
- **PQ handles void and crowd separately:** void ground-truth pixels are removed before IoU, and unmatched predictions mostly covering void or same-class crowd regions are not counted as false positives.
- **IoU of exactly 0.5 does not match:** the threshold is strict. Lowering it breaks uniqueness and needs explicit assignment.
- **PQ ignores confidence:** overlapping scored instance masks must be resolved into one label per pixel first, and the merge heuristic changes the score.
- **Mask AP and PQ are not interchangeable:** AP ranks overlapping detections by score; PQ penalizes every unmatched segment equally.

**See:** [Precision, Recall, and F1](../01_classic_ml/metrics.md#precision-recall-and-f1) · [Open-Vocabulary Detection and Detection Metrics](detection.md#open-vocabulary-detection-and-detection-metrics) · [Segmentation Losses and Class Imbalance](#segmentation-losses-and-class-imbalance) · **Learn more:** [Panoptic Segmentation](https://arxiv.org/abs/1801.00868)

---

### U-Net, Skip Connections, and Dense Decoders

**What:** An encoder shrinks spatial size while gaining context; a decoder upsamples back to a dense prediction. U-Net concatenates each encoder feature map into the decoder stage of matching scale, restoring the fine detail lost by downsampling.

**Why/When:** Default for medical and small-data segmentation, and a common denoiser backbone in diffusion models.

**Key eq:** Decoder stage $l$ with encoder features $e_l$, concatenating along channels:

$$
d_l = \mathrm{Conv}\left( \left[ \mathrm{crop}(e_l), \ \mathrm{Up}(d_{l+1}) \right] \right)
$$

**Example:**

```python
import torch, torch.nn.functional as F
def unet(n, depth=4):                      # original U-Net: unpadded 3x3 convolutions
    skips, crops = [], []
    for _ in range(depth):
        n -= 4; skips.append(n); assert n % 2 == 0; n //= 2
    n -= 4                                 # bottleneck
    for s in reversed(skips):
        n *= 2; crops.append((s - n) // 2); n -= 4
    return n, crops
print(unet(572))                           # (388, [4, 16, 40, 88])
x = torch.zeros(1, 8, 25, 25); down = F.max_pool2d(x, 2)
print(F.interpolate(down, scale_factor=2).shape[-1], torch.cat([x, F.interpolate(down, size=x.shape[-2:])], 1).shape[1])  # 24 16
```

**Gotchas & Edge Cases:**

- **Odd sizes break skips:** 25 pools to 12 and upsamples to 24, so concatenation fails. Upsample to the skip's `size`, or pad inputs to a multiple of $2^{\mathrm{depth}}$.
- **The original output is smaller than the input:** 572 pixels in gives 388 out because convolutions are unpadded. Crop the labels too; modern padded variants keep size.
- **Tile with overlap:** large images need context around each tile. The paper mirrors the image border; naive non-overlapping tiles leave seams.
- **Concatenation is not addition:** concatenating doubles the input channels of the next convolution, while FPN-style addition requires equal channels.
- **Skips can carry shortcuts:** high-resolution features pass texture and noise straight through, and the deep path may be underused.
- **`align_corners` shifts masks:** mixing settings between training, export and evaluation moves boundaries by a fraction of a pixel.
- **Transposed convolutions can checkerboard:** when kernel size is not divisible by stride, overlap is uneven. Resize then convolve.
- **Tiny batches and BatchNorm:** large 3D volumes force batch size 1 or 2, where batch statistics are unreliable. Use GroupNorm or InstanceNorm.
- **Border weighting matters for touching objects:** the paper precomputes a pixel weight map that emphasizes thin gaps between cells; plain cross-entropy tends to merge them.

**See:** [Pooling, Transposed Convolutions, and Checkerboard Artifacts](cnns.md#pooling-transposed-convolutions-and-checkerboard-artifacts) · [CNN Feature Pyramids and Multi-Scale Representations](cnns.md#cnn-feature-pyramids-and-multi-scale-representations) · [Residual Connections and Highway Paths](../02_deep_learning/training_dynamics.md#residual-connections-and-highway-paths) · [Latent Diffusion, DiT, and Noise Schedules](../11_generative_models/diffusion.md#latent-diffusion-dit-and-noise-schedules) · **Learn more:** [U-Net](https://arxiv.org/abs/1505.04597)

---

### Segmentation Losses and Class Imbalance

**What:** Pixel cross-entropy treats pixels independently, so large regions dominate. Focal loss down-weights easy pixels. Dice and Tversky losses optimize soft region overlap, and Lovász-Softmax is a tractable surrogate (convex in per-pixel errors) built for the Jaccard index (IoU).

**Why/When:** Any dense task with small foreground: lesions, thin structures, defects, small objects. Practical recipes often add cross-entropy or focal to Dice.

**Key eq:** Probabilities $p_i$, labels $y_i$, smoothing $s$, focal focusing $\gamma_{\mathrm{focal}}$, $p_t$ the probability of the true class:

$$
\mathcal{L}_{\mathrm{Dice}} = 1 - \frac{2 \sum_i p_i y_i + s}{\sum_i p_i + \sum_i y_i + s}, \qquad \mathcal{L}_{\mathrm{focal}} = -(1 - p_t)^{\gamma_{\mathrm{focal}}} \log p_t
$$

$$
\mathrm{Tversky} = \frac{TP}{TP + \alpha_{\mathrm{FP}} FP + \beta_{\mathrm{FN}} FN}, \qquad \mathrm{Dice} = \frac{2 \cdot \mathrm{IoU}}{1 + \mathrm{IoU}}
$$

**Example:**

```python
import torch, torch.nn.functional as F
y = torch.zeros(1000); y[:10] = 1                       # 1% foreground
p = torch.full((1000,), 0.01)                           # says "background" everywhere
dice = lambda p, y, s=1.0: (1 - (2 * (p * y).sum() + s) / (p.sum() + y.sum() + s)).item()
print(round(F.binary_cross_entropy(p, y).item(), 4), round(dice(p, y), 4))  # 0.056 0.9429
pt = torch.tensor([0.9, 0.1])                           # easy pixel, hard pixel
print([round(v, 4) for v in (-pt.log()).tolist()])      # [0.1054, 2.3026]
print([round(v, 4) for v in (-(1 - pt) ** 2 * pt.log()).tolist()])  # [0.0011, 1.8651]
empty = torch.zeros(1000)                               # image with no foreground
print(round(dice(p, empty), 4), round(dice(empty, empty), 4))  # 0.9091 0.0
```

**Gotchas & Edge Cases:**

- **Low cross-entropy can mean nothing found:** predicting 0.01 everywhere scores 0.056 BCE while Dice loss is 0.94.
- **Empty masks dominate Dice:** with no foreground, a predicted foreground probability of 0.01 everywhere already gives loss 0.91, and the smoothing term decides the value. Skip absent classes or choose $s$ deliberately.
- **Per-image and batch Dice differ:** pooling intersection and union over the batch stabilizes small objects but lets large ones dominate.
- **Softmax vs sigmoid:** use softmax with cross-entropy for exclusive classes, and per-channel sigmoid for overlapping masks.
- **Do not threshold before the loss:** hard masks have zero gradient. Use probabilities in the loss and thresholds only in evaluation.
- **Sum in float32:** half-precision sums over a megapixel mask overflow past 65504, turning Dice into `inf / inf`.
- **Focal shrinks the loss scale:** the easy pixel drops from 0.1054 to 0.0011. Re-balance it against other loss terms and learning rate.
- **Boundaries carry little weight:** region losses barely notice a one-pixel contour error on a large object. Add a boundary loss or boundary metric if edges matter.
- **Lovász is computed over sorted errors:** which classes are averaged and whether it pools per image or per batch changes what it optimizes.
- **State the Tversky convention:** which of $\alpha_{\mathrm{FP}}$ and $\beta_{\mathrm{FN}}$ multiplies false negatives differs across codebases. Raise the false-negative weight to favor recall.

**See:** [Class Imbalance](../01_classic_ml/ml_fundamentals.md#class-imbalance) · [Cross-Entropy](../00_math/information_theory.md#cross-entropy) · [Loss Functions in Deep Learning](../02_deep_learning/nn_basics.md#loss-functions-in-deep-learning) · **Learn more:** [The Lovász-Softmax Loss](https://arxiv.org/abs/1705.08790)

---

### Mask R-CNN, Mask2Former, and Query-Based Masks

**What:** Mask R-CNN detects boxes, then predicts a small binary mask inside each aligned region. Mask2Former instead has a fixed set of learned queries, each predicting one class and one full-image mask, trained by bipartite matching with attention restricted to the previous layer's predicted mask.

**Why/When:** Mask R-CNN is the standard instance baseline. Mask2Former handles semantic, instance and panoptic tasks with one architecture.

**Key eq:** Query embedding $h_n$, pixel embedding $E_{xy}$, class probabilities $p_n(k)$, mask $M_n$. Semantic inference marginalizes over queries:

$$
M_n(x, y) = \sigma\left( \mathrm{MLP}(h_n)^{\top} E_{xy} \right), \qquad \hat k(x, y) = \arg\max_{k \ne \varnothing} \sum_n p_n(k) M_n(x, y)
$$

**Example:**

```python
import torch
cls = torch.tensor([[4., 0., 0.], [0., 3., 0.], [0., 0., 5.]])   # 3 queries: 2 classes + no-object
q = torch.tensor([[1., 0.], [0., 1.], [-1., -1.]])
E = torch.tensor([[[4., -3.]], [[-3., 4.]]])                     # pixel embeddings [C=2, H=1, W=2]
M = torch.einsum("qc,chw->qhw", q, E).sigmoid()
sem = torch.einsum("qk,qhw->khw", cls.softmax(-1)[:, :-1], M)    # drop no-object
print(tuple(M.shape), sem.argmax(0).tolist())                    # (3, 1, 2) [[0, 1]]
keep = M.flatten(1) >= 0.5                                       # pixels each query may attend to
keep[~keep.any(1)] = True                                        # empty mask: attend everywhere
print(keep.tolist())                                             # [[True, False], [False, True], [True, True]]
```

**Gotchas & Edge Cases:**

- **RoIPool quantization misaligns masks:** Mask R-CNN's RoIAlign samples bilinearly without rounding. In `torchvision.ops.roi_align`, `aligned=False` is the default and keeps a half-pixel offset.
- **Masks are box-relative:** the 28 by 28 style output must be resized into its box and pasted on the image. A box error cuts the mask.
- **Per-class sigmoid, not softmax:** Mask R-CNN applies the mask loss only to the ground-truth class channel, so classes do not compete inside the mask head.
- **All-masked attention gives `NaN`:** an empty predicted mask removes every key. Fall back to full attention, as above.
- **Check the mask sense:** in `nn.MultiheadAttention`, a boolean `True` means blocked, the opposite of `keep`.
- **Matching is per layer:** auxiliary losses run Hungarian matching on each decoder layer's output. Reusing the final assignment changes training.
- **The no-object class needs down-weighting:** most queries are unmatched. Mask2Former weights its class loss by 0.1.
- **Point-sampled losses:** Mask2Former computes matching and mask losses on sampled points (12,544 during training) to save memory, so losses are stochastic.
- **Query count caps segments:** with 100 queries, a crowded image with more objects must lose some.
- **Inference rules differ by task:** the semantic sum above is not the instance or panoptic recipe, which need per-query scores, thresholds and overlap resolution.

**See:** [DETR, Hungarian Matching, and Deformable Attention](detection.md#detr-hungarian-matching-and-deformable-attention) · [Two-Stage vs One-Stage Detectors](detection.md#two-stage-vs-one-stage-detectors) · [Cross-Attention](../03_transformers/attention.md#cross-attention) · **Learn more:** [Mask R-CNN](https://arxiv.org/abs/1703.06870) · [Mask2Former](https://arxiv.org/abs/2112.01527)

---

### Promptable Segmentation and SAM Architecture

**What:** Promptable segmentation returns a mask for whatever a point, box or rough mask indicates. SAM runs a heavy image encoder once, then a light prompt encoder and mask decoder per prompt, outputting several candidate masks with predicted quality. SAM 2 adds streaming memory for video.

**Why/When:** Interactive annotation, auto-labeling, and turning detector boxes into masks without class-specific training.

**Key eq:** Image embedding $F$ is computed once; each prompt $P$ yields masks $m_j$ and predicted IoU $u_j$:

$$
F = \mathrm{Enc}_{\mathrm{img}}(I), \qquad \lbrace (m_j, u_j) \rbrace_{j=1}^{3} = \mathrm{Dec}\left( F, \mathrm{Enc}_{\mathrm{prompt}}(P) \right)
$$

**Example:**

```python
import torch
H, W, L = 480, 640, 1024                                   # original SAM: resize long side, pad
nh, nw = int(H * L / max(H, W) + 0.5), int(W * L / max(H, W) + 0.5)
pt = torch.tensor([320., 240.]) * torch.tensor([nw / W, nh / H])   # (x, y) prompt
print((nh, nw), pt.tolist(), (L - nh, L - nw))             # (768, 1024) [512.0, 384.0] (256, 0)
logits = torch.tensor([[-3., -.5, .5, 2., 3.], [-3., -2., 2., 3., 4.]])  # two masks, 5 pixels
stability = (logits > 1).sum(1) / (logits > -1).sum(1)     # IoU of two thresholdings
print([round(v, 2) for v in stability.tolist()])           # [0.5, 1.0]
print(torch.tensor([0.80, 0.95, 0.88]).argmax().item())    # 1
```

**Gotchas & Edge Cases:**

- **Prompts live in the resized frame:** apply the same scale to points and boxes as to the image, in $(x, y)$ order while tensors index as `[row, col]`.
- **Unpad before upsampling to the original size:** in the original SAM, low-resolution masks cover the padded square. Resizing them directly to the original image stretches them.
- **One point is ambiguous:** it can mean part, subpart or whole. Request multiple masks for single points; one mask is usually better once prompts disambiguate.
- **Predicted IoU is an estimate:** the head can rank a wrong mask first. It is not a calibrated probability or a measured IoU.
- **No class labels:** SAM outputs masks, not categories. Pair it with a detector or classifier for names.
- **Cache the image embedding per image:** re-running the encoder per click wastes the design, and reusing a cache after `set_image` changes gives wrong masks.
- **Thin and low-contrast structures are hard:** wires, transparent objects and medical boundaries often need fine-tuning.
- **Automatic mode depends on filters:** grid density, IoU and stability thresholds and mask NMS change which objects appear.
- **Video memory can drift:** SAM 2 conditions on stored past predictions, so an early error propagates through occlusion and look-alikes. Add a correction prompt on the failing frame.
- **Check preprocessing per version:** input resolution, normalization and resize rules differ between SAM and SAM 2 checkpoints. Use the matching predictor.

**See:** [Masked Image Modeling and MAE](self_supervised.md#masked-image-modeling-and-mae) · [Patch Embeddings and Standard ViT Architecture](vision_transformers.md#patch-embeddings-and-standard-vit-architecture) · [Open-Vocabulary Detection and Detection Metrics](detection.md#open-vocabulary-detection-and-detection-metrics) · **Learn more:** [Segment Anything](https://arxiv.org/abs/2304.02643) · [SAM 2](https://arxiv.org/abs/2408.00714)
