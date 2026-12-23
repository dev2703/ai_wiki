# Object Detection
> Scope: box overlap losses, NMS and box decoding, two-stage and one-stage detectors, DETR and deformable attention, open-vocabulary detection and COCO metrics · **Related:** [cnns.md](cnns.md) · [vision_transformers.md](vision_transformers.md) · [segmentation.md](segmentation.md) · [metrics.md](../01_classic_ml/metrics.md)

### Bounding Boxes, IoU, GIoU, and CIoU Losses

**What:** Intersection over Union (IoU) is the overlap area divided by the union area of two boxes. GIoU penalizes empty space in the smallest enclosing box; DIoU adds center distance and CIoU also adds aspect-ratio mismatch, so disjoint boxes still get gradients.

**Why/When:** Box regression losses, anchor assignment, NMS and every detection metric.

**Key eq:** Enclosing box $C$, center distance $\rho$, enclosing diagonal $c$, aspect term $v$ with weight $\alpha_{\mathrm{CIoU}}$:

$$
\mathrm{GIoU} = \mathrm{IoU} - \frac{\lvert C \rvert - \lvert A \cup B \rvert}{\lvert C \rvert}, \qquad \mathcal{L}_{\mathrm{CIoU}} = 1 - \mathrm{IoU} + \frac{\rho^2}{c^2} + \alpha_{\mathrm{CIoU}} v
$$

$$
v = \frac{4}{\pi^2} \left( \arctan \frac{w_{gt}}{h_{gt}} - \arctan \frac{w}{h} \right)^2, \qquad \alpha_{\mathrm{CIoU}} = \frac{v}{(1 - \mathrm{IoU}) + v}
$$

**Example:**

```python
import torch
from torchvision import ops
gt = torch.tensor([[4., 0., 6., 2.]])                    # xyxy, disjoint from the prediction
p = torch.tensor([[0., 0., 2., 2.]], requires_grad=True)
print(ops.box_iou(p, gt).item())  # 0.0
g, = torch.autograd.grad(1 - ops.box_iou(p, gt).sum(), p)
print(g.abs().sum().item())  # 0.0
fns = (ops.generalized_box_iou_loss, ops.distance_box_iou_loss, ops.complete_box_iou_loss)
print([round(f(p, gt).item(), 3) for f in fns])  # [1.333, 1.4, 1.4]
g, = torch.autograd.grad(ops.generalized_box_iou_loss(p, gt).sum(), p)
print(g[0, 2].item() < 0)  # True
print(ops.box_convert(gt, "xyxy", "cxcywh").tolist())  # [[5.0, 1.0, 2.0, 2.0]]
```

**Gotchas & Edge Cases:**

- **Box format:** `xyxy`, `xywh` and `cxcywh` are all four numbers, so a mix-up runs silently. torchvision ops expect `xyxy`, COCO JSON stores `xywh`, DETR predicts normalized `cxcywh`.
- **Inclusive pixel `+1`:** older VOC-style code uses width $x_2 - x_1 + 1$. Mixing conventions changes IoU noticeably for small boxes.
- **Degenerate boxes:** $x_2 \lt x_1$ gives negative areas, and torchvision `generalized_box_iou` can return values such as $-2$ without raising. Validate boxes first. Zero-area pairs need an `eps` to avoid $0/0$.
- **Ranges:** IoU lies in $[0, 1]$ and GIoU in $(-1, 1]$, so the GIoU loss lies in $[0, 2)$. Do not treat it as a probability.
- **GIoU degrades under containment:** if one box encloses the other, the penalty vanishes and GIoU equals IoU. DIoU still pulls the centers together.
- **CIoU weight is detached:** torchvision computes $\alpha_{\mathrm{CIoU}}$ under `no_grad`. Back-propagating through it changes training.
- **Aspect term is ratio-only:** $v = 0$ for any two boxes with the same $w/h$, even at very different sizes, and zero height breaks the arctan ratio.
- **Scale sensitivity:** a few pixels of error barely moves IoU for a large box but can halve it for a tiny one, which is why small-object AP lags.
- **Low precision:** areas of large pixel boxes overflow FP16 ($300 \times 300 = 90000 \gt 65504$). Compute IoU in FP32.

**See:** [Non-Maximum Suppression and Box Decoding](#non-maximum-suppression-and-box-decoding) · [Loss Functions in Deep Learning](../02_deep_learning/nn_basics.md#loss-functions-in-deep-learning) · [Segmentation Losses and Class Imbalance](segmentation.md#segmentation-losses-and-class-imbalance) · **Learn more:** [GIoU](https://arxiv.org/abs/1902.09630) · [DIoU and CIoU](https://arxiv.org/abs/1911.08287)

---

### Non-Maximum Suppression and Box Decoding

**What:** Dense detectors predict offsets relative to anchors or points; decoding turns them into boxes. Greedy non-maximum suppression (NMS) keeps the top-scoring box and removes others that overlap it above a threshold. Soft-NMS lowers their scores instead of deleting them.

**Why/When:** Post-processing in Faster R-CNN, RetinaNet, FCOS and YOLO-family deployments.

**Key eq:** Anchor center $(x_a, y_a)$ and size $(w_a, h_a)$, deltas $t$ divided by coder weights $\omega$; Gaussian Soft-NMS decay with width $\sigma_{\mathrm{NMS}}$ for current top box $M$ and remaining box $b_i$ with score $s_i$:

$$
x = x_a + \frac{t_x}{\omega_x} w_a, \qquad w = w_a \exp \left( \frac{t_w}{\omega_w} \right), \qquad s_i \leftarrow s_i \exp \left( -\frac{\mathrm{IoU}(M, b_i)^2}{\sigma_{\mathrm{NMS}}} \right)
$$

**Example:**

```python
import torch, math
from torchvision import ops
from torchvision.models.detection._utils import BoxCoder
t = torch.tensor([[1., 0., 0., 5 * math.log(2)]])
box = BoxCoder((10., 10., 5., 5.)).decode_single(t, torch.tensor([[0., 0., 10., 10.]]))
print([round(v, 2) for v in box[0].tolist()])  # [1.0, -5.0, 11.0, 15.0]
b = torch.tensor([[0., 0., 10., 10.], [0., 0., 10., 5.], [0., 0., 10., 10.]])
s, cls = torch.tensor([0.9, 0.8, 0.7]), torch.tensor([0, 0, 1])
print(ops.nms(b[:2], s[:2], 0.5).tolist(), ops.nms(b[:2], s[:2], 0.49).tolist())  # [0, 1] [0]
print(ops.batched_nms(b, s, cls, 0.4).tolist())  # [0, 2]
soft = 0.8 * math.exp(-0.5 ** 2 / 0.5)                   # Soft-NMS rescoring of box 1
print(round(soft, 3))  # 0.485
```

**Gotchas & Edge Cases:**

- **Threshold is strict:** `torchvision.ops.nms` removes boxes with IoU greater than the threshold, so an IoU exactly equal to it survives.
- **Class-agnostic by default:** `nms` ignores labels, so a person can suppress a bicycle. Use `batched_nms` with class indices.
- **Crowded scenes:** hard NMS deletes true neighbors that overlap heavily. Soft-NMS or a higher threshold recovers recall at the cost of duplicates.
- **Ties:** with identical scores the kept box is not guaranteed to match between CPU and GPU. Avoid exact-match tests on tied inputs.
- **Coder weights must match:** torchvision uses $(10, 10, 5, 5)$ for the second-stage box head and $(1, 1, 1, 1)$ for the RPN. Wrong weights give plausible but badly scaled boxes.
- **Exponent overflow:** unclamped `dw` or `dh` produce infinite sizes. torchvision clamps them to $\ln(1000/16)$.
- **Clip after decoding:** the decoded box above starts at $y = -5$. Clip to the image, then drop boxes with tiny width or height.
- **Latency is data-dependent:** NMS cost grows with the candidate count, so apply a score threshold and top-k first. Export runtimes differ in NMS semantics.
- **Soft-NMS still needs a cut:** scores decay but boxes are never removed, so set a final score threshold and a detections-per-image limit.

**See:** [Bounding Boxes, IoU, GIoU, and CIoU Losses](#bounding-boxes-iou-giou-and-ciou-losses) · [DETR, Hungarian Matching, and Deformable Attention](#detr-hungarian-matching-and-deformable-attention) · **Learn more:** [Soft-NMS](https://arxiv.org/abs/1704.04503) · [torchvision.ops.nms](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.nms.html)

---

### Two-Stage vs One-Stage Detectors

**What:** Two-stage detectors first propose class-agnostic regions, then classify and refine each pooled region. One-stage detectors predict classes and boxes densely in a single pass. Focal loss lets dense detectors cope with the overwhelming number of easy background locations.

**Why/When:** Choosing between Faster R-CNN, RetinaNet, FCOS or YOLO-style models under latency and small-object constraints.

**Key eq:** Probability of the true class $p_t$, class-balance weight $\alpha_t$, focusing exponent $\gamma_{\mathrm{focal}}$:

$$
\mathrm{FL}(p_t) = -\alpha_t (1 - p_t)^{\gamma_{\mathrm{focal}}} \log p_t
$$

**Example:**

```python
import torch, math
from torchvision.ops import sigmoid_focal_loss
x = torch.logit(torch.tensor([0.1, 0.9]))                # two background anchors: p(object)
y = torch.zeros(2)
fl = sigmoid_focal_loss(x, y, alpha=-1, gamma=2)
ce = sigmoid_focal_loss(x, y, alpha=-1, gamma=0)
print([round(v) for v in (ce / fl).tolist()])  # [100, 1]
prior = 0.01
print(round(-math.log((1 - prior) / prior), 3))  # -4.595
print(9 * sum(math.ceil(800 / s) ** 2 for s in (8, 16, 32, 64, 128)))  # 120087
```

**Gotchas & Edge Cases:**

- **Normalize by positives:** RetinaNet divides the focal sum by the number of assigned anchors, not all anchors. A plain mean makes the loss tiny and training stall.
- **Bias initialization:** without setting the classifier bias to about $-4.6$ (prior 0.01), background loss dominates the first steps and training can diverge.
- **`alpha` semantics:** $\alpha_t$ weights positives by $\alpha_{\mathrm{focal}}$ and negatives by $1 - \alpha_{\mathrm{focal}}$. The paper uses $\alpha_{\mathrm{focal}} = 0.25$ with $\gamma_{\mathrm{focal}} = 2$, and `alpha=-1` disables it.
- **Assignment thresholds:** anchors between the negative and positive IoU thresholds are ignored. Treating them as background adds label noise.
- **Anchor shapes:** scales and ratios tuned on COCO miss long, thin or tiny objects. Check recall of the assignment on your data.
- **RoI alignment:** original Faster R-CNN used RoI pooling with quantized coordinates. RoIAlign removes that rounding and matters most for masks and small boxes.
- **Train and test proposals differ:** torchvision keeps 2000 RPN proposals in training and 1000 at test. Cutting them further trades recall for speed.
- **Stage count is not speed:** modern one-stage models can be heavier than light two-stage ones. Measure end-to-end latency including NMS.
- **Empty images:** with no ground truth, divide by $\max(1, N_{\mathrm{pos}})$ to avoid NaN.

**See:** [CNN Feature Pyramids and Multi-Scale Representations](cnns.md#cnn-feature-pyramids-and-multi-scale-representations) · [Class Imbalance](../01_classic_ml/ml_fundamentals.md#class-imbalance) · [Mask R-CNN, Mask2Former, and Query-Based Masks](segmentation.md#mask-r-cnn-mask2former-and-query-based-masks) · **Learn more:** [Faster R-CNN](https://arxiv.org/abs/1506.01497) · [Focal Loss / RetinaNet](https://arxiv.org/abs/1708.02002)

---

### DETR, Hungarian Matching, and Deformable Attention

**What:** DETR treats detection as set prediction: a fixed set of object queries is matched one-to-one to ground truth by the Hungarian algorithm, removing anchors and NMS. Deformable DETR attends only to a few learned sampling points around a reference point, speeding convergence and allowing multi-scale features.

**Why/When:** Modern query-based detectors and mask heads (DINO detector, Grounding DINO, Mask2Former).

**Key eq:** $N$ queries, assignment $\sigma_{\mathrm{match}}$ (a permutation), class probability $\hat p$, loss weights $\lambda_{L1} = 5$ and $\lambda_{\mathrm{GIoU}} = 2$:

```math
\hat\sigma_{\mathrm{match}} = \arg\min_{\sigma_{\mathrm{match}}} \sum_{i : c_i \neq \varnothing} \left[ -\hat p_{\sigma_{\mathrm{match}}(i)}(c_i) + \lambda_{L1} \Vert b_i - \hat b_{\sigma_{\mathrm{match}}(i)} \Vert_1 - \lambda_{\mathrm{GIoU}} \mathrm{GIoU}(b_i, \hat b_{\sigma_{\mathrm{match}}(i)}) \right]
```

**Example:**

```python
import torch, itertools
from torchvision import ops
gt = torch.tensor([[.2, .2, .2, .2], [.7, .7, .4, .4]])  # normalized cxcywh
pred = torch.tensor([[.7, .7, .4, .3], [.5, .5, .1, .1], [.2, .2, .2, .2]])
prob = torch.tensor([[.1, .8], [.3, .3], [.9, .05]])     # [queries, classes]
lab = torch.tensor([0, 1])
xy = lambda b: ops.box_convert(b, "cxcywh", "xyxy")
cost = -prob[:, lab] + 5 * torch.cdist(pred, gt, p=1) - 2 * ops.generalized_box_iou(xy(pred), xy(gt))
best = min(itertools.permutations(range(3), 2), key=lambda q: sum(cost[i, j] for j, i in enumerate(q)))
print(best, sorted(set(range(3)) - set(best)))  # (2, 0) [1]
```

**Gotchas & Edge Cases:**

- **Brute force is for tiny cases:** permutations explode factorially. Real code runs a Hungarian solver on the CPU with a detached cost matrix.
- **Match and loss differ:** the matching cost uses probabilities, while the training loss uses log-probabilities. Unmatched queries get the no-object class, down-weighted by 10.
- **Normalized coordinates:** L1 on pixel boxes would swamp the class term. Convert targets to `[0, 1]` `cxcywh`, and to `xyxy` for GIoU.
- **Query cap:** $N = 100$ limits detections per image in DETR. Crowded scenes need more queries.
- **Duplicates need self-attention:** one-to-one matching removes NMS only because decoder queries interact. Removing decoder self-attention brings duplicates back.
- **Slow convergence:** original DETR was trained for up to 500 epochs. Deformable DETR reported about 10 times fewer, with 4 sampling points per head and level by default.
- **Auxiliary losses:** DETR applies matching and loss at every decoder layer. Omitting them hurts training, and matching can differ between layers.
- **Padding masks:** batched images of different sizes need masks in encoder, decoder and sampling, or queries attend to padding.
- **Small objects:** single-scale stride-32 features limit DETR. Multi-scale deformable attention addresses this.

**See:** [Cross-Attention](../03_transformers/attention.md#cross-attention) · [Mask R-CNN, Mask2Former, and Query-Based Masks](segmentation.md#mask-r-cnn-mask2former-and-query-based-masks) · [Non-Maximum Suppression and Box Decoding](#non-maximum-suppression-and-box-decoding) · **Learn more:** [DETR](https://arxiv.org/abs/2005.12872) · [Deformable DETR](https://arxiv.org/abs/2010.04159)

---

### Open-Vocabulary Detection and Detection Metrics

**What:** Open-vocabulary detectors score regions against text embeddings instead of fixed class weights, so classes can be named at inference. COCO Average Precision (AP) matches predictions to ground truth at IoU thresholds, integrates precision over recall, and averages across classes and thresholds.

**Why/When:** Zero-shot labeling, grounding for robotics and agents, and every detector comparison.

**Key eq:** Query $q_i$ and text token $t_j$ give logit $z_{ij}$; COCO averages over $K$ classes, 10 IoU thresholds $\tau_{\mathrm{IoU}}$ (0.50 to 0.95) and 101 recall points:

$$
z_{ij} = q_i^\top t_j, \qquad \mathrm{AP} = \frac{1}{10 K} \sum_{k, \tau_{\mathrm{IoU}}} \frac{1}{101} \sum_{r \in \lbrace 0, 0.01, \ldots, 1 \rbrace} \max_{r' \ge r} \mathrm{prec}_{k, \tau_{\mathrm{IoU}}}(r')
$$

**Example:**

```python
import numpy as np
tp = np.array([1, 0, 1])                                 # detections sorted by score, 2 GT boxes
prec = np.cumsum(tp) / np.arange(1, 4)
rec = np.cumsum(tp) / 2
env = np.maximum.accumulate(prec[::-1])[::-1]
idx = np.searchsorted(rec, np.linspace(0, 1, 101), side="left")
print(rec.tolist(), env.round(3).tolist())  # [0.5, 0.5, 1.0] [1.0, 0.667, 0.667]
print(round(float(env[idx].mean()), 4))  # 0.835
q, t = np.array([[1.0, 0.0], [0.6, 0.8]]), np.array([[1.0, 0.0], [0.0, 1.0]])
print((q @ t.T).argmax(1).tolist())  # [0, 1]
```

**Gotchas & Edge Cases:**

- **mAP is ambiguous:** `AP50` (VOC-style, one threshold) is far higher than COCO `AP@[.5:.95]`. Always name the protocol.
- **One match per ground truth:** a second correct box on the same object is a false positive, so missing NMS lowers precision.
- **Score thresholds cap AP:** filtering at 0.5 before evaluation truncates the recall curve. Evaluate with a low threshold, then pick an operating point.
- **maxDets and area bins:** COCO keeps at most 100 detections per image and category, and splits small and large at $32^2$ and $96^2$ pixels. Dense datasets need other limits.
- **Crowd and ignore regions:** COCO `iscrowd` boxes are ignored rather than counted as errors. Custom evaluators often get this wrong.
- **Prompt wording changes results:** synonyms, separators and negative classes shift scores. Freeze the prompt list when comparing models.
- **Token limits and bleeding:** Grounding DINO caps text at 256 tokens and uses sub-sentence features so unrelated category names do not attend to each other.
- **Scores are not calibrated:** open-vocabulary similarities are not class probabilities across prompt sets. Tune thresholds per vocabulary.
- **Novel-class leakage:** pretraining captions may name the held-out classes, so zero-shot claims need the data sources checked.

**See:** [PR-AUC and Average Precision](../01_classic_ml/metrics.md#pr-auc-and-average-precision) · [Contrastive Learning and InfoNCE Loss](self_supervised.md#contrastive-learning-and-infonce-loss) · [Cross-Attention](../03_transformers/attention.md#cross-attention) · **Learn more:** [Grounding DINO](https://arxiv.org/abs/2303.05499)
