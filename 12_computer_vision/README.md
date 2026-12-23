# Computer Vision (`12_computer_vision/`)

> Scope: CNNs & multi-scale pyramids, Vision Transformers & 2D RoPE, object detection & Hungarian matching, segmentation & SAM, self-supervised learning (InfoNCE canonical, DINO/MAE/I-JEPA), and 3D geometry / NeRF / 3DGS. · **Prereqs:** [00_math/README.md](../00_math/README.md) · [02_deep_learning/README.md](../02_deep_learning/README.md) · [03_transformers/README.md](../03_transformers/README.md) · **Style Guide:** [STYLE.md](../STYLE.md)

## How These Topics Connect

```mermaid
flowchart LR
    CNN["cnns.md<br/>Conv, ResNet, ConvNeXt, FPN"]
    VIT["vision_transformers.md<br/>ViT, 2D RoPE, Swin, NaViT"]
    DET["detection.md<br/>IoU/CIoU, NMS, DETR"]
    SEG["segmentation.md<br/>U-Net, Mask2Former, SAM"]
    SSL["self_supervised.md<br/>InfoNCE, DINO, MAE, I-JEPA"]
    G3D["geometry_3d.md<br/>Pinhole, Epipolar, NeRF, 3DGS"]

    CNN -->|"Hybrid stem & FPN"| VIT
    CNN -->|"Multi-scale maps"| DET
    VIT -->|"Dense patch tokens"| SEG
    DET -->|"Box prompts & queries"| SEG
    SSL -->|"Frozen backbones"| VIT
    SSL -->|"Dense features"| SEG
    VIT -->|"Depth & pose features"| G3D
```

## Module Index & Locked Anchors

### [cnns.md](cnns.md)
[2D Convolutions, Stride, Padding, and Receptive Field](cnns.md#2d-convolutions-stride-padding-and-receptive-field) · [Depthwise Separable, Dilated, and Grouped Convolutions](cnns.md#depthwise-separable-dilated-and-grouped-convolutions) · [Pooling, Transposed Convolutions, and Checkerboard Artifacts](cnns.md#pooling-transposed-convolutions-and-checkerboard-artifacts) · [ResNet, Bottlenecks, and Inductive Biases](cnns.md#resnet-bottlenecks-and-inductive-biases) · [Modern ConvNets and ConvNeXt Design](cnns.md#modern-convnets-and-convnext-design) · [CNN Feature Pyramids and Multi-Scale Representations](cnns.md#cnn-feature-pyramids-and-multi-scale-representations)

### [vision_transformers.md](vision_transformers.md)
[Patch Embeddings and Standard ViT Architecture](vision_transformers.md#patch-embeddings-and-standard-vit-architecture) · [2D Positional Embeddings, Interpolation, and 2D RoPE](vision_transformers.md#2d-positional-embeddings-interpolation-and-2d-rope) · [Hierarchical Vision Transformers and Window Attention](vision_transformers.md#hierarchical-vision-transformers-and-window-attention) · [Dynamic Resolution, NaViT, and Register Tokens](vision_transformers.md#dynamic-resolution-navit-and-register-tokens) · [Hybrid Conv-Transformer Backbones and Attention Pooling](vision_transformers.md#hybrid-conv-transformer-backbones-and-attention-pooling)

### [detection.md](detection.md)
[Bounding Boxes, IoU, GIoU, and CIoU Losses](detection.md#bounding-boxes-iou-giou-and-ciou-losses) · [Non-Maximum Suppression and Box Decoding](detection.md#non-maximum-suppression-and-box-decoding) · [Two-Stage vs One-Stage Detectors](detection.md#two-stage-vs-one-stage-detectors) · [DETR, Hungarian Matching, and Deformable Attention](detection.md#detr-hungarian-matching-and-deformable-attention) · [Open-Vocabulary Detection and Detection Metrics](detection.md#open-vocabulary-detection-and-detection-metrics)

### [segmentation.md](segmentation.md)
[Semantic, Instance, and Panoptic Segmentation](segmentation.md#semantic-instance-and-panoptic-segmentation) · [U-Net, Skip Connections, and Dense Decoders](segmentation.md#u-net-skip-connections-and-dense-decoders) · [Segmentation Losses and Class Imbalance](segmentation.md#segmentation-losses-and-class-imbalance) · [Mask R-CNN, Mask2Former, and Query-Based Masks](segmentation.md#mask-r-cnn-mask2former-and-query-based-masks) · [Promptable Segmentation and SAM Architecture](segmentation.md#promptable-segmentation-and-sam-architecture)

### [self_supervised.md](self_supervised.md)
[Contrastive Learning and InfoNCE Loss](self_supervised.md#contrastive-learning-and-infonce-loss) · [SimCLR, MoCo, and Augmentation Invariance](self_supervised.md#simclr-moco-and-augmentation-invariance) · [Non-Contrastive Self-Distillation with BYOL and DINO](self_supervised.md#non-contrastive-self-distillation-with-byol-and-dino) · [Masked Image Modeling and MAE](self_supervised.md#masked-image-modeling-and-mae) · [Joint-Embedding Predictive Architectures and I-JEPA](self_supervised.md#joint-embedding-predictive-architectures-and-i-jepa) · [Representation Collapse, Linear Probing, and kNN Eval](self_supervised.md#representation-collapse-linear-probing-and-knn-eval)

### [geometry_3d.md](geometry_3d.md)
[Pinhole Camera Model, Intrinsics, and Extrinsics](geometry_3d.md#pinhole-camera-model-intrinsics-and-extrinsics) · [Epipolar Geometry, Triangulation, and PnP](geometry_3d.md#epipolar-geometry-triangulation-and-pnp) · [Monocular Depth Estimation and Point Clouds](geometry_3d.md#monocular-depth-estimation-and-point-clouds) · [Neural Radiance Fields and Volume Rendering](geometry_3d.md#neural-radiance-fields-and-volume-rendering) · [3D Gaussian Splatting and Differentiable Rasterization](geometry_3d.md#3d-gaussian-splatting-and-differentiable-rasterization)

---

## Cross-Cutting Computer Vision Gotchas

- **Channel layout and color order silently corrupt vision pipelines:** PyTorch expects `[B, C, H, W]` RGB floats in `[0, 1]` before ImageNet normalization, whereas OpenCV loads `[H, W, C]` BGR `uint8` in `[0, 255]` — swapping BGR/RGB or omitting scaling compiles cleanly and tanks accuracy.
- **Theoretical receptive field overstates effective reach:** Effective receptive fields follow a Gaussian concentrated near the center, far smaller than the nominal box size; check stride stacks and dilation gridding before blaming capacity.
- **Transposed convolution checkerboard artifacts stem from uneven overlap:** Whenever kernel size is not divisible by stride, overlapping writes produce periodic grids; prefer bilinear/nearest resize followed by a regular convolution.
- **Box format and coordinate conventions break IoU and NMS silently:** Mixing `[x1, y1, x2, y2]` vs `[cx, cy, w, h]` vs `[x, y, w, h]`, normalized vs pixel units, or inclusive `+1` width quirks breaks loss and mAP computations.
- **Plain IoU gives zero gradient on disjoint boxes:** Predicted boxes with zero overlap never learn how far to move; use GIoU, DIoU, or CIoU losses to preserve informative gradients at every distance.
- **Self-supervised encoders collapse without asymmetry or variance pressure:** Constant embeddings trivially minimize alignment loss — prevent collapse with large-batch negatives (InfoNCE), predictor + stop-grad EMA (BYOL), centering + sharpening (DINO), or a stop-grad EMA target encoder + predictor asymmetry (I-JEPA); MAE sidesteps collapse because its pixel targets are fixed, not learned.
- **Camera convention mismatches flip 3D geometry upside down:** OpenCV (`+X` right, `+Y` down, `+Z` forward), OpenGL/NeRF (`+Y` up, `-Z` forward), and robotics frames (`+Z` up) disagree on axis signs and world-to-camera vs camera-to-world extrinsics — test reprojection error on known points first.
- **Pixel-average accuracy hides vanishing minority classes:** In segmentation where background covers 95%+ of pixels, cross-entropy alone can collapse toward all background; track mIoU/Dice/PQ and inspect class-wise confusion.
- **ViT artifact tokens corrupt dense features:** In some large ViTs (e.g., DINOv2) without register tokens, high-norm background patches absorb global information, degrading segmentation and depth probing even when ImageNet top-1 looks unchanged.

**Learn more:** [ResNet (arXiv:1512.03385)](https://arxiv.org/abs/1512.03385) · [ViT (arXiv:2010.11929)](https://arxiv.org/abs/2010.11929) · [Swin Transformer (arXiv:2103.14030)](https://arxiv.org/abs/2103.14030) · [DETR (arXiv:2005.12872)](https://arxiv.org/abs/2005.12872) · [SAM (arXiv:2304.02643)](https://arxiv.org/abs/2304.02643) · [SimCLR (arXiv:2002.05709)](https://arxiv.org/abs/2002.05709) · [DINOv2 (arXiv:2304.07193)](https://arxiv.org/abs/2304.07193) · [MAE (arXiv:2111.06377)](https://arxiv.org/abs/2111.06377) · [NeRF (arXiv:2003.08934)](https://arxiv.org/abs/2003.08934) · [3D Gaussian Splatting (arXiv:2308.04079)](https://arxiv.org/abs/2308.04079)
