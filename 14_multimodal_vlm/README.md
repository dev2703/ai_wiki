# Multimodal & Vision-Language Models (`14_multimodal_vlm/`)

> Scope: contrastive vision-language pretraining (CLIP, SigLIP, modality gap, compositionality), VLM architectures (projectors, AnyRes/native-res tiling, cross-attention vs early fusion, video tokenization, unified models), and VLM tasks/evaluation (grounding, GUI agents, OCR/DocVQA, hallucination, spatial blind spots). · **Prereqs:** [03_transformers/README.md](../03_transformers/README.md) · [12_computer_vision/README.md](../12_computer_vision/README.md) · [09_evaluation/README.md](../09_evaluation/README.md) · **Style Guide:** [STYLE.md](../STYLE.md)

## How These Topics Connect

```mermaid
flowchart LR
    CV["12_computer_vision/<br/>ViT, DINOv2, InfoNCE"]
    CL["contrastive_vl.md<br/>CLIP, SigLIP, Modality Gap"]
    ARC["vlm_architectures.md<br/>Projectors, AnyRes, Video"]
    EV["vlm_tasks_eval.md<br/>Grounding, OCR, Hallucination"]
    ROB["15_robotics_embodied/<br/>VLAs & Grounding"]

    CV -->|"Visual backbone & InfoNCE"| CL
    CL -->|"Aligned vision encoder"| ARC
    ARC -->|"Token budget & resolution"| EV
    ARC -->|"VLM backbone"| ROB
    EV -->|"Spatial & grounding evals"| ROB
```

## Module Index & Locked Anchors

### [contrastive_vl.md](contrastive_vl.md)
[CLIP Dual-Encoder Contrastive Pretraining](contrastive_vl.md#clip-dual-encoder-contrastive-pretraining) · [SigLIP Sigmoid Pairwise Contrastive Loss](contrastive_vl.md#siglip-sigmoid-pairwise-contrastive-loss) · [Zero-Shot Classification, Prompt Ensembling, and Modality Gap](contrastive_vl.md#zero-shot-classification-prompt-ensembling-and-modality-gap) · [Image-Text Retrieval, Hard Negatives, and Compositional Limits](contrastive_vl.md#image-text-retrieval-hard-negatives-and-compositional-limits) · [Web-Scale Caption Data Curation and Scaling Laws](contrastive_vl.md#web-scale-caption-data-curation-and-scaling-laws)

### [vlm_architectures.md](vlm_architectures.md)
[Vision-Language Connectors and Projector Designs](vlm_architectures.md#vision-language-connectors-and-projector-designs) · [High-Resolution Tiling, AnyRes, and Native-Resolution VLMs](vlm_architectures.md#high-resolution-tiling-anyres-and-native-resolution-vlms) · [Cross-Attention vs Decoder-Only Early Fusion VLMs](vlm_architectures.md#cross-attention-vs-decoder-only-early-fusion-vlms) · [Video Tokenization, Frame Sampling, and Temporal Encoding](vlm_architectures.md#video-tokenization-frame-sampling-and-temporal-encoding) · [Unified Multimodal Understanding and Generation](vlm_architectures.md#unified-multimodal-understanding-and-generation) · [VLM Training Stages and Multimodal Data Mixing](vlm_architectures.md#vlm-training-stages-and-multimodal-data-mixing)

### [vlm_tasks_eval.md](vlm_tasks_eval.md)
[Visual Grounding, Referring Expressions, and GUI Agents](vlm_tasks_eval.md#visual-grounding-referring-expressions-and-gui-agents) · [Document OCR, Charts, and Structured Visual Parsing](vlm_tasks_eval.md#document-ocr-charts-and-structured-visual-parsing) · [Multimodal Hallucination and Language-Prior Dominance](vlm_tasks_eval.md#multimodal-hallucination-and-language-prior-dominance) · [Spatial Reasoning and Compositional Vision Blind Spots](vlm_tasks_eval.md#spatial-reasoning-and-compositional-vision-blind-spots) · [VLM Benchmark Design, Contamination, and Evaluation Hygiene](vlm_tasks_eval.md#vlm-benchmark-design-contamination-and-evaluation-hygiene)

---

## Cross-Cutting Multimodal & VLM Gotchas

- **Dual-encoder embeddings sit in disjoint cones (modality gap):** Even after training, normalized image and text vectors cluster apart on the hypersphere — matching CLIP pairs typically score only around 0.2 to 0.3, not 0.9, so compare relative rankings or calibrated logits rather than uncalibrated cosine thresholds.
- **SigLIP drops the global softmax, not the need for a well-set scale and bias:** Each pair has its own loss, so devices can pass text chunks around instead of all-gathering for one $N \times N$ softmax, but they must still exchange embeddings to see every negative. Start the bias at $-10$ (logits $e^{t} x^{\top} y + b$); at zero, every pair starts near loss $\ln 2$. Do not copy CLIP's scale cap of 100: SigLIP's pseudocode has none, and released SigLIP checkpoints learned scales of about 110 to 117.
- **CLIP behaves like a bag of objects on relations:** Global contrastive training struggles with attribute binding, word order, and negation (`"horse eating grass"` vs `"grass eating horse"`); verify compositional grounding explicitly instead of trusting zero-shot ImageNet accuracy.
- **Fixed low-res resizing silently destroys OCR and GUI precision:** Squashing a 1080p screenshot or dense chart into `224x224` or `336x336` makes small text unreadable; use dynamic tiling (AnyRes) or native-resolution encoders with 2D positional encoding and track visual token count.
- **Unfrozen LLM + random projector destabilizes early alignment:** Backpropagating through a randomly initialized vision-to-language MLP corrupts pretrained LLM weights; keep the LLM frozen until the projector is aligned (LLaVA first trains the projector alone, InternVL 1.5 the projector plus the vision encoder).
- **Language priors override faint visual evidence:** Autoregressive VLMs routinely answer `"yes"` or guess frequent co-occurring objects (`"table"` → `"chair"`) without reading the image; measure object hallucination (e.g., POPE) and test with counterfactual or swapped images.
- **Coordinate conventions break grounding and GUI clicks:** Mixing normalized `[0, 1]`, `[0, 1000)`, and raw pixel coordinates — or `[y1, x1, y2, x2]` vs `[x1, y1, x2, y2]` — passes format checks while clicking the wrong quadrant.
- **Blind baselines need two controls:** Run the VLM itself without images as well as its text-only base LLM. In MMStar's Sphinx-X-MoE example the base LLM scores 25.7 on MMMU against 44.8 for the VLM, which looks healthy, yet the VLM without images already reaches 43.6 — the image adds only 1.2 points, and the 17.9-point blind lead over the base LLM points to leaked benchmark data.

**Learn more:** [CLIP (arXiv:2103.00020)](https://arxiv.org/abs/2103.00020) · [SigLIP (arXiv:2303.15343)](https://arxiv.org/abs/2303.15343) · [LLaVA (arXiv:2304.08485)](https://arxiv.org/abs/2304.08485) · [BLIP-2 (arXiv:2301.12597)](https://arxiv.org/abs/2301.12597) · [Flamingo (arXiv:2204.14198)](https://arxiv.org/abs/2204.14198) · [Qwen2-VL (arXiv:2409.12191)](https://arxiv.org/abs/2409.12191) · [POPE (arXiv:2305.10355)](https://arxiv.org/abs/2305.10355) · [MMMU (arXiv:2311.16502)](https://arxiv.org/abs/2311.16502)
