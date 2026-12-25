# VLM Tasks and Evaluation
> Scope: visual grounding and GUI agents, document OCR and charts, multimodal hallucination, spatial and compositional blind spots, VLM benchmark design and hygiene · **Related:** [contrastive_vl.md](contrastive_vl.md) · [vlm_architectures.md](vlm_architectures.md) · [detection.md](../12_computer_vision/detection.md) · [eval_design.md](../09_evaluation/eval_design.md) · **Source:** primary papers linked in each card

### Visual Grounding, Referring Expressions, and GUI Agents

**What:** Grounding links words to image locations. Referring-expression comprehension returns the box of one described object, grounded captioning places boxes inside text, and GUI grounding turns an instruction into a click point. Most VLMs write coordinates as text or special tokens.

**Why/When:** Computer-use agents, robot pick targets, field extraction from forms, and checking whether an answer looked at the right region.

**Key eq:** Image of $W \times H$ pixels, $B$ coordinate bins (often 1000), pixel coordinate $x$, predicted bin $\tilde x$, decoded pixel $\hat x$ (left bin edge); the vertical axis uses $H$ instead of $W$. A click hits when it lies inside the target box:

$$
\tilde x = \min\left( B - 1, \left\lfloor \frac{B x}{W} \right\rfloor \right), \qquad \hat x = \frac{\tilde x W}{B}, \qquad \mathrm{hit} = \mathbf{1}[ x_1 \le \hat x \le x_2 \land y_1 \le \hat y \le y_2 ]
$$

**Example:**

```python
W, H, B = 1920, 1080, 1000                         # screenshot size, coordinate bins
box = (1500, 40, 1560, 80)                         # button in pixels: x1, y1, x2, y2
out = [min(B - 1, v * B // s) for v, s in zip(box, (W, H, W, H))]
print(out)  # [781, 37, 812, 74]
def click(b, order):                               # box in [0, 1000) -> center in pixels
    x1, y1, x2, y2 = b if order == "xyxy" else (b[1], b[0], b[3], b[2])
    return round((x1 + x2) / 2 * W / B), round((y1 + y2) / 2 * H / B)
hit = lambda p: box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]
print(click(out, "xyxy"), hit(click(out, "xyxy")))  # (1529, 60) True
print(click(out, "yxyx"), hit(click(out, "yxyx")))  # (107, 860) False
print([W / bins for bins in (1000, 100, 32)])  # [1.92, 19.2, 60.0]
```

**Gotchas & Edge Cases:**

- **Axis order passes every format check:** models and APIs use both `[x1, y1, x2, y2]` and `[y1, x1, y2, x2]`. In the example the swapped reading clicks (107, 860) instead of (1529, 60). Test with an object far from the diagonal.
- **Range mix-ups drift to the top left:** values in `[0, 1000)` executed as pixels shift every click toward the top-left corner on screens larger than 1000 px, and `[0, 1]` values all hit the corner itself. Write the convention into the prompt, the parser and the dataset notes.
- **Know which image the numbers refer to:** models that output pixels usually mean the resized or padded input. Subtract the padding, then divide by the scale, separately for x and y when the aspect ratio changed.
- **Coarse bins miss small targets:** on a 1,920 px wide screen, 1,000 bins step by 1.92 px, two-decimal fractions by 19.2 px and Kosmos-2's 32 bins by 60 px. A 16 px icon needs the first option. Flooring also pulls left-edge decodes toward the top left by half a bin on average, 30 px at 32 bins, so decode to bin centers as Kosmos-2 does.
- **Screens have two pixel units:** with a display scale of 2, screenshots are in physical pixels while click APIs often expect logical points. Ignoring the factor doubles every coordinate.
- **Click accuracy and IoU are different tests:** ScreenSpot counts a point inside the target box, while referring-expression scoring usually needs an IoU above 0.5. A 20 px icon box shifted by 5 px on both axes has IoU 0.391, yet its center still hits.
- **Low resolution removes the target:** a 16 px icon in a 1,920 px screenshot is 2.8 px wide after resizing to 336. No prompt recovers it; use tiling or a crop-and-zoom step.
- **Report parse failures separately:** a regex that takes the first four numbers also picks up the 2 and the 10 in "Step 2 of 10". Count unparseable outputs as wrong and log their rate.
- **Absent targets still get a box:** a model trained only on positive examples boxes something for "click Save" on a page without that button. Include negative prompts and allow an abstain answer.
- **Token loss ignores distance:** with one token per coordinate, cross-entropy punishes 782 and 120 equally when the answer is 781. Evaluate in pixels, and consider an IoU or distance reward when fine-tuning.

**See:** [Bounding Boxes, IoU, GIoU, and CIoU Losses](../12_computer_vision/detection.md#bounding-boxes-iou-giou-and-ciou-losses) · [Open-Vocabulary Detection and Detection Metrics](../12_computer_vision/detection.md#open-vocabulary-detection-and-detection-metrics) · [Coding, Web, OS, and Tool-Use Benchmarks](../10_agentic_ai/environments_benchmarks.md#coding-web-os-and-tool-use-benchmarks) · [Robotics and Embodied AI](../15_robotics_embodied/README.md) · **Learn more:** [SeeClick and ScreenSpot](https://arxiv.org/abs/2401.10935) · [Kosmos-2](https://arxiv.org/abs/2306.14824)

---

### Document OCR, Charts, and Structured Visual Parsing

**What:** These tasks read text and structure from pages, forms, tables and plots, then answer a question or emit Markdown, HTML or JSON. Metrics have to forgive small transcription noise in words while still punishing wrong numbers.

**Why/When:** Invoice and form extraction, document ingestion for RAG, chart question answering and math problems with figures.

**Key eq:** ANLS averages the best normalized edit similarity over accepted answers $a_{ij}$ for prediction $o_i$ and drops anything at distance 0.5 or more. Relaxed accuracy accepts a number $\hat v$ within 5% of the gold value $v$:

$$
\mathrm{ANLS} = \frac{1}{N} \sum_{i=1}^{N} \max_j (1 - d_{ij}) \mathbf{1}[ d_{ij} \lt 0.5 ], \qquad d_{ij} = \frac{\mathrm{Lev}(a_{ij}, o_i)}{\max(\lvert a_{ij} \rvert, \lvert o_i \rvert)}, \qquad \lvert \hat v - v \rvert \le 0.05 \lvert v \rvert
$$

**Example:**

```python
from functools import lru_cache
@lru_cache(None)
def lev(a, b):                                     # Levenshtein edit distance
    if not a or not b: return len(a) + len(b)
    return min(lev(a[1:], b) + 1, lev(a, b[1:]) + 1, lev(a[1:], b[1:]) + (a[0] != b[0]))
def anls(pred, golds, cut=0.5):
    d = min(lev(pred.lower(), g.lower()) / max(len(pred), len(g), 1) for g in golds)
    return round(1 - d, 3) if d < cut else 0.0
print(anls("Acme Crop", ["Acme Corp", "Acme Corporation"]), anls("no", ["yes"]))  # 0.778 0.0
print(anls("$1,250.00", ["$7,250.00"]))  # 0.889
relaxed = lambda pred, gold: abs(pred - gold) <= 0.05 * abs(gold)
print(relaxed(2015, 2010), relaxed(94, 100), relaxed(0.01, 0))  # True False False
```

**Gotchas & Edge Cases:**

- **ANLS forgives wrong amounts:** reading `$7,250.00` as `$1,250.00` scores 0.889, because only one of nine characters differs. Score totals, dates and IDs with exact match.
- **Relaxed accuracy forgives wrong years:** 2015 passes for 2010 under a 5% tolerance. Treat years and category labels as exact.
- **Zero has no tolerance:** 5% of 0 is 0, so 0.01 fails, and dividing by the gold value crashes. Add an absolute tolerance tied to the axis scale.
- **Normalization decides scores:** currency signs, thousands separators, `25%` against `0.25` and locale formats such as `1.250,00` all flip an exact match. Apply the same published rules to prediction and gold.
- **Check pixel height before blaming the model:** 10 pt text scanned at 200 dpi is 27.8 px tall, but only about 4.2 px once a 2,200 px page is shrunk to 336. Raise resolution before changing prompts.
- **Fluent errors replace garbled ones:** classical OCR returns visible garbage on a blurred word, while a VLM writes a plausible one. Verify with checksums, totals that must add up, or a second reader.
- **Reading order is a separate skill:** every character of a multi-column page can be right and still come out in the wrong order. Page-level edit distance then punishes good transcription, so score order separately.
- **Markdown tables cannot express merged cells:** row and column spans disappear. Ask for HTML or JSON with spans, and compare cells by position and content instead of raw strings.
- **Unlabeled charts need estimation:** values come from axis positions, so log scales, dual axes and truncated baselines cause systematic errors. Judge the error against the axis range.
- **Valid JSON can hold invented values:** constrained decoding guarantees syntax only. Allow `null` for missing fields, and test on pages where the field is absent.

**See:** [High-Resolution Tiling, AnyRes, and Native-Resolution VLMs](vlm_architectures.md#high-resolution-tiling-anyres-and-native-resolution-vlms) · [Exact Match, Normalization, and N-Gram Metrics](../09_evaluation/gen_retrieval_metrics.md#exact-match-normalization-and-n-gram-metrics) · [Chunking Strategies and Document Parsing](../10_agentic_ai/rag.md#chunking-strategies-and-document-parsing) · **Learn more:** [DocVQA](https://arxiv.org/abs/2007.00398) · [ST-VQA (ANLS)](https://arxiv.org/abs/1905.13648) · [ChartQA](https://arxiv.org/abs/2203.10244) · [MathVista](https://arxiv.org/abs/2310.02255)

---

### Multimodal Hallucination and Language-Prior Dominance

**What:** A VLM hallucinates when its answer contradicts the image or adds content that is not there. A common cause is language-prior dominance: the text model's expectations outweigh weak visual evidence. Tests ask about absent objects, or edit the image and check whether the answer changes.

**Why/When:** Captioning, medical or inspection reports, accessibility tools, and any agent that acts on what it claims to see.

**Key eq:** Visual contrastive decoding with image $v$, noised image $v'$, prompt $x$ and strength $\alpha_{\mathrm{vcd}}$. Only tokens with $p(y \mid v, x) \ge \beta_{\mathrm{vcd}} \max_u p(u \mid v, x)$ stay eligible:

$$
p_{\mathrm{vcd}}(y) = \mathrm{softmax}\left( (1 + \alpha_{\mathrm{vcd}}) \mathrm{logit}(y \mid v, x) - \alpha_{\mathrm{vcd}} \mathrm{logit}(y \mid v', x) \right)
$$

**Example:**

```python
import torch
y = torch.tensor([1, 0, 1, 0, 1, 0])               # POPE style: half the asked objects are present
p = torch.ones(6, dtype=torch.long)                # a model that always answers yes
prec, rec = (p & y).sum() / p.sum(), (p & y).sum() / y.sum()
scores = ((p == y).float().mean(), prec, rec, 2 * prec * rec / (prec + rec), p.float().mean())
print([round(v.item(), 3) for v in scores])  # [0.5, 0.5, 1.0, 0.667, 1.0]
clean = torch.tensor([2.0, 1.8, -2.0])             # logits with the image: chair, lamp, zebra
noisy = torch.tensor([2.2, 0.6, -9.0])             # logits with a noised image
vcd, prob = 2 * clean - noisy, clean.softmax(0)    # contrast strength 1
masked = vcd.masked_fill(prob < 0.1 * prob.max(), -torch.inf)           # plausibility cutoff 0.1
print(clean.argmax().item(), vcd.argmax().item(), masked.argmax().item())  # 0 2 1
```

**Gotchas & Edge Cases:**

- **Always answering yes looks decent:** on a balanced set it reaches accuracy 0.5, recall 1.0 and F1 0.667. The last value in the example, a yes ratio of 1.0 instead of 0.5, gives it away. Report that ratio next to F1.
- **Random absent objects are easy:** POPE also samples popular objects and adversarial ones that often appear together with objects in the image. Report all three settings, because the adversarial one exposes the language prior.
- **Passing POPE does not mean clean captions:** answering one yes/no question is easier than writing a paragraph without inventing anything. Check long outputs claim by claim as well.
- **Caption metrics move with the prompt:** the POPE authors found that changing the instruction can double a model's CHAIR score and reorder models. Fix the instruction and the caption length before comparing.
- **VCD needs its plausibility mask:** without it the example picks `zebra`, an unlikely word that wins only because noise makes it even less likely. With the mask the answer moves from `chair` to `lamp`.
- **VCD doubles decoding cost:** every token needs a second forward pass and a second KV cache, plus logits that hosted APIs rarely expose. With too little noise both passes agree and nothing changes.
- **Swap the image to find the prior:** ask the same question with a blank, unrelated or edited image. If the answer stays the same, it came from the text. HallusionBench builds such pairs by editing figures.
- **Pair accuracy is a different scale:** HallusionBench's question-pair accuracy counts a question only if it is answered correctly on every image variant. It is usually far below per-question accuracy, so never compare the two.
- **Ground truth can be incomplete:** an object that is visible but not annotated counts as absent. Inspect a sample of false positives before blaming the model.
- **Training data teaches yes:** many instruction sets ask mostly about things that are present. Add questions about absent objects, answered "no", before reaching for decoding tricks.

**See:** [Hallucination Taxonomy and Causes](../04_llm_training/hallucination_safety.md#hallucination-taxonomy-and-causes) · [Repetition Penalties and Contrastive Decoding](../04_llm_training/decoding.md#repetition-penalties-and-contrastive-decoding) · [Precision, Recall, and F1](../01_classic_ml/metrics.md#precision-recall-and-f1) · **Learn more:** [POPE](https://arxiv.org/abs/2305.10355) · [HallusionBench](https://arxiv.org/abs/2310.14566) · [Visual Contrastive Decoding](https://arxiv.org/abs/2311.16922)

---

### Spatial Reasoning and Compositional Vision Blind Spots

**What:** VLMs often miss precise visual structure: left or right, orientation, counts, and which attribute belongs to which object. Part of the cause is upstream. CLIP-style encoders can give clearly different images almost the same embedding, so the language model may never receive the difference.

**Why/When:** Robotics, driving scenes, GUI use and diagrams. MMVP tests it with image pairs that CLIP embeds almost identically despite clear visual differences, What'sUp with controlled photos in which only the placement of an object changes.

**Key eq:** MMVP collects pairs $(I_a, I_b)$ that a CLIP encoder confuses and DINOv2 separates. Its pair accuracy $A_{\mathrm{pair}}$ over $P$ pairs gives credit only if both questions $q_{p,1}, q_{p,2}$ of pair $p$ are answered correctly:

$$
\cos_{\mathrm{CLIP}}(I_a, I_b) \gt 0.95, \qquad \cos_{\mathrm{DINOv2}}(I_a, I_b) \lt 0.6, \qquad A_{\mathrm{pair}} = \frac{1}{P} \sum_{p=1}^{P} \mathbf{1}[ q_{p,1} \land q_{p,2} ]
$$

**Example:**

```python
from itertools import product
gold = ["left", "right", "on", "under"]            # four photos of the same two objects
def score(pred):                                   # single photos, opposite pairs, whole set
    ok = [p == g for p, g in zip(pred, gold)]
    return sum(ok) / 4, (all(ok[:2]) + all(ok[2:])) / 2, float(all(ok))
print(score(["left"] * 4))  # (0.25, 0.0, 0.0)
runs = [score(p) for p in product(gold, repeat=4)]                      # uniform random guessing
print([round(sum(r[k] for r in runs) / len(runs), 4) for k in range(3)])  # [0.25, 0.0625, 0.0039]
flip = {"left": "right", "right": "left"}          # a mirrored photo needs a new label
print([flip.get(g, g) for g in gold])  # ['right', 'left', 'on', 'under']
```

**Gotchas & Edge Cases:**

- **Single-question accuracy rewards a constant answer:** always saying "left" scores 25% on the photos of the example and 0% on pairs and sets. Report pair or set accuracy.
- **Chance depends on the protocol:** guessing among four options gives 25% per photo, 6.25% per pair and 0.39% per set of four. MMVP pairs have two options per question, so their chance level is 25%.
- **Left of whom:** the left hand of a person facing the camera is on the viewer's right, and web captions mix both frames. State the reference frame in the question and in the labels.
- **Mirroring changes the label:** random horizontal flips turn "left of" into "right of" and reverse written text. Swap the words as in the example, or disable flips for spatial data.
- **Captions rarely teach relations:** What'sUp found common spatial prepositions in under 0.2% of LAION-2B captions, where they can also be ambiguous. Add targeted relation data or hard negatives instead of more of the same captions.
- **Scale fixes few of these patterns:** of MMVP's nine visual patterns, larger networks and more data helped CLIP models only on color and appearance, and on state and condition. ImageNet accuracy was not a reliable predictor either.
- **Find the weak component first:** train a linear probe on frozen encoder features. If the probe solves the task and the VLM does not, look at the connector or the LLM instead of the encoder.
- **Extra encoders have a cost:** adding DINOv2 features to CLIP features improved grounding in MMVP but weakened instruction following. Interleaving both token streams kept that ability and doubles the visual tokens.
- **Flat cues can imitate 3D reasoning:** objects lower in the frame are usually closer, so a model can guess depth without understanding the scene. Include counterexamples such as shelves and views from above.
- **Counting needs evidence, not only a number:** ask for one point or box per object and count those. The total becomes checkable, and missed or doubled objects become visible.

**See:** [Image-Text Retrieval, Hard Negatives, and Compositional Limits](contrastive_vl.md#image-text-retrieval-hard-negatives-and-compositional-limits) · [Non-Contrastive Self-Distillation with BYOL and DINO](../12_computer_vision/self_supervised.md#non-contrastive-self-distillation-with-byol-and-dino) · [Robotics and Embodied AI](../15_robotics_embodied/README.md) · **Learn more:** [MMVP](https://arxiv.org/abs/2401.06209) · [What'sUp](https://arxiv.org/abs/2310.19785)

---

### VLM Benchmark Design, Contamination, and Evaluation Hygiene

**What:** A VLM benchmark should measure seeing, not guessing. Standard controls are a run without images, a run of the text-only base model, shuffled options and confidence intervals. MMStar turns the first two into a multimodal gain and a multimodal leakage score.

**Why/When:** Before trusting a leaderboard difference or choosing a model by MMMU-style scores. General contamination theory has its own canonical card, linked below.

**Key eq:** Accuracy with images $S_v$, the same model without images $S_{wv}$, its base LLM without images $S_t$; approximate 95% interval for accuracy $\hat p$ on $n$ questions:

$$
\mathrm{MG} = S_v - S_{wv}, \qquad \mathrm{ML} = \max(0, S_{wv} - S_t), \qquad \hat p \pm 1.96 \sqrt{\frac{\hat p (1 - \hat p)}{n}}
$$

**Example:**

```python
import math
s_v, s_wv, s_t = 44.8, 43.6, 25.7                  # Sphinx-X-MoE on MMMU, reported by MMStar
print(round(s_v - s_wv, 1), round(max(0, s_wv - s_t), 1))  # 1.2 17.9
half = lambda n, p=0.5: round(196 * math.sqrt(p * (1 - p) / n), 1)      # 95% half-width, points
print([half(n) for n in (30, 900, 1500, 10500)])  # [17.9, 3.3, 2.5, 1.0]
def circular(model, options, gold):                # must be right under every rotation
    turns = [options[k:] + options[:k] for k in range(len(options))]
    return all(o[model(o)] == gold for o in turns)
opts = ["cat", "dog", "cow", "fox"]
always_a, knows = lambda o: 0, lambda o: o.index("cat")
print(circular(always_a, opts, "cat"), circular(knows, opts, "cat"))  # False True
```

**Gotchas & Edge Cases:**

- **The real floor is the run without images:** random choice gets 22.1% on MMMU validation, but GeminiPro reached 42.9% without seeing any image. Publish the image-free score beside the headline.
- **A high score can hide a tiny visual contribution:** the model in the example scores 44.8 with images and 43.6 without, so seeing adds 1.2 points. It beats its own base LLM by 17.9 points while blind, which MMStar reads as leaked benchmark data.
- **Some items never needed the image:** at least six of eight LLMs answered 57.2% of ScienceQA and 46.2% of AI2D samples without it, according to MMStar. Filter such items before measuring vision.
- **Option position leaks points:** models often prefer certain letters. Shuffle the options, or count an item only if it is right under every rotation, which costs one run per option (MMBench's CircularEval).
- **Validation sets are small:** the 95% half-width is 3.3 points at 900 questions and 17.9 at 30, the size of one MMMU validation subject. Compare models on the same items with a paired test.
- **Unparseable answers may still earn points:** MMMU's official scorer picks a random option when it finds no valid choice, and MathVista uses an LLM to extract answers. Report extraction failures, and do not compare scores from different parsers.
- **Text deduplication misses image leaks:** the same figure can return cropped, resized or recompressed with a new question. Compare perceptual hashes or image embeddings too.
- **Resolution is a hidden hyperparameter:** one checkpoint gives different scores at different tile or pixel limits. Report visual tokens per image, prompt and decoding settings with every number.
- **Subset and full test are different exams:** MathVista has 6,141 examples, split into a 1,000-example `testmini` and a test part whose 5,141 labels are withheld. Name the split you report.
- **A judge that cannot see rewards fluency:** a text-only LLM judge cannot check visual claims and may prefer confident prose. Give it reference answers, or use a multimodal judge audited by humans.

**See:** [Benchmark Contamination and Data Leakage](../09_evaluation/eval_design.md#benchmark-contamination-and-data-leakage) · [Statistical Power, Sample Sizing, and Confidence Intervals](../09_evaluation/eval_design.md#statistical-power-sample-sizing-and-confidence-intervals) · [Judge Biases and Debiasing Protocols](../09_evaluation/llm_as_judge.md#judge-biases-and-debiasing-protocols) · **Learn more:** [MMMU](https://arxiv.org/abs/2311.16502) · [MMStar](https://arxiv.org/abs/2403.20330) · [MMBench](https://arxiv.org/abs/2307.06281) · [MathVista](https://arxiv.org/abs/2310.02255)
