# LLM Training, Adaptation & Inference Methods (`04_llm_training/`)

> Scope: pretraining & scaling laws, SFT, PEFT (LoRA/QLoRA/DoRA), prompting, decoding, compression & distillation, and hallucination & safety — with PyTorch/serving gotchas. · **Prereqs:** [00_math/README.md](../00_math/README.md) · [02_deep_learning/README.md](../02_deep_learning/README.md) · [03_transformers/README.md](../03_transformers/README.md) · **Style Guide:** [STYLE.md](../STYLE.md) · **Source:** HG Part I–II + broader LLM

## How These Topics Connect

```mermaid
flowchart LR
    PT["pretraining_scaling.md<br/>Data, Chinchilla, muP"]
    SFT["sft.md<br/>Masking, Packing, LIMA"]
    PEFT["peft.md<br/>LoRA, QLoRA, DoRA"]
    COMP["compression.md<br/>Quant, Prune, KD, SVD"]
    PR["prompting.md<br/>ICL, CoT, Hierarchy"]
    DEC["decoding.md<br/>Beam, Top-p, Min-p, Grammar"]
    SAFE["hallucination_safety.md<br/>Detection, Threats, Guardrails"]
    SYS["05_llm_systems/<br/>Kernels, Serving, Distributed"]

    PT -->|"Base checkpoint"| SFT
    PT -->|"Base weights"| PEFT
    SFT -->|"Full FT alternative"| PEFT
    SFT -->|"Teacher / SFT model"| COMP
    SFT -->|"Chat & tool format"| PR
    PR -->|"Logits"| DEC
    COMP -->|"Quantized weights"| DEC
    DEC -->|"Sampled outputs"| SAFE
    PT -->|"Large-scale runs"| SYS
    COMP -->|"Serving footprint"| SYS
```

## Module Index & Locked Anchors

### [pretraining_scaling.md](pretraining_scaling.md)
[Next-Token Pretraining and Data Pipelines](pretraining_scaling.md#next-token-pretraining-and-data-pipelines) · [Neural Scaling Laws and Chinchilla](pretraining_scaling.md#neural-scaling-laws-and-chinchilla) · [Data Mixing, Curricula, and Annealing](pretraining_scaling.md#data-mixing-curricula-and-annealing) · [Mid-Training and Long-Context Adaptation](pretraining_scaling.md#mid-training-and-long-context-adaptation) · [Pretraining Instabilities and Loss Spikes](pretraining_scaling.md#pretraining-instabilities-and-loss-spikes) · [Hyperparameter Transfer and muP](pretraining_scaling.md#hyperparameter-transfer-and-mup)

### [sft.md](sft.md)
[SFT Objective and Completion-Only Masking](sft.md#sft-objective-and-completion-only-masking) · [Data Quality and the LIMA Principle](sft.md#data-quality-and-the-lima-principle) · [Sequence Packing and Attention Masking](sft.md#sequence-packing-and-attention-masking) · [Multi-Task SFT Data Mixing](sft.md#multi-task-sft-data-mixing) · [Catastrophic Forgetting and Alignment Tax](sft.md#catastrophic-forgetting-and-alignment-tax) · [SFT as RL Ceiling and Format Priming](sft.md#sft-as-rl-ceiling-and-format-priming)

### [peft.md](peft.md)
[LoRA Formulation and Scaling](peft.md#lora-formulation-and-scaling) · [LoRA Rank, Target Modules, and Capacity](peft.md#lora-rank-target-modules-and-capacity) · [QLoRA and Quantized Fine-Tuning](peft.md#qlora-and-quantized-fine-tuning) · [rsLoRA, LoRA+, DoRA, and AdaLoRA](peft.md#rslora-lora-dora-and-adalora) · [Prefix Tuning, Prompt Tuning, and IA3](peft.md#prefix-tuning-prompt-tuning-and-ia3) · [Adapter Serving and Merging](peft.md#adapter-serving-and-merging)

### [prompting.md](prompting.md)
[In-Context Learning and Few-Shot Prompting](prompting.md#in-context-learning-and-few-shot-prompting) · [System Prompts and Instruction Hierarchy](prompting.md#system-prompts-and-instruction-hierarchy) · [Structured Output Prompting](prompting.md#structured-output-prompting) · [Chain-of-Thought and Self-Consistency](prompting.md#chain-of-thought-and-self-consistency) · [Prompt Sensitivity and Injection Risks](prompting.md#prompt-sensitivity-and-injection-risks)

### [decoding.md](decoding.md)
[Greedy Decoding and Beam Search](decoding.md#greedy-decoding-and-beam-search) · [Temperature Scaling and Stochastic Sampling](decoding.md#temperature-scaling-and-stochastic-sampling) · [Top-k, Top-p, and Min-p Sampling](decoding.md#top-k-top-p-and-min-p-sampling) · [Repetition Penalties and Contrastive Decoding](decoding.md#repetition-penalties-and-contrastive-decoding) · [Constrained and Grammar-Guided Decoding](decoding.md#constrained-and-grammar-guided-decoding) · [Sampling Diversity and Best-of-N Link](decoding.md#sampling-diversity-and-best-of-n-link)

### [compression.md](compression.md)
[Quantization Fundamentals](compression.md#quantization-fundamentals) · [LLM Weight and Activation Quantization](compression.md#llm-weight-and-activation-quantization) · [Structured and Unstructured Pruning](compression.md#structured-and-unstructured-pruning) · [Knowledge Distillation](compression.md#knowledge-distillation) · [Low-Rank Factorization and SVD Compression](compression.md#low-rank-factorization-and-svd-compression) · [Compression Evaluation and Failure Modes](compression.md#compression-evaluation-and-failure-modes)

### [hallucination_safety.md](hallucination_safety.md)
[Hallucination Taxonomy and Causes](hallucination_safety.md#hallucination-taxonomy-and-causes) · [Model-Level Hallucination Detection](hallucination_safety.md#model-level-hallucination-detection) · [LLM Threat Taxonomy](hallucination_safety.md#llm-threat-taxonomy) · [Safety Training and Guardrail Layers](hallucination_safety.md#safety-training-and-guardrail-layers) · [Helpfulness-Safety Tradeoff and Over-Refusal](hallucination_safety.md#helpfulness-safety-tradeoff-and-over-refusal)

---

## Cross-Cutting LLM Training & Decoding Gotchas

- **Chinchilla-optimal $\neq$ inference-optimal:** Training at $D \approx 20N$ tokens minimizes training loss for fixed compute, yet serving billions of tokens often favors **overtraining** smaller models (`100N–1000N+` tokens) to slash inference cost.
- **SFT cross-entropy packing leaks across documents:** Concatenating unrelated conversations into one sequence without resetting **both** `position_ids` and the block-diagonal causal mask lets document B attend into document A (and trains EOS-to-BOS transitions if labels aren't masked with `-100`).
- **Unequal response lengths skew gradient accumulation:** Averaging `loss / accum_steps` across microbatches with 10 vs 1,000 unmasked assistant tokens overweights short examples by `100x`; sum token losses and divide by the global valid-token count.
- **LoRA scaling mismatch across ports:** Changing rank $r$ while holding `lora_alpha` fixed changes the effective step size ($\alpha/r$ for standard LoRA vs $\alpha/\sqrt{r}$ for rsLoRA). Initialize $B = 0, A \sim \mathcal{N}(0, \sigma^2)$ — zeroing *both* freezes gradients!
- **Negative-logit repetition penalty bug:** Dividing a negative logit by `penalty > 1` makes it *less* negative (actually **promoting** the repeated token!). Always multiply negative logits by `penalty` and divide positive logits by `penalty`.
- **Sampling filter order changes the distribution:** Applying temperature, `top_k`, `top_p`, and `min_p` in different orders (or filtering *after* softmax without renormalizing) yields completely different token sets; log the exact sampler stack when comparing evals.
- **Distillation KL missing $T^2$ scaling:** Dividing logits by temperature $T$ shrinks KL gradients by $1/T^2$; forgetting to multiply the soft-target KL term by $T^2$ lets the hard-label CE loss dominate at high $T$.
- **Perplexity alone misses compression & safety regressions:** INT4/INT8 quantization and pruning often barely move WikiText perplexity while collapsing needle retrieval, math accuracy, tool-call JSON validity, or refusal boundaries.
- **Over-refusal vs jailbreak asymmetry:** Aggressive refusal fine-tuning inflates benign false refusals while failing against multi-turn, encoded, or indirect prompt injections; pair model alignment with input/output guardrails and least-privilege tool isolation.

**Learn more:** [Chinchilla Scaling Laws](https://arxiv.org/abs/2203.15556) · [TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer) · [PEFT LoRA](https://huggingface.co/docs/peft/en/package_reference/lora) · [Prompt Engineering (Lil'Log)](https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/) · [HF Generation Strategies](https://huggingface.co/docs/transformers/en/generation_strategies) · [HF Quantization](https://huggingface.co/docs/transformers/en/quantization/overview) · [Hallucination (Lil'Log)](https://lilianweng.github.io/posts/2024-07-07-hallucination/)
