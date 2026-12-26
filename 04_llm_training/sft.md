# Supervised Fine-Tuning (SFT)
> Scope: completion-only masking, LIMA data quality, sequence packing, multi-task mixing, catastrophic forgetting vs alignment tax, and SFT as the RL ceiling · **Related:** [README.md](README.md) · [prompting.md](prompting.md) · [tokenization.md](../03_transformers/tokenization.md) · **Source:** HG Part I–II + broader LLM

### SFT Objective and Completion-Only Masking

**What:** Supervised fine-tuning (SFT) adapts a pretrained causal LM into an instruction-following assistant by minimizing next-token cross-entropy strictly over assistant response tokens. Prompt tokens provide conditioning context, while their target labels are masked to `-100` so `CrossEntropyLoss` excludes them from both the loss sum and gradient.

**Why/When:** Used immediately after pretraining or mid-training to teach chat templates, tool-call syntax, and helpful responses before preference optimization or RL. Masking prompts stops the model from wasting capacity memorizing user queries or system instructions.

**Key eq:** With $\mathcal{M}_i$ the set of unmasked assistant target positions (including EOS/EOT) for example $i$ after shifting labels left by one:

$$\mathcal{L}_{\mathrm{SFT}}(\theta) = -\frac{1}{\sum_{i=1}^{B} \lvert \mathcal{M}_i \rvert} \sum_{i=1}^{B} \sum_{t \in \mathcal{M}_i} \log P_{\theta}(y_{i,t} \mid x_i, y_{i,\lt t})$$

**Example:**

```python
import torch, torch.nn.functional as F
torch.manual_seed(0)
logits = torch.randn(1, 6, 5)
labels = torch.tensor([[-100, -100, -100, 1, 3, 2]])
full = torch.tensor([[4, 0, 2, 1, 3, 2]])
s_logits, s_labels = logits[:, :-1, :].reshape(-1, 5), labels[:, 1:].reshape(-1)
l_comp = F.cross_entropy(s_logits, s_labels, ignore_index=-100)
l_full = F.cross_entropy(s_logits, full[:, 1:].reshape(-1))
l_nan = F.cross_entropy(s_logits, torch.full_like(s_labels, -100), ignore_index=-100)
m_s, m_l = torch.tensor([2.0, 2.0]), torch.tensor([0.5] * 8)
print(round(l_comp.item(), 4), round(l_full.item(), 4), bool(torch.isnan(l_nan)))  # 2.0056 2.4493 True
print(round((0.5 * (m_s.mean() + m_l.mean())).item(), 4), round(((m_s.sum() + m_l.sum()) / 10).item(), 4))  # 1.25 0.8
```

**Gotchas & Edge Cases:**

- **All-`-100` microbatch produces `NaN`:** When truncation cuts off the assistant turn or a malformed row has no completion tokens, `F.cross_entropy(..., ignore_index=-100, reduction="mean")` divides `0 / 0` and outputs `NaN`, poisoning the entire optimizer step. Fix: drop zero-target rows during collation or use `reduction="sum"` divided by `valid_count.clamp_min(1)`.
- **Unequal response lengths skew gradient accumulation:** Averaging `loss / accum_steps` across microbatches with `10` vs `1000` valid assistant tokens overweights short examples by `100x` (2 vs 8 tokens above: `1.25` vs true token-mean `0.8`). Fix: accumulate token-summed losses and divide by the global unmasked token count across the full optimizer step (including across data-parallel ranks).
- **Double-BOS silently corrupts prompt prefixes:** Calling `apply_chat_template(..., tokenize=False)` inserts `<|begin_of_text|>` or `<s>`, and then tokenizing with `add_special_tokens=True` prepends a second BOS that never appears during inference. Fix: pass `add_special_tokens=False` or strip the leading BOS once before tokenizing.
- **Off-by-one shift bug:** In causal LMs, `logits[:, t]` predicts `input_ids[:, t + 1]`. Masking before shifting leaves the first assistant token unmasked or masks the EOS token; inspect decoded `(input_id, label_id)` pairs with `label != -100` on a sample batch before training.
- **String-matched response template breaks under BPE:** Locating the assistant boundary by searching for tokenized `"### Assistant:"` fails when leading spaces or newlines merge into neighboring subwords. Fix: render structured role tags or template-level `{% generation %}` spans so token indices are computed directly, not string-searched.
- **Masking the EOS/EOT token causes runaway generation:** If the final `<|im_end|>` or `<|eot_id|>` token is accidentally set to `-100`, the model never learns to stop and loops until `max_new_tokens`.
- **Multi-turn masking forgets earlier assistant turns:** Naive single-split masking on the last assistant marker ignores valid earlier assistant turns, wasting training signal; iterate over all assistant spans when formatting multi-turn conversations.
- **Memory blowup from materialized logits:** Standard `CrossEntropyLoss` materializes a `[B, T, V]` float32 logit tensor (at `B=4, T=4096, V=128256`, that is `8.4 GB` before gradients). Fix: use chunked or fused cross-entropy kernels when available.

**See:** [Cross-Entropy](../00_math/information_theory.md#cross-entropy) · [Special Tokens and Chat Templates](../03_transformers/tokenization.md#special-tokens-and-chat-templates) · [Seq2Seq and Teacher Forcing](../02_deep_learning/rnn_lstm.md#seq2seq-and-teacher-forcing) · [Batch Size, LR Scaling, and Gradient Accumulation](../02_deep_learning/training_dynamics.md#batch-size-lr-scaling-and-gradient-accumulation) · [Sequence Packing and Attention Masking](#sequence-packing-and-attention-masking) · **Learn more:** [TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer) · [HF Chat Templating](https://huggingface.co/docs/transformers/en/chat_templating)

---

### Data Quality and the LIMA Principle

**What:** The LIMA principle (Less Is More for Alignment) observes that almost all factual knowledge comes from pretraining, while SFT mainly teaches output style, format, and conversational norms. Consequently, `~1,000` diverse, accurate, well-formatted examples can rival `50,000+` noisy crowdsourced pairs when the base model is already strong.

**Why/When:** Guides curation budgets for instruction tuning, domain assistants, and cold-start reasoning SFT. Adding more low-quality, repetitive, or contradictory demonstrations degrades style consistency and hallucination calibration faster than trimming dataset size.

**Key eq:** With deduplicated set $\mathcal{U}$ and benchmark-decontaminated set $\mathcal{U}_{\mathrm{clean}}$ (excluding exact or high-overlap $n$-gram matches):

$$r_{\mathrm{dup}} = 1 - \frac{\lvert \mathcal{U} \rvert}{\lvert \mathcal{D} \rvert}, \qquad \mathrm{NLL}_{\mathrm{eff}} = \frac{1}{\lvert \mathcal{U}_{\mathrm{clean}} \rvert} \sum_{i \in \mathcal{U}_{\mathrm{clean}}} \ell_i$$

**Example:**

```python
import numpy as np
docs = ["sum two nums", "SUM  two nums", "capital of france", "sort list py", "explain bayes"]
eval_set = {"capital of france"}
norm = [" ".join(d.lower().split()) for d in docs]
uniq = list(dict.fromkeys(norm))
clean = [d for d in uniq if d not in eval_set]
lens = np.array([12, 48, 95, 240, 610, 1850])
q = [round(float(v), 1) for v in np.quantile(lens, [0.25, 0.5, 0.75])]
print(len(docs), len(uniq), len(clean), round(1 - len(uniq) / len(docs), 2))  # 5 4 3 0.2
print(q, round(float(lens.max() / lens.min()), 2))  # [59.8, 167.5, 517.5] 154.17
```

**Gotchas & Edge Cases:**

- **Superficial Alignment Hypothesis does not cover missing skills:** LIMA works for *style and format* alignment on broad pretrained models, not for teaching genuinely new facts, unseen programming languages, or deep multi-step math reasoning; those require large-scale domain data or mid-training.
- **Benchmark contamination silently inflates evals:** Near-duplicate overlap (e.g., `8–13`-gram matches after lowercasing and punctuation stripping) leaks test questions into SFT, producing impressive validation scores that collapse on fresh held-out prompts.
- **Semantic duplicates skew gradient exposure:** Exact string deduplication misses whitespace, casing, and paraphrased repeats (MinHash/LSH or embedding clustering is needed), letting template-generated rows dominate the effective batch.
- **Length bias teaches verbosity or terseness:** Datasets composed solely of long synthetic teacher essays teach the model to pad simple factual answers; balance short (`1`-sentence), medium, and long responses to match target usage.
- **Noisy or sycophantic teacher labels degrade calibration:** Distilling unfiltered web or weaker-LLM outputs injects confident hallucinations, hedging clichés, and broken Markdown/JSON that SFT faithfully reproduces.
- **Over-training tiny curated sets collapses diversity:** Running `10+` epochs on `1,000` examples memorizes surface phrasing and narrows sampling entropy; `1–3` epochs (or up to `5` only with heavy regularization and eval monitoring) is the typical safe regime. (LIMA itself ran 15 epochs with residual dropout up to 0.3 and chose checkpoints by held-out generation quality, not loss.)
- **Format inconsistency creates mode ambiguity:** Mixing conflicting refusal phrasings, citation styles, or reasoning delimiters across examples leaves the assistant oscillating unpredictably at inference time.

**See:** [Data Leakage](../01_classic_ml/ml_fundamentals.md#data-leakage) · [Overfitting, Underfitting, and Capacity](../01_classic_ml/ml_fundamentals.md#overfitting-underfitting-and-capacity) · [Multi-Task SFT Data Mixing](#multi-task-sft-data-mixing) · [SFT as RL Ceiling and Format Priming](#sft-as-rl-ceiling-and-format-priming) · **Learn more:** [LIMA Paper (arXiv:2305.11206)](https://arxiv.org/abs/2305.11206) · [InstructGPT (arXiv:2203.02155)](https://arxiv.org/abs/2203.02155)

---

### Sequence Packing and Attention Masking

**What:** Sequence packing concatenates multiple variable-length SFT examples end-to-end into a single sequence of length `max_length`, eliminating padding tokens that can otherwise waste a reported `50–80%` of GPU compute. To keep packed examples mathematically identical to separate examples, attention must stay block-diagonal causal across document boundaries and `position_ids` must reset to `0` at every new document.

**Why/When:** Standard practice for almost all production SFT runs (often reported `2–4x` throughput gains and `85–95%` token utilization) whenever example lengths vary widely. Also used in [Next-Token Pretraining and Data Pipelines](pretraining_scaling.md#next-token-pretraining-and-data-pipelines) for pretraining, where cross-document masking is optional during early training but strongly preferred in SFT.

**Key eq:** With $\mathrm{doc}(t)$ the example ID of token $t$, yielding packing efficiency $\eta_{\mathrm{pack}} = \sum_i L_i / (N_{\mathrm{bins}} \cdot L_{\max})$:

$$M_{q,k} = 0 \text{ if } k \le q \text{ and } \mathrm{doc}(q) = \mathrm{doc}(k), \text{ else } -\infty; \qquad \mathrm{pos}(t) = t - t_{\mathrm{start}}(\mathrm{doc}(t))$$

**Example:**

```python
import torch
lens, cap = [4, 2, 2], 8
doc_ids = torch.tensor([i for i, l in enumerate(lens) for _ in range(l)])
pos_ids = torch.cat([torch.arange(l) for l in lens])
q, k = torch.arange(cap)[:, None], torch.arange(cap)[None, :]
mask = (k <= q) & (doc_ids[:, None] == doc_ids[None, :])
pad_eff = sum(lens) / (len(lens) * max(lens))
pack_eff = sum(lens) / cap
print("pos_ids:", pos_ids.tolist(), "doc_ids:", doc_ids.tolist())  # [0, 1, 2, 3, 0, 1, 0, 1] [0, 0, 0, 0, 1, 1, 2, 2]
print("row4:", mask[4].int().tolist(), "row6:", mask[6].int().tolist())  # [0, 0, 0, 0, 1, 0, 0, 0] [0, 0, 0, 0, 0, 0, 1, 0]
print("eff:", round(pad_eff, 4), round(pack_eff, 4), round(pack_eff / pad_eff, 2))  # 0.6667 1.0 1.5
```

**Gotchas & Edge Cases:**

- **Missing cross-document mask leaks attention across examples:** Standard causal masking (`k <= q`) lets example `B` attend to unrelated prompt/response tokens from example `A`, corrupting activations and training spurious context dependence (`mask_row_4` above must be `[0, 0, 0, 0, 1, 0, 0, 0]`, never `[1, 1, 1, 1, 1, 0, 0, 0]`).
- **Forgetting to reset `position_ids` breaks RoPE:** Without resetting `position_ids` to `0` at each boundary, short packed examples inherit huge RoPE positions (`2000–4096`), shifting relative angles and harming single-example eval accuracy at short lengths.
- **Unmasked boundary shift teaches EOS-to-BOS transitions:** When shifting `labels` left by `1`, the target at the final token of document `A` (its EOS) becomes the first token of document `B` (its BOS/system prompt). Always set the label of every packed document's *first* token to `-100` (which corresponds to the shifted target of the previous document's EOS).
- **Padding-free FlashAttention requires `cu_seqlens`:** Naive 4D `[B, 1, T, T]` boolean masks disable FlashAttention-2/3 fast paths and materialize $O(T^2)$ memory; pass cumulative sequence lengths (`cu_seqlens`, `max_seqlen`) to varlen kernels (or `FlexAttention` block masks) to keep $O(T)$ memory.
- **Packing + `token_type` / attention bias mismatches:** Any custom relative-position bias (ALiBi) or sliding-window mask must respect `doc_ids` too; otherwise the window bridges across document boundaries.
- **Silent batch-size multiplication skews LR and logging:** One packed sequence of length `4096` can hold `10` short examples, so `per_device_train_batch_size` measures packed bins, not raw examples. Track total unmasked tokens per step when comparing loss curves and learning rates.
- **Residual tail padding wastes the last bin:** Greedy sequential packing leaves half-empty trailing bins; sort or first-fit-decreasing bin-pack across shuffled shards while preserving epoch shuffling across bins.
- **All-pad or empty trailing slice with `NaN`:** If a bin's remaining slots are filled with pad tokens whose `doc_id` is unique or masked from every key, `softmax([-inf, ...])` returns `NaN`. Keep at least self-attention active on pad tokens (masked only in the loss via `-100`) or use varlen kernels that never include pad tokens.

**See:** [Causal and Padding Masks](../03_transformers/attention.md#causal-and-padding-masks) · [Rotary Position Embedding](../03_transformers/embeddings_positional.md#rotary-position-embedding) · [SFT Objective and Completion-Only Masking](#sft-objective-and-completion-only-masking) · **Learn more:** [Packing with FlashAttention-2](https://huggingface.co/blog/packing-with-FA2) · [TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer)

---

### Multi-Task SFT Data Mixing

**What:** Multi-task SFT blends heterogeneous sources—general chat, code, math, tool calling, multilingual QA, and safety refusals—into one training stream. Because raw dataset sizes span orders of magnitude, temperature-scaled sampling ($p_k \propto N_k^{1/T_{\mathrm{mix}}}$) or quality-weighted sampling ($p_k \propto N_k q_k$) balances representation so large general pools do not drown out smaller high-value skills.

**Why/When:** Determines final capability balance in every general-purpose assistant. Over-representing one domain triggers regressions on others, while under-sampling rare formats (JSON tool calls, strict citations) prevents reliable schema adherence.

**Key eq:** With pool size $N_k$, quality weight $q_k \ge 0$, and mixing temperature $T_{\mathrm{mix}}$ ($T_{\mathrm{mix}}=1$ proportional, $T_{\mathrm{mix}} \to \infty$ uniform, $T_{\mathrm{mix}} \lt 1$ sharpens largest pool):

$$p_k = \frac{N_k^{1/T_{\mathrm{mix}}}}{\sum_{j=1}^{K} N_j^{1/T_{\mathrm{mix}}}}, \qquad p_k^{\mathrm{qual}} = \frac{N_k q_k}{\sum_{j=1}^{K} N_j q_j}$$

**Example:**

```python
import numpy as np
N = np.array([50000.0, 10000.0, 2000.0, 500.0])
def mix(counts, T):
    w = counts ** (1.0 / T)
    return w / w.sum()
for T in (1.0, 2.0, 5.0):
    p = mix(N, T)
    ep = round(float(p[-1] * 100000 / N[-1]), 2)
    print(f"T={T}:", [round(float(v), 4) for v in p], "small_ep:", ep)
# T=1.0: [0.8, 0.16, 0.032, 0.008] small_ep: 1.6
# T=2.0: [0.5723, 0.256, 0.1145, 0.0572] small_ep: 11.45
# T=5.0: [0.3776, 0.2737, 0.1984, 0.1503] small_ep: 30.07
```

**Gotchas & Edge Cases:**

- **High $T$ over-epochs tiny datasets and causes memorization:** At $T=5.0$ above, drawing `100k` examples repeats the `500`-row pool `30.07` times, memorizing exact answers and inflating validation loss. Cap per-source epochs (typically `2–4` passes) instead of setting $T$ blindly.
- **Example-level vs token-level mixing divergence:** Mixing `50%` short QA (`100` assistant tokens) and `50%` long code/CoT (`2,000` assistant tokens) gives code `95.2%` of the actual gradient tokens! Report both *example* ratios and *unmasked token* ratios.
- **Inter-task negative transfer:** Aggressive refusal, overly terse style, or JSON-only templates can bleed into general prose prompts; include counter-examples (e.g., benign look-alike queries with helpful answers alongside real safety refusals).
- **Zero-padding or stale `interleave_datasets` stopping policy:** Using `stopping_strategy="first_exhausted"` halts training as soon as the smallest pool ends, throwing away most of the largest datasets; `"all_exhausted"` cycles smaller pools, risking silent overfitting unless epoch caps are tracked.
- **Domain order matters without shuffling:** Training sequentially (all chat, then all math, then all code) triggers catastrophic forgetting of earlier domains; interleave shuffled mixtures, or reserve the final annealing slice only for high-quality balanced data.
- **Quality weight $q_k$ gaming:** Uncalibrated LLM-judge scores often reward length and Markdown polish over factual accuracy; sanity-check random samples from each high-weight bucket before scaling compute.
- **Token loss scale differs across domains:** Structured JSON and multiple-choice labels have low entropy (easy syntax tokens), while open-ended creative prose has high entropy; track per-source validation loss separately rather than relying on one aggregate curve.

**See:** [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · [Class Imbalance](../01_classic_ml/ml_fundamentals.md#class-imbalance) · [Data Quality and the LIMA Principle](#data-quality-and-the-lima-principle) · [Catastrophic Forgetting and Alignment Tax](#catastrophic-forgetting-and-alignment-tax) · **Learn more:** [TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer) · [LIMA Paper (arXiv:2305.11206)](https://arxiv.org/abs/2305.11206)

---

### Catastrophic Forgetting and Alignment Tax

**What:** Catastrophic forgetting is unintentional optimization erasure: updating weights on a narrow SFT distribution $\mathcal{D}_B$ overwrites parameters critical to pretrained knowledge $\mathcal{D}_A$, spiking pretraining perplexity. Alignment tax is the capability-vs-safety/helpfulness tradeoff where knowledge remains latent in the weights (or is suppressed by refusal/style constraints) during post-training.

**Why/When:** Diagnoses why benchmark scores drop after SFT or preference tuning. Separating erasure from suppression determines the fix: forgetting demands replay, lower $\eta$, EWC, or LoRA, while alignment tax responds to pretraining-mix replay (InstructGPT PPO-ptx), prompt/format changes, or softer safety data.

**Key eq:** With diagonal Fisher information $F_i$ of base checkpoint $\theta^{\ast}$ and retention weight $\lambda_{\mathrm{EWC}}$:

$$\mathcal{L}_{\mathrm{EWC}}(\theta) = \mathcal{L}_B(\theta) + \frac{\lambda_{\mathrm{EWC}}}{2} \sum_i F_i (\theta_i - \theta_i^{\ast})^2, \qquad F_i = \mathbb{E}_{x \sim \mathcal{D}_A}\left[\left(\frac{\partial \log P_{\theta^{\ast}}(x)}{\partial \theta_i}\right)^2\right]$$

**Example:**

```python
import torch
theta_star = torch.tensor([0.0, 0.0])
F_diag = torch.tensor([100.0, 1.0])
target_b = torch.tensor([1.0, 1.0])
def solve(lam):
    return (target_b + lam * F_diag * theta_star) / (1.0 + lam * F_diag)
t_free, t_ewc = solve(0.0), solve(0.5)
la = lambda t: 0.5 * (F_diag * (t - theta_star) ** 2).sum().item()
lb = lambda t: 0.5 * ((t - target_b) ** 2).sum().item()
print("free:", [round(v, 4) for v in t_free.tolist()], "LA:", round(la(t_free), 4), "LB:", round(lb(t_free), 4))  # [1.0, 1.0] 50.5 0.0
print("ewc :", [round(v, 4) for v in t_ewc.tolist()], "LA:", round(la(t_ewc), 4), "LB:", round(lb(t_ewc), 4))    # [0.0196, 0.6667] 0.2414 0.5361
```

**Gotchas & Edge Cases:**

- **How to tell forgetting from alignment tax:** Compute perplexity on a held-out pretraining slice and run few-shot or relaxed-system-prompt tests. *Spiking perplexity + unrecoverable even with few-shot examples* indicates forgetting; *stable perplexity + capability recovered via prompting* indicates alignment tax.
- **High learning rate destroys base weights in a few hundred steps:** Using pretraining LRs (`3e-4`) during full SFT quickly erases rare facts and multilingual skills; typical full-FT SFT uses `5e-6` to `2e-5` (smaller for larger models) with cosine decay and warmup.
- **Diagonal Fisher misses cross-parameter correlations:** EWC protects individual $\text{high-}F_i$ coordinates, yet rotated parameter subspaces in Transformers interact across layers; in practice, mixing `5–10%` pretraining/general replay data or using LoRA ([LoRA Formulation and Scaling](peft.md#lora-formulation-and-scaling)) outperforms EWC at LLM scale.
- **English-only SFT erases multilingual capacity:** Even modest chat SFT on English-only data rapidly degrades low-resource language perplexity and translation accuracy unless multilingual replay is mixed in.
- **Mode collapse masquerades as formatting polish:** Over-trained SFT pushes probability mass onto narrow phrasing templates, reducing n-gram diversity and hurting open-ended generation or downstream RL exploration even if average loss keeps falling.
- **Smaller models pay a steeper alignment tax:** Limited parameter capacity forces stronger interference between safety refusals, instruction formatting, and factual recall; verify capability regressions on MMLU/math/code slices before shipping.
- **Frozen weights still drift under decoupled weight decay:** If you freeze base layers after constructing an optimizer, ensure frozen tensors have `grad=None` and are excluded from optimizer param groups so weight decay cannot shrink them toward zero.

**See:** [Fisher Information](../00_math/information_theory.md#fisher-information) · [AdamW and Decoupled Weight Decay](../02_deep_learning/optimizers.md#adamw-and-decoupled-weight-decay) · [Learning Rate Warmup and Schedules](../02_deep_learning/optimizers.md#learning-rate-warmup-and-schedules) · [Perplexity](../00_math/information_theory.md#perplexity) · [Multi-Task SFT Data Mixing](#multi-task-sft-data-mixing) · **Learn more:** [Catastrophic Interference (Wikipedia)](https://en.wikipedia.org/wiki/Catastrophic_interference) · [Continual FT Forgetting Study (arXiv:2308.08747)](https://arxiv.org/abs/2308.08747)

---

### SFT as RL Ceiling and Format Priming

**What:** SFT defines the starting policy $\pi_0$ for RLHF and verifiable-reward RL: RL can sharpen, reweight, and suppress behaviors already assigned non-negligible probability by $\pi_0$, but rarely discovers capabilities that never appear in rollouts. Strong SFT therefore primes required output formats (delimiters, tool calls, `<think>` blocks) without over-sharpening entropy away from exploration.

**Why/When:** Evaluates SFT checkpoints before launching expensive RL pipelines ([Four-Model RLHF Pipeline](../07_rl_for_llms/rlhf_pipeline.md#four-model-rlhf-pipeline), [Cold-Start SFT vs Pure RL Emergence](../08_reasoning/rl_for_reasoning.md#cold-start-sft-vs-pure-rl-emergence)). Measuring unbiased `pass@k` separates "ready for RL amplification" from "needs better SFT or mid-training."

**Key eq:** With $n$ rollouts per prompt and $c$ passing the verifier (setting $\mathrm{pass}@k = 1$ when $n - c \lt k$):

$$\mathrm{pass}@k = \mathbb{E}_{\text{prompt}}\left[1 - \frac{\binom{n - c}{k}}{\binom{n}{k}}\right]$$

**Example:**

```python
import math, numpy as np
def pass_at_k(n, c, k):
    return 1.0 if n - c < k else 1.0 - math.comb(n - c, k) / math.comb(n, k)
hits, n = [0, 0, 1, 4, 8], 16
for k in (1, 4, 8):
    vals = [pass_at_k(n, c, k) for c in hits]
    print(f"pass@{k}:", round(float(np.mean(vals)), 4), [round(v, 4) for v in vals])
# pass@1: 0.1625 [0.0, 0.0, 0.0625, 0.25, 0.5]
# pass@4: 0.3879 [0.0, 0.0, 0.25, 0.728, 0.9615]
# pass@8: 0.4923 [0.0, 0.0, 0.5, 0.9615, 0.9999]
print("zero_var:", sum(c in (0, n) for c in hits), "/", len(hits))  # 2 / 5
```

**Gotchas & Edge Cases:**

- **Zero-variance groups kill RL gradient signal:** For group-relative RL (GRPO-style), prompts with $c=0$ (all wrong) or $c=n$ (all right) produce identical rewards, zero centered advantages, and zero policy gradient (`2 / 5` prompts above). Filter or curriculum-schedule tasks where `pass@n` stays stuck at `0` or `1`.
- **Over-trained SFT collapses `pass@k` even as `pass@1` rises:** Training too many epochs concentrates mass on one brittle reasoning path, raising greedy accuracy slightly while crashing multi-sample diversity — shrinking the headroom RL needs to improve.
- **Biased naive `pass@k` estimator:** Computing `1 - (1 - c/n)^k` is biased **low** (`0.8319` vs `0.9167` at `n=10, c=3, k=5`; see [Sampling Diversity and Best-of-N Link](decoding.md#sampling-diversity-and-best-of-n-link)) when $n$ is small. Always use the unbiased hypergeometric formula via `math.comb`.
- **Float `comb` overflow:** `scipy.special.comb(..., exact=False)` returns `inf` for large $n$, so the ratio becomes `inf / inf = nan` (Python's `int / int` division of `math.comb` is exact and returns `0.0` instead of overflowing). Use `math.comb` or the product $\prod_{j=0}^{k-1} (n - c - j) / (n - j)$.
- **Format mismatch wastes early RL steps:** If the RL verifier requires `\boxed{...}` or strict JSON tool calls that SFT never demonstrated, rollouts score `0` for format errors rather than reasoning errors. Include a short format-priming SFT warm-up first.
- **Evaluation leakage between SFT and RL prompts:** If the SFT checkpoint memorized exact answers to RL training prompts, RL trains on low-entropy trivial successes and stops generalizing to unseen test problems.
- **Monitor rollout entropy alongside accuracy:** Track average token entropy and unique $n$-gram ratio across sampled completions (`T=0.7–1.0`); collapsing entropy below e.g. ~`0.1` nats/token flags an over-sharpened checkpoint before RL even begins.

**See:** [Shannon Entropy](../00_math/information_theory.md#shannon-entropy) · [KL Divergence](../00_math/information_theory.md#kl-divergence) · [Log-Derivative Trick](../00_math/calculus_autodiff.md#log-derivative-trick) · [Data Quality and the LIMA Principle](#data-quality-and-the-lima-principle) · [Catastrophic Forgetting and Alignment Tax](#catastrophic-forgetting-and-alignment-tax) · **Learn more:** [Codex / pass@k (arXiv:2107.03374)](https://arxiv.org/abs/2107.03374) · [InstructGPT (arXiv:2203.02155)](https://arxiv.org/abs/2203.02155)
