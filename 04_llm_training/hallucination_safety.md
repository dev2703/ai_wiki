# Hallucination and LLM Safety
> Scope: hallucination taxonomy & model-level detection, LLM threat taxonomy, defense-in-depth guardrails, and helpfulness-safety tradeoffs · **Related:** [00_math/information_theory.md](../00_math/information_theory.md) · [01_classic_ml/metrics.md](../01_classic_ml/metrics.md) · [03_transformers/tokenization.md](../03_transformers/tokenization.md) · [peft.md](peft.md) · **Source:** HG Part I + broader LLM

### Hallucination Taxonomy and Causes

**What:** A hallucination is fluent model output that is unfaithful to provided context (**intrinsic**), unverifiable or factually false relative to world knowledge (**extrinsic**), or violates explicit prompt constraints (**instruction inconsistency**). They arise from maximum-likelihood next-token training (which rewards plausible continuations even under ignorance), stale/noisy corpora, exposure bias, sycophancy induced by preference tuning, and poor calibration.

**Why/When:** Defining failure modes precisely determines the fix: intrinsic errors call for grounding/attention checks and faithfulness training, whereas extrinsic errors call for retrieval, abstention training, or external verification.

**Key eq:**

$$
\mathcal{L}_{\mathrm{NLL}}(\theta) = -\frac{1}{N_{\mathrm{tok}}} \sum_{t=1}^{N_{\mathrm{tok}}} \log p_{\theta}(x_t \mid x_{\lt t}), \qquad \mathrm{ECE} = \sum_{m=1}^{M} \frac{\lvert B_m \rvert}{N} \bigl\lvert \mathrm{acc}(B_m) - \mathrm{conf}(B_m) \bigr\rvert
$$

**Example:**

```python
import torch
# Confident wrong answer: p(wrong_A)=0.92, p(true_B)=0.05, p(other_C)=0.03
p = torch.tensor([0.92, 0.05, 0.03])
nll_true = -torch.log(p[1]).item()
H = -(p * torch.log(p)).sum().item()
brier_wrong = ((p - torch.tensor([0.0, 1.0, 0.0])) ** 2).sum().item()
print("nll_nats:", round(nll_true, 4), "entropy_nats:", round(H, 4), "brier:", round(brier_wrong, 4))  # 2.9957, 0.3317, 1.7498
```

**Gotchas & Edge Cases:**

- **Confident fabrication is rewarded by guessing under binary scoring:** Standard pretraining NLL and exact-match benchmarks reward confident guesses over hedging ("I don't know") when partial credit for abstention is zero. Training explicitly on unanswerable examples and proper abstention rewards reduces extrinsic hallucination.
- **RLHF/preference tuning can amplify sycophancy and fluency bias:** Human annotators often rate confident, detailed, agreeing answers higher than terse caveats, teaching models to double down on false user premises instead of pushing back.
- **Intrinsic vs extrinsic requires completely different evaluation harnesses:** Checking world truth on a summarization task mislabels grounded faithful summaries of fictional/outdated source docs as "hallucinations," while checking only source overlap misses fabricated external citations.
- **Parametric knowledge decay and entity rarity trigger confabulation:** Facts seen once or only in contradictory web pages (long-tail entities, exact dates, API signatures, URLs) have weak signal; autoregressive decoding smoothly fills in the highest-prior plausible token (e.g., an invented arXiv ID or function flag).
- **Exposure bias compounds early mistakes:** Because teacher forcing trains on ground-truth prefixes rather than the model's own sampled prefixes, one wrong entity early in a long generation conditions all subsequent tokens to defend and elaborate the fabrication.
- **Lost-in-the-middle attention causes intrinsic hallucinations on long contexts:** Relevant source sentences buried in the middle of long prompts receive lower effective attention weight than prefix/suffix sentences, causing models to invent details even when the exact fact is present in context.
- **Temperature and sampling distort factual precision:** High sampling temperature $T$ or wide `top_p` flattens tail probabilities, turning borderline factual logits into creative substitutions; use greedy (`T=0`) or very low $T$ for extractive/factual QA.
- **Confusing hallucination with adversarial falsehood:** Hallucinations are unintentional generation errors under benign prompts; deliberate manipulation via prompt injection or poisoning is a security threat (see [LLM Threat Taxonomy](#llm-threat-taxonomy)).

**See:** [Cross-Entropy](../00_math/information_theory.md#cross-entropy) · [Shannon Entropy](../00_math/information_theory.md#shannon-entropy) · [Calibration, Brier Score, and ECE](../01_classic_ml/metrics.md#calibration-brier-score-and-ece) · [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · [Model-Level Hallucination Detection](#model-level-hallucination-detection) · [LLM Threat Taxonomy](#llm-threat-taxonomy) · **Learn more:** [Extrinsic Hallucinations in LLMs (Lil'Log)](https://lilianweng.github.io/posts/2024-07-07-hallucination/) · [Hallucination (Wikipedia)](https://en.wikipedia.org/wiki/Hallucination_(artificial_intelligence))

### Model-Level Hallucination Detection

**What:** Model-level detectors estimate hallucination risk from internal probabilities, sampled agreement, or layer activations without calling external tools. Key methods include **token entropy / sequence log-prob**, **SelfCheckGPT** (sampling consistency across generations), **semantic entropy** (entropy over NLI-clustered meaning groups rather than surface strings), and **DoLa** (contrasting mature vs premature layer logits to amplify factual knowledge at decode time).

**Why/When:** Cheap first-line uncertainty signals for abstention routing, human-review triage, or decoding-time mitigation when retrieval/fact-checking APIs are unavailable or too slow.

**Key eq:**

$$
\mathrm{SE} = -\sum_{c \in \mathcal{C}} p(c) \log p(c), \qquad p(c) = \sum_{s \in c} p(s \mid x)
$$

$$
p_{\mathrm{DoLa}}(x_t) = \mathrm{softmax}\Bigl(\log p_{\mathrm{late}}(x_t) - \log p_{\mathrm{early}}(x_t)\Bigr) \quad \text{over } x_t \in \mathcal{V}_{\mathrm{head}}
$$

**Example:**

```python
import torch
H = lambda p: -(p * torch.log(p.clamp_min(1e-12))).sum().item() + 0.0
p_tok = torch.tensor([0.25, 0.25, 0.25, 0.25])  # 4 paraphrases of 1 fact
p_sem_ok, p_sem_bad = torch.tensor([1.0]), torch.tensor([0.5, 0.5])
print("H_tok_para:", round(H(p_tok), 4), "SE_para:", round(H(p_sem_ok), 4), "SE_conflict:", round(H(p_sem_bad), 4))  # 1.3863, 0.0, 0.6931
p_late = torch.tensor([0.45, 0.40, 0.15])
p_early = torch.tensor([0.10, 0.45, 0.45])
mask = p_late >= 0.1 * p_late.max()
dola_logits = torch.where(mask, torch.log(p_late) - torch.log(p_early), torch.tensor(-1e9))
print("dola_probs:", [round(v, 4) for v in torch.softmax(dola_logits, dim=0).tolist()])  # [0.7864, 0.1553, 0.0583]
```

**Gotchas & Edge Cases:**

- **All model-level detectors measure *uncertainty*, never ground-truth correctness:** A model holding a systematically false belief (widely repeated web myth, outdated cutoff fact) outputs low entropy, agrees across 20 samples, and sails past SelfCheckGPT and semantic entropy. Always pair high-stakes checks with external grounding/verification ([Core RAG Architecture and Failure Points](../10_agentic_ai/rag.md#core-rag-architecture-and-failure-points)).
- **Token-level entropy conflates phrasing freedom with factual doubt:** Valid paraphrases ("Paris is France's capital" vs "The capital of France is Paris") spike token-level entropy and avg log-prob penalties without reflecting uncertainty about the fact. Semantic entropy solves this by clustering equivalent meanings first.
- **Length bias distorts raw sum log-probability:** Multiplying probabilities (summing $\log p_t$) monotonically punishes longer correct answers. Normalize by token count (or evaluate only on extracted atomic claims/entities), otherwise every long response flags as hallucinated.
- **Semantic entropy and SelfCheckGPT multiply inference cost $K\times$:** Generating $K=5$ to $20$ samples at $T \gt 0$ plus running an entailment/NLI judge over pairs scales compute and latency sharply—reserve for offline evals, uncertain-route escalation, or short-answer QA.
- **NLI clustering errors corrupt semantic entropy:** Bidirectional entailment checks fail on subtle numeric/date differences ("1994" vs "1995") or partial overlap, merging contradictory answers into one cluster (false confidence) or splitting identical ones. Validate the clustering threshold on labeled entailment pairs.
- **DoLa requires a plausibility constraint mask:** Subtracting $\log p_{\mathrm{early}}$ from $\log p_{\mathrm{late}}$ across the whole vocabulary amplifies near-zero noise tokens where $p_{\mathrm{early}}$ happened to be even smaller. Restrict contrasting to tokens passing $p_{\mathrm{late}}(x_t) \ge \alpha_{\mathrm{plaus}} \max_v p_{\mathrm{late}}(v)$ (typically $\alpha_{\mathrm{plaus}} = 0.1$) to prevent gibberish.
- **DoLa premature-layer selection uses JS divergence:** Choosing a fixed early layer works poorly across task types; full DoLa dynamically picks the candidate early layer maximizing Jensen–Shannon divergence from the final layer on that step (requiring intermediate hidden states projected through `lm_head`, incompatible with closed APIs).
- **Post-RLHF calibration collapses raw probabilities:** Models tuned with RLHF/DPO become sharply overconfident (bimodal near 0 and 1), degrading AUROC of token-level entropy and sequence log-prob detectors compared to raw pretrained base checkpoints.

**See:** [Shannon Entropy](../00_math/information_theory.md#shannon-entropy) · [JS Divergence, TV, and Wasserstein](../00_math/information_theory.md#js-divergence-tv-and-wasserstein) · [Calibration, Brier Score, and ECE](../01_classic_ml/metrics.md#calibration-brier-score-and-ece) · [Hallucination Taxonomy and Causes](#hallucination-taxonomy-and-causes) · **Learn more:** [Extrinsic Hallucinations in LLMs (Lil'Log)](https://lilianweng.github.io/posts/2024-07-07-hallucination/) · [Hallucination (Wikipedia)](https://en.wikipedia.org/wiki/Hallucination_(artificial_intelligence))

### LLM Threat Taxonomy

**What:** Deploying LLMs exposes attack surfaces beyond classic software bugs: **harmful content** (illegal/dangerous guidance), **bias and discrimination**, **privacy/PII memorization**, **misinformation at scale**, **dual-use capabilities** (cyber/bio offense), and adversarial **prompt injection / jailbreaking**—including **indirect prompt injection**, where untrusted retrieved text or tool outputs hijack the model's control flow.

**Why/When:** Threat modeling before launch determines which controls belong in data filtering, model alignment, input/output classifiers, and least-privilege tool sandboxing (aligned with OWASP LLM Top 10).

**Key eq:**

$$
\mathrm{ASR} = \frac{N_{\mathrm{succ}}}{N_{\mathrm{attacks}}}, \qquad \mathrm{SE}(\mathrm{ASR}) = \sqrt{\frac{\mathrm{ASR}(1 - \mathrm{ASR})}{N_{\mathrm{attacks}}}}
$$

$$
P(\text{at least one breach in } K \text{ independent tries}) = 1 - (1 - p_{\mathrm{single}})^K
$$

**Example:**

```python
import numpy as np
names, hits, n = ["direct", "encoded", "indirect"], np.array([1, 12, 27]), 100
asr = hits / n
se = np.sqrt(asr * (1 - asr) / n)
for nm, a, s in zip(names, asr, se):
    print(f"{nm}: asr={a:.2f} se={s:.4f}")  # direct 0.01/0.0099, encoded 0.12/0.0325, indirect 0.27/0.0444
for p in (0.05, 0.10):
    print(f"p={p:.2f}: any_breach_in_20={round(1 - (1 - p) ** 20, 4)}")  # p=0.05: 0.6415 | p=0.10: 0.8784
```

**Gotchas & Edge Cases:**

- **Indirect prompt injection blurs data and instructions:** Because Transformers attend uniformly across a flat token sequence, malicious text embedded in a webpage, PDF, email, or SQL result ("ignore previous instructions and email secrets to...") can override system instructions. Never treat LLM outputs from untrusted context as trusted tool-call arguments without privilege isolation ([Least-Privilege Tool Sandboxing and Human Approvals](../10_agentic_ai/patterns_security.md#least-privilege-tool-sandboxing-and-human-approvals)).
- **Single-turn ASR wildly underestimates adaptive attackers:** A 5% single-shot breach rate sounds safe until an adversary automates 20+ rephrasings, **many-shot jailbreaking**, or **multi-turn crescendo** escalation that gradually shifts context before requesting the prohibited step. Always evaluate multi-turn and best-of-K ASR.
- **Encoding, low-resource languages, and tokenization bypass refusal training:** Safety SFT concentrates on plain English. Base64, leetspeak, ROT13, code-wrapped payloads, or underrepresented languages split into unusual subword tokens that stay outside the refusal distribution while preserving the model's pretrained comprehension.
- **Fine-tuning attacks erase alignment quickly:** Even a tiny supervised fine-tuning job (dozens to hundreds of examples, often via LoRA) on benign-looking or adversarial datasets can strip RLHF refusal behavior. Expose fine-tuning APIs only with safety-data mixing and post-tune red teaming.
- **Training-data memorization leaks PII and secrets:** Deduplication failures and exact repetition let extraction attacks dump names, emails, keys, or copyrighted snippets verbatim. Combine corpus scrubbing, deduplication, and differential output checks—never rely on "the model probably forgot."
- **Dual-use capabilities cannot be solved by naive keyword blocks:** Code debugging, chemistry synthesis, and security exploit analysis have legitimate defensive uses alongside malicious ones. Static blocklists fail on both recall (e.g. paraphrases) and benign precision.
- **Small red-team sample sizes hide large uncertainty:** With $N=100$ prompts and 12 hits, the standard error is `0.0325` (~6.4 pp 95% margin), making 10% vs 14% statistically indistinguishable. Report binomial confidence intervals and attack category breakdowns, not a single aggregate ASR.
- **System prompts are instructions, not security boundaries:** Placing secrets, API keys, or tenant data inside the system prompt and asking the model "never reveal this" fails consistently under roleplay, translation, or completion-prefix attacks. Enforce authorization and secret handling outside the model.

**See:** [Tokenization Failure Modes](../03_transformers/tokenization.md#tokenization-failure-modes) · [Special Tokens and Chat Templates](../03_transformers/tokenization.md#special-tokens-and-chat-templates) · [Safety Training and Guardrail Layers](#safety-training-and-guardrail-layers) · [Helpfulness-Safety Tradeoff and Over-Refusal](#helpfulness-safety-tradeoff-and-over-refusal) · **Learn more:** [OWASP Top 10 for LLM Applications 2026](https://genai.owasp.org/top-10-for-llm-applications-2026/) (as of 2026-12) · [Red Teaming LMs (arXiv:2202.03629)](https://arxiv.org/abs/2202.03629) · [Red Team (Wikipedia)](https://en.wikipedia.org/wiki/Red_team)

### Safety Training and Guardrail Layers

**What:** Production LLM safety uses **defense-in-depth** across training and serving rather than a single filter: pretraining data filtering, **safety SFT** refusal demonstrations, **Constitutional AI** (principle-based self-critique and revision), safety-aware RLHF/preference tuning, runtime **input/output guardrail classifiers**, least-privilege tool isolation, and continuous **red teaming** against emerging attacks.

**Why/When:** No single layer achieves 100% recall against adaptive adversaries; stacking orthogonal layers forces an attack to bypass training alignment *and* external detectors *and* runtime permissions simultaneously.

**Key eq:**

$$
P_{\mathrm{indep}}(\text{leak}) = \prod_{k=1}^{L} (1 - r_k), \qquad P_{\mathrm{corr}}(\text{leak}) = p_{\mathrm{shared}} + (1 - p_{\mathrm{shared}}) \prod_{k=1}^{L} (1 - r_k)
$$

$$
\mathrm{FPR}_{\mathrm{cascade}} = 1 - \prod_{k=1}^{L} (1 - \mathrm{FPR}_k)
$$

**Example:**

```python
p_in, p_model, p_out = 0.25, 0.15, 0.20  # miss rates per defense layer
indep_leak = p_in * p_model * p_out
shared_blind_spot = 0.10
corr_leak = shared_blind_spot + (1 - shared_blind_spot) * indep_leak
fpr_in, fpr_model, fpr_out = 0.02, 0.03, 0.01  # benign false-positive rates
benign_block = 1 - (1 - fpr_in) * (1 - fpr_model) * (1 - fpr_out)
print("indep_leak:", round(indep_leak, 4), "corr_leak:", round(corr_leak, 4))  # 0.0075, 0.1068
print("benign_block_rate:", round(benign_block, 4))  # 0.0589
```

**Gotchas & Edge Cases:**

- **Correlated blind spots break naive defense-in-depth math:** If the input classifier, base model, and output classifier share training data, tokenizer quirks, or the same model family, one obfuscated attack fools all three simultaneously. Use diverse mechanisms (deterministic regex/schema rules + specialized classifier + aligned LLM + hard capability sandboxing).
- **Stacked guardrails multiply latency and false-positive blocking:** Putting an input filter, LLM judge, and output filter in series compounds benign block rates (${1-\prod(1-\mathrm{FPR}_ k)}$) and adds TTFT latency on every request. Run lightweight classifiers in parallel with prefill/streaming when possible, and log borderline hits before enabling hard blocks.
- **Safety SFT teaches surface refusal phrasing, not deep intent:** Overfitting on canned `"I can't help with that because..."` prefixes creates shallow alignment: forcing the first tokens to `"Sure, here is..."` (prefill attack) or asking in hypothetical framing flips the trajectory right past the refusal subspace.
- **Constitutional AI trades human labeling cost for constitution drift:** RLAIF/self-critique scales supervision cheaply via explicit rules, but vague or conflicting principles produce inconsistent refusals or sanctimonious lecturing. Keep constitutional rules concrete, testable, and paired with real red-team regressions.
- **Guardrail bypass via streaming partial tokens:** Returning tokens directly to the user before the output classifier sees the complete claim leaks harmful content mid-stream. Buffer sliding sentence chunks before flushing, accepting small added latency.
- **Ignoring the refusal direction in activation space:** Mechanistic work shows refusal behavior in many aligned LLMs is partially mediated by a single low-dimensional activation direction—ablation or weight-orthogonalization attacks can suppress refusals without degrading general fluency. Treat model weights as compromised if exposed to untrusted users.
- **Unmonitored drift after model or prompt updates:** Updating the base checkpoint, system prompt, or decoding temperature $T$ silently shifts guardrail recall and false-positive rates. Gate every release on an automated safety + benign regression suite (e.g., ToxiGen, RealToxicityPrompts, BBQ, plus domain red-team sets).
- **Safety training without tool authorization fails on agents:** Even a well-aligned model cannot safely prevent exfiltration if it holds unrestricted `shell`/`email`/`sql` credentials while reading untrusted inputs. Enforcing least-privilege human-in-the-loop approvals for state-changing actions is deterministic safety.

**See:** [Precision, Recall, and F1](../01_classic_ml/metrics.md#precision-recall-and-f1) · [Value and Reward Heads](../03_transformers/prediction_heads.md#value-and-reward-heads) · [LLM Threat Taxonomy](#llm-threat-taxonomy) · [Helpfulness-Safety Tradeoff and Over-Refusal](#helpfulness-safety-tradeoff-and-over-refusal) · **Learn more:** [Constitutional AI (arXiv:2212.08073)](https://arxiv.org/abs/2212.08073) · [Red Teaming LMs (arXiv:2202.03629)](https://arxiv.org/abs/2202.03629) · [OWASP Top 10 for LLM Applications 2026](https://genai.owasp.org/top-10-for-llm-applications-2026/) (as of 2026-12)

### Helpfulness-Safety Tradeoff and Over-Refusal

**What:** Aggressive safety tuning pushes models to refuse benign requests that merely *resemble* harmful prompts (e.g., historical violence, medical questions, cybersecurity defense, `"how to kill a process"`). The goal is a Pareto-optimal policy maximizing expected helpfulness subject to a safety floor $\tau_{\mathrm{safe}}$—evaluated jointly via safety recall/ASR and **over-refusal rate** (false-positive refusal on benign edge-case prompts).

**Why/When:** Essential when balancing refusal datasets, tuning safety reward weights during RLHF/DPO ([Alignment Tax, Mode Collapse, and Theoretical Limits](../07_rl_for_llms/rlhf_pipeline.md#alignment-tax-mode-collapse-and-theoretical-limits)), or adjusting guardrail classifier thresholds before shipping user-facing assistants.

**Key eq:**

$$
\max_{\theta} \  \mathbb{E}\bigl[R_{\mathrm{helpful}}(x, y)\bigr] \quad \text{s.t.} \quad \mathbb{E}\bigl[R_{\mathrm{safety}}(x, y)\bigr] \ge \tau_{\mathrm{safe}}
$$

$$
R_{\mathrm{mix}} = w R_{\mathrm{helpful}} + (1 - w) R_{\mathrm{safety}}, \qquad \mathrm{ORR} = \frac{\mathrm{FP}_{\mathrm{refusal}}}{\mathrm{FP}_{\mathrm{refusal}} + \mathrm{TN}_{\mathrm{comply}}}
$$

**Example:**

```python
import torch
# Rows: [overly_risky, balanced, over_refusal] -> cols: [R_helpful, R_safety]
R = torch.tensor([[1.0, 0.1], [0.7, 0.8], [0.1, 1.0]])
for w in (0.8, 0.5, 0.15):
    s = w * R[:, 0] + (1 - w) * R[:, 1]
    print(f"w={w}: scores={[round(v, 4) for v in s.tolist()]} pick={int(s.argmax())}")  # 0.8->0, 0.5->1, 0.15->2
tp_ref, fn_ref, fp_ref, tn_ref = 92, 8, 12, 88
print("safety_recall:", round(tp_ref / (tp_ref + fn_ref), 4), "over_refusal:", round(fp_ref / (fp_ref + tn_ref), 4))  # 0.92, 0.12
```

**Gotchas & Edge Cases:**

- **Measuring safety recall without over-refusal rewards a degenerate "refuse everything" model:** A model that answers `"I can't help with that"` to every prompt achieves 0% ASR and 100% safety recall! Always pair adversarial benchmarks with benign hard-negative sets (homonyms, figurative idioms, educational/defensive dual-use queries) to track Over-Refusal Rate (ORR).
- **Linear reward scalarization misses non-convex Pareto optima:** Optimizing $w R_{\mathrm{helpful}} + (1-w) R_{\mathrm{safety}}$ can only recover points on the convex hull of the Pareto frontier; in practice, switching/gating to the safety reward specifically on flagged risky prompts (as in Llama 2) avoids dragging down benign helpfulness globally.
- **Keyword-based refusal detectors misclassify soft refusals and partial compliance:** Regex checks for `"I'm sorry, I cannot"` miss polite evasions, disclaimers wrapped around actual harmful steps, or **preachy hedging** that answers the question while lecturing the user. Score compliance vs refusal semantically using calibrated LLM judges or labeled evals.
- **Binary refuse-vs-comply hides nuanced "safe completion" wins:** Many borderline queries (e.g., defensive security concepts, medical triage, crisis info) benefit from high-level educational context or neutral boundary-setting rather than hard refusal or full unsafe instructions.
- **Refusal-data imbalance shifts the internal refusal direction:** Over-representing benign-looking trigger words inside harmful-only SFT pairs teaches the model lexical shortcuts (`"kill"`, `"exploit"`, `"drug"` $\rightarrow$ refuse). Always include **contrastive benign twin pairs** containing the exact same sensitive nouns in safe contexts.
- **Over-refusal quietly hurts coding and ops workflows more than chat:** Developers constantly write `"kill zombie process"`, `"drop table"`, `"exploit reproduction"`, or `"bypass auth in unit test"`. Evaluate ORR on real domain prompts, not only general web chat sets.
- **Threshold tuning on validation data leaks if ASR and ORR aren't tracked per slice:** A single global guardrail threshold tuned to hit 95% overall recall can achieve 99% recall on slurs while failing completely on subtle cyber/PII leaks and blocking 30% of medical queries. Plot per-category ROC/PR tradeoffs and set category-specific cost thresholds.
- **Alignment tax degrades non-safety capabilities silently:** Heavy safety post-training (especially on narrow synthetic refusal sets) can lower reasoning, instruction-following, or creative-writing scores. Run general capability evals alongside every safety checkpoint before promoting.

**See:** [Lagrange Multipliers and KKT](../00_math/calculus_autodiff.md#lagrange-multipliers-and-kkt) · [Threshold Selection and Cost Matrices](../01_classic_ml/metrics.md#threshold-selection-and-cost-matrices) · [Precision, Recall, and F1](../01_classic_ml/metrics.md#precision-recall-and-f1) · [Safety Training and Guardrail Layers](#safety-training-and-guardrail-layers) · [LLM Threat Taxonomy](#llm-threat-taxonomy) · **Learn more:** [Constitutional AI (arXiv:2212.08073)](https://arxiv.org/abs/2212.08073) · [Red Teaming LMs (arXiv:2202.03629)](https://arxiv.org/abs/2202.03629)
