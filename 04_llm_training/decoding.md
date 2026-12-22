# Decoding and Sampling Strategies
> Scope: greedy and beam search, temperature, top-k/top-p/min-p sampling, repetition penalties, contrastive decoding, constrained decoding and the link to Best-of-N · **Related:** [README.md](README.md) · [pretraining_scaling.md](pretraining_scaling.md) · [prompting.md](prompting.md) · [prediction_heads.md](../03_transformers/prediction_heads.md) · [probability_stats.md](../00_math/probability_stats.md) · **Source:** HG Part I + broader LLM

### Greedy Decoding and Beam Search

**What:** Greedy decoding picks $\arg\max_v P(v \mid x_{\lt t})$ at every step: fast, deterministic and myopic. Beam search keeps the $B$ highest-scoring partial sequences by summed log-probability and returns the best finished one. A length-normalised score $\frac{1}{\lvert y\rvert^{\alpha_{\mathrm{len}}}}\sum_i \log P(y_i \mid y_{\lt i})$ stops the search from favoring short outputs.

**Why/When:** Greedy suits code and factual QA; beam search ($B$ of 4–8) suits translation and summarization with one correct answer, and is a poor default for open-ended generation.

**Key eq:**

$$\mathrm{score}(y) = \frac{1}{\lvert y\rvert^{\alpha_{\mathrm{len}}}} \sum_{i=1}^{\lvert y\rvert} \log P(y_i \mid y_{\lt i}), \qquad \alpha_{\mathrm{len}} \in [0.6, 1.0]$$

**Example:**

```python
import math
P1 = {"A": 0.6, "B": 0.4}
P2 = {"A": {"x": 0.4, "y": 0.3, "z": 0.3}, "B": {"x": 0.9, "y": 0.1}}
g1 = max(P1, key=P1.get); g2 = max(P2[g1], key=P2[g1].get)
print(g1 + g2, round(P1[g1] * P2[g1][g2], 4))             # Ax 0.24 : greedy path and its probability
beams = sorted(((math.log(p), k) for k, p in P1.items()), reverse=True)[:2]
best = max((lp + math.log(q), k + t) for lp, k in beams for t, q in P2[k].items())
print(best[1], round(math.exp(best[0]), 4))               # Bx 0.36 : beam B=2 path and probability
for L, lp in [(2, -2.0), (4, -2.6)]:                      # raw vs length-normalised score, alpha=1
    print(L, lp, round(lp / L, 4))                        # 2 -2.0 -1.0 / 4 -2.6 -0.65
```

**Gotchas & Edge Cases:**

- **Greedy is not sequence-optimal:** the locally best first token **A** (0.6) leads to a path of probability **0.24**, while the beam finds **Bx** at **0.36**. An early low-probability choice can enable a globally better sequence.
- **Beam search curse:** a larger $B$ finds higher-likelihood sequences, but in open-ended generation those are often generic, repetitive or truncated, and quality can fall as $B$ grows. Use beams for tasks with a single right answer, and sampling otherwise.
- **Short-sequence bias:** raw summed log-probability always favors fewer tokens. In the example, $-2.0$ over 2 tokens beats $-2.6$ over 4, but normalised by length ($\alpha_{\mathrm{len}}=1$) the 4-token sequence wins at $-0.65$ versus $-1.0$. Libraries differ on the exponent convention (HuggingFace `length_penalty` is an exponent on length), so check the sign before tuning.
- **Beam collapse:** beams share prefixes and often converge to near-duplicates. Diverse beam search splits beams into $G$ groups with a dissimilarity penalty, which helps candidate generation for reranking but adds hyperparameters.
- **Cost:** $B\times$ the compute, and the KV cache must be copied or reordered per beam as hypotheses fork (see [KV Cache Mechanics and Memory Sizing](../05_llm_systems/inference_serving.md#kv-cache-mechanics-and-memory-sizing)).
- **Greedy repetition loops:** feeding back its own argmax makes a repeated phrase self-reinforcing. Add a mild penalty, an n-gram block, or switch to sampling (see [Repetition Penalties and Contrastive Decoding](#repetition-penalties-and-contrastive-decoding)).
- **Deterministic is not bit-reproducible:** near-ties flip the argmax when kernels reduce in a different order, for example at batch size 1 versus 64. Pin batch-invariant kernels if you need exact replay.
- **Work in log space:** multiplying probabilities of a 500-token output underflows, so sum log-probabilities (see [Log-Space Arithmetic and Log-Sum-Exp](../00_math/calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp)).
- **EOS handling:** finished hypotheses compete with unfinished ones, so compare with the same normalisation and decide when to stop (best-finished versus $B$ finished); a mismatch quietly prefers early EOS.

**See:** [Temperature Scaling and Stochastic Sampling](#temperature-scaling-and-stochastic-sampling) · [Language Modeling Head](../03_transformers/prediction_heads.md#language-modeling-head) · [Perplexity](../00_math/information_theory.md#perplexity) · [Prefill vs Decode Compute Characteristics](../05_llm_systems/inference_serving.md#prefill-vs-decode-compute-characteristics) · [Speculative Decoding in Production Serving](../05_llm_systems/speculative_decoding.md#speculative-decoding-in-production-serving) · **Learn more:** [HF generation strategies](https://huggingface.co/docs/transformers/en/generation_strategies) · [Beam search (Wikipedia)](https://en.wikipedia.org/wiki/Beam_search)

---

### Temperature Scaling and Stochastic Sampling

**What:** Temperature divides logits by $T$ before the softmax: $T \lt 1$ sharpens toward argmax, $T=1$ is the model's own distribution and $T \gt 1$ flattens toward uniform. Stochastic sampling then draws a token from $P_T$. The canonical softmax card is [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature); this card covers the decoding specifics.

**Why/When:** Typical settings are $T$ around 0.7 for factual tasks, 1.0–1.2 for creative writing, and greedy for code and math; any method that needs several distinct samples (pass@k, self-consistency, Best-of-N) requires $T \gt 0$.

**Key eq:**

$$P_T(v) = \frac{e^{z_v/T}}{\sum_u e^{z_u/T}}, \qquad x = \arg\max_v \left(\frac{z_v}{T} + G_v\right), \quad G_v = -\log(-\log U_v)$$

**Example:**

```python
import torch
torch.manual_seed(0)
z = torch.tensor([2.0, 1.0, 0.0])
for T in (0.5, 1.0, 2.0):
    print(T, [round(v, 4) for v in torch.softmax(z / T, 0).tolist()])
# 0.5 [0.8668, 0.1173, 0.0159] / 1.0 [0.6652, 0.2447, 0.09] / 2.0 [0.5065, 0.3072, 0.1863]
u = torch.rand(100000, 3).clamp_min(1e-12)               # Gumbel-max trick at T=1
pick = (z + (-torch.log(-torch.log(u)))).argmax(1)
print([round(v, 2) for v in (torch.bincount(pick, minlength=3) / 100000).tolist()])   # [0.67, 0.24, 0.09]
print([round(v, 2) for v in torch.softmax(z, 0).tolist()])                              # [0.67, 0.24, 0.09]
```

**Gotchas & Edge Cases:**

- **Zero temperature divides by zero:** special-case it as argmax. Many APIs map 0 to greedy (vLLM treats $T \lt 10^{-5}$ as greedy), while some libraries reject non-positive values, so check which. A tiny $T$ such as $10^{-6}$ overflows FP16 logits (above 65504), so keep logits in FP32 when $T$ is small.
- **Scale logits, not probabilities:** dividing probabilities by $T$ is wrong. The equivalent probability-space form is $p^{1/T}$ renormalised.
- **Order changes the sampler:** applying $T$ before top-p changes the nucleus size, so the same settings give different token sets in different engines. HuggingFace puts temperature before top-k and top-p, while llama.cpp defaults to temperature last; log the full stack (see [Top-k, Top-p, and Min-p Sampling](#top-k-top-p-and-min-p-sampling)).
- **Post-trained models are already sharp:** RLHF and distillation lower entropy, so $T=1$ gives little variety and raising $T$ trades diversity for incoherence quickly. Prompting the model to verbalize a distribution over responses is a separate lever.
- **Rollout and training temperature must match:** in RL, the logprobs used in the loss must be computed at the same temperature the tokens were sampled at (divide training logits by the stored $T$), otherwise the policy gradient is biased (see [Sequence-Level and Clipped Importance Ratios](../07_rl_for_llms/policy_optimization.md#sequence-level-and-clipped-importance-ratios)).
- **Sampling is not reproducible by default:** seeds fix the RNG, but batch composition and kernel choice still change logits slightly, so a fixed seed does not guarantee identical text across batch sizes or hardware.
- **Invalid probabilities crash `torch.multinomial`:** NaN or negative values raise an error, and an all-`-inf` row gives NaN after softmax. Guarantee at least one finite logit per row.
- **Gumbel noise needs care:** clamp $U$ away from 0 and use FP32, otherwise $\log(0)$ gives infinities (the example clamps at $10^{-12}$). The Gumbel-max trick reproduces softmax sampling exactly: empirical frequencies match at **0.67 / 0.24 / 0.09**.
- **Sampling versus calibration temperature:** the same knob has two jobs. Post-hoc calibration fits $T$ on validation negative log-likelihood to fix over-confidence, which is unrelated to choosing a creative decoding setting (see [Calibration, Brier Score, and ECE](../01_classic_ml/metrics.md#calibration-brier-score-and-ece)).

**See:** [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · [Core ML Distributions](../00_math/probability_stats.md#core-ml-distributions) · [Monte Carlo and Importance Sampling](../00_math/probability_stats.md#monte-carlo-and-importance-sampling) · [Shannon Entropy](../00_math/information_theory.md#shannon-entropy) · [Greedy Decoding and Beam Search](#greedy-decoding-and-beam-search) · **Learn more:** [HF generation strategies](https://huggingface.co/docs/transformers/en/generation_strategies) · [Neural Text Degeneration (Holtzman et al.)](https://arxiv.org/abs/1904.09751)

---

### Top-k, Top-p, and Min-p Sampling

**What:** Three truncations cut the low-probability tail before sampling. Top-k keeps the $k$ most likely tokens, top-p (nucleus) keeps the smallest set whose cumulative mass reaches $p_{\mathrm{top}}$, and min-p keeps tokens with probability at least $p_{\mathrm{min}}\,P_{\max}$. Top-p and min-p adapt to how peaked the distribution is; fixed top-k does not.

**Why/When:** Open-ended generation defaults (top-p 0.9–0.95, or min-p around 0.1, often with $T$ near 1); the filters remove garbage tail tokens that make pure sampling incoherent.

**Key eq:**

$$V_{\mathrm{nuc}} = \min\left\lbrace S : \sum_{v \in S} P(v) \ge p_{\mathrm{top}} \right\rbrace, \qquad V_{\mathrm{minp}} = \left\lbrace v : P(v) \ge p_{\mathrm{min}}\,P_{\max} \right\rbrace$$

**Example:**

```python
import torch
def keep_counts(p, k=3, top_p=0.85, min_p=0.1):
    s = torch.tensor(p).sort(descending=True).values; c = s.cumsum(0)
    n_p = int((c - s < top_p).sum())                      # keep token if mass BEFORE it is below top_p
    return min(k, len(p)), n_p, int((s >= min_p * s[0]).sum())   # top-k, top-p, min-p
peaked, flat = [0.92, 0.04, 0.02, 0.01, 0.01], [0.30, 0.25, 0.20, 0.15, 0.10]
print(keep_counts(peaked))                                # (3, 1, 1)
print(keep_counts(flat))                                  # (3, 4, 5)
hot = torch.softmax(torch.tensor(peaked).log() / 2.0, 0)  # temperature 2 BEFORE the filters
print(keep_counts(hot.tolist()), [round(v, 4) for v in hot.tolist()])   # (3, 3, 5) [0.6392, 0.1333, 0.0942, 0.0666, 0.0666]
```

**Gotchas & Edge Cases:**

- **Filter order matters:** the common stack is `temperature -> top_k -> top_p -> min_p`, each stage renormalising before the next. In the example, temperature 2 first grows the nucleus from 1 to **3** tokens and the min-p set from 1 to **5**; truncating first and applying temperature afterward gives a different token set. llama.cpp defaults to temperature last, so confirm the order per engine and log the whole sampler stack with every eval.
- **`top_p` always keeps at least one token:** keep a token when the cumulative mass **before** it is below $p_{\mathrm{top}}$ (the `c - s < top_p` test), so the top token survives even if its probability exceeds $p_{\mathrm{top}}$. A naive `cumsum <= top_p` mask can empty the set; HuggingFace guards this with `min_tokens_to_keep=1`. `top_p=1.0` disables the filter.
- **`min_p` is relative to the top probability:** the threshold is $p_{\mathrm{min}}P_{\max}$, so with $P_{\max}=0.92$ and $p_{\mathrm{min}}=0.1$ only tokens at or above 0.092 survive, but a flat distribution with $P_{\max}=0.30$ lets in anything at or above 0.03. In the HF/vLLM order $P_{\max}$ is measured after temperature so $T$ changes the cutoff (llama.cpp applies min-p before temperature).
- **Fixed top-k fits neither case:** on the peaked row $k=3$ keeps 3 tokens where 1 carries 92% of the mass, and on the flat row $k=3$ drops the 0.15 and 0.10 tokens that are legitimate options. Top-p keeps 1 and 4, min-p keeps 1 and 5.
- **"Off" sentinels differ across engines:** HF uses `0` to disable top-k and raises on `-1`; vLLM accepts `0` or `-1`; llama.cpp treats `<=0` as the full vocab. HF also applies a default `top_k=50` whenever `do_sample=True` unless you pass `top_k=0`. `top_p=1.0` or `min_p=0.0` disables the others.
- **Combining filters intersects them:** top-k plus top-p keeps only tokens that pass both, so one filter can hide the other. Ablate one at a time before stacking.
- **Cost on large vocabularies:** sorting $V=128\text{k}$ logits per row per step is $O(V\log V)$. Engines prefilter with a cheap top-k before the sort, which slightly changes the nucleus.
- **Logprobs differ before and after filtering:** the probability of a sampled token under the filtered, renormalised distribution is not its raw model probability. For RL or likelihood evaluation of sampled text, state which one you store; training on raw logprobs of top-p samples is off-policy.
- **High-temperature claims are workload-specific:** the min-p authors report it stays coherent at higher $T$ than top-p, but results depend on model and task, so verify on your own evaluation.

**See:** [Temperature Scaling and Stochastic Sampling](#temperature-scaling-and-stochastic-sampling) · [Greedy Decoding and Beam Search](#greedy-decoding-and-beam-search) · [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · [Top-K and Noisy Top-K Routing](../03_transformers/moe.md#top-k-and-noisy-top-k-routing) · [Shannon Entropy](../00_math/information_theory.md#shannon-entropy) · **Learn more:** [Neural Text Degeneration (Holtzman et al.)](https://arxiv.org/abs/1904.09751) · [Top-p sampling (Wikipedia)](https://en.wikipedia.org/wiki/Top-p_sampling) · [Min-p sampling](https://arxiv.org/abs/2407.01082)

---

### Repetition Penalties and Contrastive Decoding

**What:** A repetition penalty lowers the logit of tokens already generated: positive logits are divided by $\theta_{\mathrm{rep}}$ and negative ones multiplied by it. Frequency and presence penalties subtract from the logit instead. Contrastive decoding scores tokens by expert minus amateur log-probability, inside a plausibility set, which removes generic and repetitive continuations.

**Why/When:** Fighting loops under greedy or low-temperature decoding, and improving coherence and factuality of long-form text when two models sharing a tokenizer are available.

**Key eq:**

$$z'_v = z_v / \theta_{\mathrm{rep}}\ \text{if}\ z_v \gt 0, \qquad z'_v = z_v\,\theta_{\mathrm{rep}}\ \text{if}\ z_v \lt 0, \qquad \theta_{\mathrm{rep}} \gt 1$$

$$z'_v = z_v - \alpha_{\mathrm{freq}}\,\mathrm{count}(v) - \beta_{\mathrm{pres}}\,\mathbf{1}[v \in \text{generated}]$$

$$x_t = \arg\max_{v \in V_{\mathrm{head}}} \left[\log P_{\mathrm{exp}}(v) - \log P_{\mathrm{ama}}(v)\right], \quad V_{\mathrm{head}} = \left\lbrace v : P_{\mathrm{exp}}(v) \ge \alpha_{\mathrm{cd}} \max_u P_{\mathrm{exp}}(u) \right\rbrace$$

**Example:**

```python
import torch
z = torch.tensor([2.0, -1.0, 0.5]); seen = [0, 1]; th = 1.5
bad = z.clone(); bad[seen] = z[seen] / th                  # buggy: divide every seen logit
good = z.clone(); good[seen] = torch.where(z[seen] > 0, z[seen] / th, z[seen] * th)
r = lambda v: [round(x, 4) + 0.0 for x in v.tolist()]
print(r(bad), r(good))                                     # [1.3333, -0.6667, 0.5] [1.3333, -1.5, 0.5]
print(r(torch.softmax(z, 0)), r(torch.softmax(good, 0)))   # [0.7856, 0.0391, 0.1753] [0.6696, 0.0394, 0.291]
pe, pa = torch.tensor([0.5, 0.3, 0.2]), torch.tensor([0.7, 0.1, 0.2])   # expert / amateur probs
cd = torch.where(pe >= 0.1 * pe.max(), pe.log() - pa.log(), torch.tensor(float("-inf")))
print(cd.argmax().item(), r(cd))                           # 1 [-0.3365, 1.0986, 0.0]
print(pe.argmax().item())                                  # 0 : expert alone would pick token 0
```

**Gotchas & Edge Cases:**

- **Negative-logit bug:** dividing a negative logit by $\theta_{\mathrm{rep}} \gt 1$ makes it less negative, so the repeated token is **promoted**. Token 1 goes from -1.0 to **-0.6667** with the naive divide, versus **-1.5** with the correct multiply. Always branch on sign (`torch.where(z > 0, z / th, z * th)`), as HuggingFace does; hand-rolled samplers often get this wrong.
- **The penalty is not shift-invariant:** softmax ignores adding a constant to all logits, but the multiplicative penalty does not, because a shift flips signs and changes the effect. Applying it to log-probabilities (all $\le 0$) always multiplies and is much stronger than on raw logits, so strength is model-specific.
- **Which tokens count:** HuggingFace's `repetition_penalty` covers prompt tokens as well as generated ones, which hurts extraction, RAG quoting and copying. Frequency and presence penalties in OpenAI-style APIs apply to generated text only, and some servers expose both, so check scope.
- **Legitimate repetition:** code, JSON keys, closing braces, numbers and names repeat on purpose. A penalty breaks them, so use none or a small value there, or use constrained decoding (see [Constrained and Grammar-Guided Decoding](#constrained-and-grammar-guided-decoding)).
- **Penalty treats symptoms:** loops come from self-reinforcing probability under greedy or low $T$. Prefer sampling or a higher $T$ first; `no_repeat_ngram_size` hard-bans an n-gram, which also blocks a name or phrase that must recur.
- **Frequency versus presence:** frequency grows with count, presence is a flat one-time cost, and API values usually sit in $[-2, 2]$ where negative values encourage repetition. Both are additive in logit units, so their effect depends on the logit scale.
- **Contrastive decoding needs a shared vocabulary:** the amateur must use the same tokenizer, and both models run every step for about $2\times$ compute. The amateur's size matters, and the plausibility threshold is typically $\alpha_{\mathrm{cd}}=0.1$.
- **Without the plausibility set it picks junk:** the contrast rewards tokens the amateur finds even less likely, including tokens the expert itself considers nearly impossible. In the example all three tokens pass $\alpha_{\mathrm{cd}}=0.1$ and contrast picks token **1** (score `1.0986`) over the expert's token 0; a tail token with $P_{\mathrm{exp}}=0.01$, $P_{\mathrm{ama}}=0.0001$ would score `4.6052` but is excluded.
- **Two different algorithms share a name:** HuggingFace `penalty_alpha` with `top_k` is *contrastive search* (a hidden-state similarity penalty, Su et al.), which is not expert-amateur *contrastive decoding* (Li et al.).

**See:** [Greedy Decoding and Beam Search](#greedy-decoding-and-beam-search) · [Temperature Scaling and Stochastic Sampling](#temperature-scaling-and-stochastic-sampling) · [Tokenization Failure Modes](../03_transformers/tokenization.md#tokenization-failure-modes) · [KL Divergence](../00_math/information_theory.md#kl-divergence) · [Language Modeling Head](../03_transformers/prediction_heads.md#language-modeling-head) · **Learn more:** [Contrastive Decoding (Li et al.)](https://arxiv.org/abs/2210.15097) · [HF generation strategies](https://huggingface.co/docs/transformers/en/generation_strategies)

---

### Constrained and Grammar-Guided Decoding

**What:** Constrained decoding restricts each step to tokens that keep the output inside a formal language, such as a JSON schema, regex or context-free grammar. A parser state yields a token mask $M_t$; disallowed logits are set to $-\infty$ and the rest renormalised. Output is guaranteed syntactically valid, with no parse failures or retries.

**Why/When:** Whenever the consumer is a program rather than a human: tool calls, API backends, data extraction, SQL or code fragments.

**Key eq:**

$$P'(v \mid x_{\lt t}) = \frac{P(v \mid x_{\lt t})}{Z_t}\,\mathbf{1}[v \in M_t], \qquad Z_t = \sum_{u \in M_t} P(u \mid x_{\lt t})$$

**Example:**

```python
import torch
vocab = ["7", "42", "x", "}", "-", "."]
logits = torch.tensor([1.0, 0.5, 2.5, 1.5, 0.0, 0.2])     # unconstrained model prefers "x"
allowed = {"start": {"7", "42", "-"}, "digits": {"7", "42", "}"}}   # DFA state -> legal tokens
def step(state):
    m = torch.tensor([t in allowed[state] for t in vocab])
    p = torch.softmax(logits.masked_fill(~m, float("-inf")), 0)
    return [round(v, 4) for v in p.tolist()], round(torch.softmax(logits, 0)[m].sum().item(), 4)
print(step("start"))                                       # ([0.5065, 0.3072, 0.0, 0.0, 0.1863, 0.0], 0.2308)
print(step("digits"))                                      # ([0.3072, 0.1863, 0.0, 0.5065, 0.0, 0.0], 0.3805)
```

**Gotchas & Edge Cases:**

- **Tokens are not grammar symbols:** a single token like `"42"` or `"},"` spans several grammar terminals, so a character-level check is not enough. Engines such as Outlines precompute, for each automaton state, which vocabulary tokens keep the string valid; XGrammar does the equivalent for context-free grammars.
- **Regular versus context-free:** a regex or finite-state machine handles flat JSON, enums and dates, but arbitrarily nested or balanced structures need a pushdown automaton or grammar engine because an FSM cannot count brackets.
- **Mask before truncation:** apply the grammar mask first, then temperature, top-k and top-p. If top-p runs first, the legal tokens may all fall in the removed tail and leave an empty set (see [Top-k, Top-p, and Min-p Sampling](#top-k-top-p-and-min-p-sampling)).
- **Low retained mass signals a fight with the schema:** in the example the model puts only **0.2308** of its mass on legal tokens at the start state. Forcing structure then pulls content toward tokens the model finds unlikely, hurting quality. Put the schema in the prompt or fine-tune so the model agrees with the grammar.
- **Local renormalisation distorts the distribution:** masking and renormalising at each step is not the same as sampling from the model conditioned on a valid whole sequence, so completions can be biased toward high-mass early choices.
- **Valid structure is not valid content:** a schema guarantees types and keys, not truthful or consistent values. Validate business rules separately (see [Structured Output Prompting](prompting.md#structured-output-prompting)).
- **Truncation and runaway whitespace:** hitting `max_tokens` mid-object still produces invalid JSON, and a grammar that allows unbounded whitespace lets the model emit spaces forever. Permit EOS only in accepting states, bound whitespace, and reserve a token budget.
- **Compile cost and coverage:** building the index for a schema can take on the order of 1–5 s depending on schema size, so cache it by schema hash; engines support a subset of JSON Schema features, and unsupported keywords are rejected or ignored depending on the engine.
- **Interactions:** speculative-decoding drafts and every beam need their own grammar state, and reported logprobs may be from the masked or the raw distribution, so document which (see [Speculative Decoding in Production Serving](../05_llm_systems/speculative_decoding.md#speculative-decoding-in-production-serving)).

**See:** [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · [Special Tokens and Chat Templates](../03_transformers/tokenization.md#special-tokens-and-chat-templates) · [Structured Output Prompting](prompting.md#structured-output-prompting) · [Causal and Padding Masks](../03_transformers/attention.md#causal-and-padding-masks) · **Learn more:** [Outlines](https://github.com/dottxt-ai/outlines) · [HF generation strategies](https://huggingface.co/docs/transformers/en/generation_strategies)

---

### Sampling Diversity and Best-of-N Link

**What:** Diversity comes from temperature, truncation filters and penalties, and is measured by distinct-n or by the number of unique outputs. Best-of-N draws $N$ samples and keeps the one a reward model, verifier or vote prefers; its canonical card lives in [Best-of-N Sampling and Majority Voting](../08_reasoning/test_time_scaling.md#best-of-n-sampling-and-majority-voting). The unbiased pass@k estimator turns $n$ samples with $c$ correct into a success rate.

**Why/When:** RL rollouts need varied samples, pass@k evaluation and self-consistency need distinct answers, and Best-of-N only helps if the $N$ candidates actually differ.

**Key eq:**

$$\mathrm{pass@}k = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}, \qquad \text{distinct-}n = \frac{N_{\mathrm{uniq}}(n)}{N_{\mathrm{all}}(n)}$$

**Example:**

```python
from math import comb
n, c = 10, 3                                               # 10 samples, 3 correct
pk = lambda k: 1 - comb(n - c, k) / comb(n, k)             # unbiased pass@k
print([round(pk(k), 4) for k in (1, 5, 10)])               # [0.3, 0.9167, 1.0]
p = c / n
print([round(1 - (1 - p) ** k, 4) for k in (1, 5, 10)])    # [0.3, 0.8319, 0.9718] : plug-in estimate
samples = ["a b c", "a b c", "a b d", "x y z"]
toks = [t for s in samples for t in s.split()]
print(round(len(set(toks)) / len(toks), 4), len(set(samples)) / len(samples))   # 0.5833 0.75 : distinct-1, unique samples
```

**Gotchas & Edge Cases:**

- **Same seed across a batch gives duplicates:** $N$ requests with one fixed seed return identical text, so Best-of-N wastes its budget. Use the `n=` parameter, per-sample seeds, and deduplicate (the example has 3 unique of 4 samples) before scoring.
- **Post-trained models collapse modes:** low entropy means $N$ samples are often near-identical. More temperature buys diversity at a quality cost, so combine min-p, prompt variation or verbalized sampling rather than relying on $T$ alone (see [Top-k, Top-p, and Min-p Sampling](#top-k-top-p-and-min-p-sampling)).
- **Use the unbiased pass@k:** the plug-in $1-(1-c/n)^k$ is biased low, **0.8319** versus the unbiased **0.9167** at $k=5$, and it cannot reach 1.0 at $k=n$. The estimator needs $n \ge k$.
- **Diversity-quality tradeoff by k:** raising $T$ lowers pass@1 but raises pass@k for large $k$, so choose the temperature for the budget: low for a single answer, higher when $N$ is large.
- **Best-of-N exploits its scorer:** more samples find more reward-model errors, so the gain saturates and then reverses under reward hacking; verifiers are safer than learned scores. See [Reward Overoptimization and Goodhart Dynamics](../07_rl_for_llms/reward_models.md#reward-overoptimization-and-goodhart-dynamics) and [Best-of-N Sampling and Majority Voting](../08_reasoning/test_time_scaling.md#best-of-n-sampling-and-majority-voting).
- **Majority vote needs extractable answers and independent errors:** if samples repeat the same wrong answer, voting amplifies it (see [Chain-of-Thought and Self-Consistency](prompting.md#chain-of-thought-and-self-consistency)).
- **Cost is N times the decode tokens:** prefill is shared when prompt caching is on, but decode memory and latency scale with $N$ (see [Prefix Caching and RadixAttention](../05_llm_systems/inference_serving.md#prefix-caching-and-radixattention)).
- **Lexical metrics mislead:** distinct-n and self-BLEU reward surface noise, so high distinct-n can still mean the same solution reworded. Cluster by embedding or by final answer for real diversity. Distinct-1 here is **0.5833** while unique samples are **0.75**.
- **Keep the sampler stack identical across draws:** and across compared systems, or differences in diversity come from settings rather than models.

**See:** [Greedy Decoding and Beam Search](#greedy-decoding-and-beam-search) · [Temperature Scaling and Stochastic Sampling](#temperature-scaling-and-stochastic-sampling) · [Monte Carlo and Importance Sampling](../00_math/probability_stats.md#monte-carlo-and-importance-sampling) · [Expectation, Variance, and Covariance](../00_math/probability_stats.md#expectation-variance-and-covariance) · [SFT as RL Ceiling and Format Priming](sft.md#sft-as-rl-ceiling-and-format-priming) · [Best-of-N Sampling and Majority Voting](../08_reasoning/test_time_scaling.md#best-of-n-sampling-and-majority-voting) · **Learn more:** [Min-p sampling](https://arxiv.org/abs/2407.01082) · [HF generation strategies](https://huggingface.co/docs/transformers/en/generation_strategies)
