# Speculative Decoding
> Scope: lossless rejection-sampling verification, acceptance and speedup math, draft models / Medusa / EAGLE / MTP, n-gram and tree drafting, and production serving trade-offs · **Related:** [README.md](README.md) · [inference_serving.md](inference_serving.md) · [gpu_fundamentals.md](gpu_fundamentals.md) · [compression.md](../04_llm_training/compression.md) · [prediction_heads.md](../03_transformers/prediction_heads.md) · **Source:** HG Part I + broader LLM

### Lossless Speculative Decoding and Rejection Sampling

**What:** Speculative decoding drafts $K$ tokens cheaply from a model $q$, then verifies all of them in one target forward pass. A draft token $x$ is accepted with probability $\min(1, p(x)/q(x))$; on the first rejection, sample from the residual $\mathrm{norm}(\max(0, p-q))$. The output distribution equals the target $p$ exactly, so decoding gets faster with no quality change.

**Why/When:** Cuts latency of memory-bound autoregressive decode, because one read of the weights verifies several tokens. Used by vLLM, TensorRT-LLM and Hugging Face assisted generation with draft models, Medusa/EAGLE heads, MTP modules and n-gram lookup.

**Key eq:**

$$P(\text{draft emits } x \text{ and it is accepted}) = q(x)\min\left(1, \frac{p(x)}{q(x)}\right) = \min(p(x), q(x))$$

$$p_{\mathrm{res}}(x) = \frac{\max(0, p(x)-q(x))}{\sum_{y}\max(0, p(y)-q(y))}, \qquad P(\text{emit } x) = \min(p(x), q(x)) + \left(1 - \sum_y \min(p(y), q(y))\right)p_{\mathrm{res}}(x) = p(x)$$

**Example:**

```python
import torch
p = torch.tensor([0.5, 0.3, 0.2]); q = torch.tensor([0.2, 0.6, 0.2])   # target p, draft q
acc = torch.minimum(p, q)                     # P(draft emits x and it is accepted)
res = (p - q).clamp_min(0); res = res / res.sum()                      # norm(max(0, p - q))
rej = 1 - acc.sum()                           # total rejection probability
print([round(v, 4) for v in acc.tolist()], [round(v, 4) for v in res.tolist()], round(rej.item(), 4))  # [0.2, 0.3, 0.2] [1.0, 0.0, 0.0] 0.3
print([round(v, 4) for v in (acc + rej * res).tolist()])               # [0.5, 0.3, 0.2] equals p
print([round(v, 4) for v in (acc + rej * p).tolist()])                 # [0.35, 0.39, 0.26] wrong: resample from p
```

**Gotchas & Edge Cases:**

- **Skipping the residual breaks losslessness:** Accepting with $\min(1,p/q)$ and then resampling from $p$ (or $q$, or greedy) yields $[0.35, 0.39, 0.26]$ in the example instead of $[0.5, 0.3, 0.2]$. Rejection must resample from $\mathrm{norm}(\max(0,p-q))$, which here puts all residual mass on the token where the target exceeds the draft.
- **Use post-sampler distributions:** $p$ and $q$ must be the distributions actually sampled from, after temperature, top-k/top-p, penalties and grammar masks. Mismatched sampler settings between draft and target break exactness, and a top-p-truncated $p$ has zeros, so drafts landing there are always rejected.
- **Bonus token:** If all $K$ drafts are accepted, sample one extra token from the target's already computed $(K+1)$-th distribution, so one pass emits up to $K+1$ tokens. A rejection at position $j$ emits $j-1$ accepted tokens plus one resampled token, so every pass emits at least one.
- **A rejection discards the suffix:** Drafts after the first rejection were conditioned on the rejected token and are invalid even if they would match; accept the longest prefix only (the `cumprod` pattern in the MTP card).
- **Greedy is the one-hot special case:** At temperature 0, $p$ and $q$ are one-hot, so a draft token is accepted iff it equals the target argmax, and the correction is the target argmax. No random numbers are needed.
- **Shared vocabulary is mandatory:** $p$ and $q$ must be vectors over the same token ids, including padded vocabulary size, chat template and EOS handling. A draft with a different tokenizer cannot be compared elementwise ([Tokenization Failure Modes](../03_transformers/tokenization.md#tokenization-failure-modes)).
- **Lossless in distribution, not bitwise:** Verifying $K+1$ positions in one batched pass changes reduction orders, so logits differ in the last bits from one-token decoding and near-ties can flip under greedy. A fixed seed also gives different samples than non-speculative decoding because random numbers are consumed differently ([Determinism and Seeding](../STYLE.md#determinism-and-seeding)).
- **Compute the ratio in log space:** In FP16, $p/q$ of two tiny probabilities underflows to `0/0 = NaN`. Use FP32 and `exp(logp - logq)` ([Catastrophic Cancellation](../STYLE.md#catastrophic-cancellation)).
- **Not textbook rejection sampling:** The classic scheme needs an envelope $M\ge\max_x p(x)/q(x)$ and loops until acceptance. Speculative sampling needs no $M$, never loops, and always makes progress through the residual correction.

**See:** [Monte Carlo and Importance Sampling](../00_math/probability_stats.md#monte-carlo-and-importance-sampling) · [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · [JS Divergence, TV, and Wasserstein](../00_math/information_theory.md#js-divergence-tv-and-wasserstein) · [Language Modeling Head](../03_transformers/prediction_heads.md#language-modeling-head) · [Prefill vs Decode Compute Characteristics](inference_serving.md#prefill-vs-decode-compute-characteristics) · [Top-k, Top-p, and Min-p Sampling](../04_llm_training/decoding.md#top-k-top-p-and-min-p-sampling) · [Temperature Scaling and Stochastic Sampling](../04_llm_training/decoding.md#temperature-scaling-and-stochastic-sampling) · **Learn more:** [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)

### Acceptance Rate and Speedup Analysis

**What:** With per-token acceptance rate $\alpha_{\mathrm{acc}}=\sum_x\min(p(x),q(x))=1-\mathrm{TV}(p,q)$ and independent acceptances, one target pass emits $(1-\alpha_{\mathrm{acc}}^{K+1})/(1-\alpha_{\mathrm{acc}})$ tokens on average. Dividing by the cost of $K$ draft steps plus one verify pass gives the wall-clock speedup, which peaks at a finite $K$.

**Why/When:** Choosing the draft length $K$, deciding whether a drafter is worth its cost, and sanity-checking vendor speedup claims. HG Part I quotes $\alpha_{\mathrm{acc}}=0.8$, $K=5$ as about 3.7 tokens per step.

**Key eq:**

$$\mathbb{E}[\text{tokens per target pass}] = \sum_{i=0}^{K}\alpha_{\mathrm{acc}}^{i} = \frac{1-\alpha_{\mathrm{acc}}^{K+1}}{1-\alpha_{\mathrm{acc}}}, \qquad \text{speedup} = \frac{1-\alpha_{\mathrm{acc}}^{K+1}}{(1-\alpha_{\mathrm{acc}})(Kc+1)}$$

$$c = \frac{t_{\mathrm{draft}}}{t_{\mathrm{target}}}, \qquad K=1: \quad \text{speedup} \gt 1 \iff \alpha_{\mathrm{acc}} \gt c$$

**Example:**

```python
import random
def tok(a, K): return (1 - a ** (K + 1)) / (1 - a)       # E[tokens per target pass]
def spd(a, K, c): return tok(a, K) / (K * c + 1)         # c = t_draft / t_target
print(round(tok(0.8, 5), 4), round(spd(0.8, 5, 0.1), 4))  # 3.6893 2.4595
print([(K, round(spd(0.8, K, 0.1), 3)) for K in (1, 3, 5, 8, 12)])  # [(1, 1.636), (3, 2.271), (5, 2.46), (8, 2.405), (12, 2.148)]
random.seed(0); n = 200000; tot = 0
for _ in range(n):
    k = 0
    while k < 5 and random.random() < 0.8: k += 1
    tot += k + 1                               # accepted prefix + 1 bonus/resampled token
print(round(tot / n, 3))                       # 3.687 (Monte Carlo, matches 3.6893)
```

**Gotchas & Edge Cases:**

- **Tokens per pass is not $K\alpha_{\mathrm{acc}}$:** With $\alpha_{\mathrm{acc}}=0.8$ and $K=5$, $K\alpha_{\mathrm{acc}}=4$ but the correct value is $3.6893$ (Monte Carlo $3.687$) because a rejection discards the rest of the draft; the count includes the bonus or resampled token.
- **Finite optimal $K$:** At $\alpha_{\mathrm{acc}}=0.8$, $c=0.1$ the speedup is $1.636, 2.271, 2.46, 2.405, 2.148$ for $K=1,3,5,8,12$. Draft cost grows linearly in $K$ while tokens per pass saturates at $1/(1-\alpha_{\mathrm{acc}})=5$.
- **Limits of the formula:** $\alpha_{\mathrm{acc}}\to1$ is $0/0$ with limit $K+1$; $\alpha_{\mathrm{acc}}=0$ yields exactly one token per pass, so speculation can only lose the draft cost.
- **Independence is optimistic:** Real acceptance varies by position and content (code and structured text accept more, open-ended prose less) and decays with draft depth. Log per-position acceptance and mean acceptance length instead of one global $\alpha_{\mathrm{acc}}$.
- **The verify pass is not free:** The formula treats a $(K+1)$-token verify as one memory-bound step. At large batch sizes it becomes compute-bound and the speedup shrinks and can fall below 1 (the production example gives $0.742$ at $B=256$; see [Speculative Decoding in Production Serving](#speculative-decoding-in-production-serving)).
- **Measure $c$, do not infer it:** $c$ is a ratio of measured step times, including kernel launches, sampling and CPU work. An 8B draft for a 70B target has a parameter ratio of $0.114$, but small models run at lower GPU efficiency, so the real $c$ is larger; n-gram lookup has $c\approx0$.
- **Break-even is demanding:** For $K=1$, speculation helps only if $\alpha_{\mathrm{acc}}\gt c$. A weak, expensive drafter gives speedup below 1 for every $K$.
- **Latency vs throughput:** Quoted speedups are for single streams. Under throughput-oriented load, sequences accept different lengths, the verify tensor is padded to $K+1$, and GPU capacity is spent on rejected tokens.
- **Notation drift:** Leviathan et al. write $\gamma$ for draft length and $\alpha$ for acceptance; this wiki uses $K$ and $\alpha_{\mathrm{acc}}$ because $\gamma$ is the RL discount and $\alpha$ is overloaded. Here $c$ is a cost ratio, unrelated to any compression constant.

**See:** [JS Divergence, TV, and Wasserstein](../00_math/information_theory.md#js-divergence-tv-and-wasserstein) · [Expectation, Variance, and Covariance](../00_math/probability_stats.md#expectation-variance-and-covariance) · [Arithmetic Intensity and Roofline Model](gpu_fundamentals.md#arithmetic-intensity-and-roofline-model) · [Prefill vs Decode Compute Characteristics](inference_serving.md#prefill-vs-decode-compute-characteristics) · [Lossless Speculative Decoding and Rejection Sampling](#lossless-speculative-decoding-and-rejection-sampling) · **Learn more:** [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) · [HF: Assisted Generation](https://huggingface.co/blog/assisted-generation)

### Draft Models, Medusa, EAGLE, and MTP

**What:** Draft sources differ in cost and quality. A separate small model shares the target's vocabulary; Medusa adds parallel heads on the target's last hidden state, each guessing a later token independently; EAGLE autoregresses a light decoder over target hidden features plus the sampled token; MTP modules trained during pretraining double as drafters at inference.

**Why/When:** The whole game is raising $\alpha_{\mathrm{acc}}$ while keeping $c$ small. HG Part I reports a draft accuracy of about 0.8 for EAGLE versus about 0.6 for Medusa, and trained-in MTP heads avoid a separate draft model.

**Key eq:**

$$\text{Medusa head } k: \quad P(x_{t+k+1} \mid x_{\le t}) \approx \mathrm{softmax}\left(W_k \cdot \mathrm{ResBlock}_k(h_t)\right)$$

$$\text{EAGLE:} \quad \hat{h}_{t+1} = f_{\mathrm{draft}}\left(h_{\le t},\ e(x_{\le t+1})\right), \qquad \hat{z}_{t+1} = W_{\mathrm{lm}}\hat{h}_{t+1}$$

**Example:**

```python
import torch
draft  = torch.tensor([5, 9, 2, 7])           # K = 4 proposed tokens
target = torch.tensor([5, 9, 3, 7, 1])        # target argmax at K + 1 verified positions
n = int((draft == target[:-1]).int().cumprod(0).sum())   # longest matching prefix
print(n, target[: n + 1].tolist())            # 2 [5, 9, 3]: accepted prefix + target's own token
d, V = 4096, 32000
print(d * V, 4 * d * V)                       # 131072000 524288000: one d x V unembedding per head; 4 heads
```

**Gotchas & Edge Cases:**

- **Prefix-only acceptance:** In the example position 4 matches the target ($7=7$) but is discarded because position 3 failed; `cumprod` zeros everything after the first mismatch. Output is the accepted prefix plus the target's own token at the first mismatch.
- **Medusa heads are independent:** Head $k$ sees only $h_t$, not the draft tokens at $t+1,\dots,t+k$, so accuracy decays with depth and candidates must be combined as a Cartesian-product tree. EAGLE conditions each step on its own previous features and sampled token, which is why it accepts more (about 0.8 vs 0.6 in HG Part I).
- **Typical acceptance is not lossless:** Medusa's optional typical-acceptance scheme accepts candidates above an entropy-dependent probability threshold, raising acceptance at nonzero temperature but changing the output distribution. Exact sampling needs the rejection test; greedy decoding is exact either way.
- **Head memory adds up:** A head with its own $d\times V$ unembedding at $d=4096$, $V=32000$ has $131{,}072{,}000$ parameters; four heads add $524{,}288{,}000$. EAGLE reuses the target's LM head instead. Medusa-1 trains only the heads on a frozen backbone, whereas Medusa-2 also tunes the backbone and so can change base-model quality.
- **Drafters go stale:** Heads trained on a chat corpus (for example ShareGPT) lose acceptance on other domains and after the target is fine-tuned or quantized. Retrain or self-distill on the target's own generations (the [Knowledge Distillation](../04_llm_training/compression.md#knowledge-distillation) card applies, as in DistillSpec).
- **A separate draft model has hidden costs:** A second weight set, its own KV cache, and a second prefill of the prompt (worse time to first token). It must share the tokenizer family, and $c$ is higher than the parameter ratio suggests.
- **MTP drafters:** DeepSeek-V3 style MTP modules are sequential (each conditions on the previous prediction) and reportedly reach roughly 85-90% acceptance on the second token; Meta-style parallel MTP heads behave like Medusa heads. The canonical card is [Multi-Token Prediction Heads](../03_transformers/prediction_heads.md#multi-token-prediction-heads).
- **MoE targets weaken the free-verify window:** Verifying $K+1$ tokens routes them to different experts, so the pass loads the union of those experts' weights and is closer to bandwidth-bound than a dense pass ([Sparse Mixture of Experts](../03_transformers/moe.md#sparse-mixture-of-experts)).
- **Tree drafts are not samples from $q$:** Medusa and EAGLE branches are top-k candidates, not draws from $q$, so the single-chain acceptance rule does not apply; the next card covers tree verification.

**See:** [Multi-Token Prediction Heads](../03_transformers/prediction_heads.md#multi-token-prediction-heads) · [Language Modeling Head](../03_transformers/prediction_heads.md#language-modeling-head) · [Token Embeddings and Weight Tying](../03_transformers/embeddings_positional.md#token-embeddings-and-weight-tying) · [Knowledge Distillation](../04_llm_training/compression.md#knowledge-distillation) · [KV Cache Mechanics and Memory Sizing](inference_serving.md#kv-cache-mechanics-and-memory-sizing) · [Acceptance Rate and Speedup Analysis](#acceptance-rate-and-speedup-analysis) · **Learn more:** [Medusa](https://arxiv.org/abs/2401.10774) · [EAGLE](https://arxiv.org/abs/2401.15077) · [HF: Assisted Generation](https://huggingface.co/blog/assisted-generation)

### N-Gram, Prompt Lookup, and Tree Verification

**What:** N-gram (prompt lookup) drafting needs no model: match the last $n$ context tokens against earlier text and propose the tokens that followed. Tree verification generalizes a chain to several candidate branches checked in one pass with a tree attention mask where each node sees only its ancestors, and position ids follow depth rather than flattened index.

**Why/When:** N-gram lookup helps input-grounded tasks (summarization, code editing, RAG, extraction) at near-zero cost. Tree masks let Medusa, EAGLE-2 and SpecInfer-style systems verify many candidates per pass.

**Key eq:**

$$M_{ij} = 1 \iff j \preceq i \ (j \text{ is } i \text{ or an ancestor of } i), \qquad \mathrm{pos}(i) = L_{\mathrm{ctx}} + \mathrm{depth}(i)$$

**Example:**

```python
import torch
ctx = [7, 3, 9, 4, 1, 3, 9]                   # trailing 2-gram (3, 9) also occurs earlier
def lookup(ctx, n=2, K=3):
    hits = [i for i in range(len(ctx) - n) if ctx[i:i + n] == ctx[-n:]]   # earlier matches
    return ctx[hits[-1] + n:hits[-1] + n + K] if hits else []              # most recent wins
print(lookup(ctx))                            # [4, 1, 3]
parent = [-1, 0, 0, 1, 1, 2]                  # draft tree: parent of node i
mask = torch.eye(6, dtype=torch.int)
for i in range(6):
    j = parent[i]
    while j >= 0: mask[i, j] = 1; j = parent[j]
print(mask.sum(1).tolist(), mask[4].tolist())  # [1, 2, 2, 3, 3, 3] [1, 1, 0, 0, 1, 0]: node 4 sees 0, 1, 4
```

**Gotchas & Edge Cases:**

- **Position ids follow depth:** With RoPE, a node's position is `prefix_len + depth`, not its index in the flattened tree; siblings share a position. Using flattened indices silently lowers acceptance because relative distances are wrong ([Rotary Position Embedding](../03_transformers/embeddings_positional.md#rotary-position-embedding)).
- **Keep the diagonal:** Every row of the tree mask must allow at least itself (`torch.eye` above). A fully masked row makes softmax return NaN ([Causal and Padding Masks](../03_transformers/attention.md#causal-and-padding-masks)). The tree block also concatenates with the all-visible prefix columns, giving shape `[N, L + N]`.
- **Tree size multiplies:** Keeping $\text{top-}[3,2,2]$ candidates per level yields $3+6+12=21$ nodes versus 3 for a chain, and the verify pass costs scale with node count. Large trees push the pass past the roofline ridge into compute-bound territory.
- **Lossless trees need recursive rejection:** For sampling (not greedy), SpecInfer-style multi-draft verification tries siblings in turn, accepting with $\min(1,p'/q)$ and updating $p'\leftarrow\mathrm{norm}(\max(0,p'-q))$ after each rejection. Medusa's typical acceptance is lossy, and a plain top-k tree is exact only for greedy decoding.
- **Rejected branches must vanish from the KV cache:** After verification keep only the accepted path's keys and values (gather them into contiguous slots) and keep rejected nodes out of the prefix cache ([PagedAttention and Virtual KV Blocks](inference_serving.md#pagedattention-and-virtual-kv-blocks)).
- **Arbitrary tree masks defeat the fast causal path:** Standard FlashAttention kernels assume causal or dense masks; tree verification needs mask-aware kernels such as FlexAttention-style code ([FlexAttention, Paged, and Sparse Kernels](flashattention.md#flexattention-paged-and-sparse-kernels)).
- **Match on token ids, not strings:** The same text can tokenize differently with a leading space or after a different prefix, so string-equal n-grams miss. Too small $n$ (1) gives spurious matches; too large rarely matches. vLLM exposes `prompt_lookup_max` and Hugging Face `prompt_lookup_num_tokens`.
- **It fails quietly on open-ended text:** Without repeats the lookup returns nothing, decoding falls back to plain steps, and the cost is only the lookup. HG Part I gives an illustrative 1.5-2x only for repetitive outputs such as code and JSON.
- **Lookup is host work:** A naive scan is $O(\text{context})$ per step on the CPU; at 100k tokens index n-grams in a hash map or suffix structure, or the host becomes the bottleneck.

**See:** [Causal and Padding Masks](../03_transformers/attention.md#causal-and-padding-masks) · [Rotary Position Embedding](../03_transformers/embeddings_positional.md#rotary-position-embedding) · [Tokenization Failure Modes](../03_transformers/tokenization.md#tokenization-failure-modes) · [PagedAttention and Virtual KV Blocks](inference_serving.md#pagedattention-and-virtual-kv-blocks) · [Prefix Caching and RadixAttention](inference_serving.md#prefix-caching-and-radixattention) · [Draft Models, Medusa, EAGLE, and MTP](#draft-models-medusa-eagle-and-mtp) · **Learn more:** [Prompt Lookup Decoding](https://github.com/apoorvumang/prompt-lookup-decoding) · [Medusa](https://arxiv.org/abs/2401.10774) · [EAGLE](https://arxiv.org/abs/2401.15077)

### Speculative Decoding in Production Serving

**What:** Serving engines such as vLLM expose speculation through a config naming the method (draft model, n-gram), `num_speculative_tokens` and lookup window. The $(K+1)$-token verify pass is nearly free only while the target is memory-bound; once batch times $(K+1)$ tokens exceeds the roofline ridge, verification is compute-bound and the speedup shrinks, eventually falling below 1.

**Why/When:** Low-latency, small-batch serving (interactive chat, agents, code completion) benefits most; high-throughput batch serving usually should lower $K$ or disable speculation. Pair it with continuous batching and PagedAttention.

**Key eq:**

$$t_{\mathrm{pass}}(n) = \max\left(\frac{W_{\mathrm{bytes}}}{\mathrm{BW}},\ \frac{2N_{\mathrm{params}} n}{F_{\mathrm{peak}}}\right), \qquad n_{\ast} = \frac{F_{\mathrm{peak}} W_{\mathrm{bytes}}}{2N_{\mathrm{params}} \mathrm{BW}}$$

$$\text{speedup}(B) = \frac{\mathbb{E}[\text{tokens}]\cdot t_{\mathrm{pass}}(B)}{t_{\mathrm{pass}}\left(B(K+1)\right) + Kc\cdot t_{\mathrm{pass}}(B)}$$

**Example:**

```python
P, BW, PEAK, K, c = 70e9, 3.35e12, 990e12, 4, 0.05   # params, bytes/s, FLOP/s (assumed H100-class BF16)
tok = (1 - 0.8 ** (K + 1)) / (1 - 0.8)                # alpha_acc = 0.8
def t(n): return max(2 * P / BW, 2 * P * n / PEAK)    # BF16 pass over n tokens: memory vs compute
for B in (1, 32, 64, 128, 256):
    spec = t(B * (K + 1)) + K * c * t(B)
    print(B, round(tok * t(B) / spec, 3))
# 1 2.801
# 32 2.801
# 64 2.62
# 128 1.421
# 256 0.742
print(round(PEAK / BW, 1))                    # 295.5 tokens per pass: ridge n_*
```

**Gotchas & Edge Cases:**

- **Batch-size collapse:** The ridge is $295.5$ tokens per pass, so with $K=4$ (5 tokens per sequence) verification turns compute-bound near $B\approx59$. The example speedup falls from $2.801$ ($B\le32$) to $2.62$ ($B=64$), $1.421$ ($B=128$) and $0.742$ ($B=256$), a slowdown. These are roofline-model numbers under assumed H100-class specs, not measurements.
- **Quantized targets lose headroom sooner:** W4A16 reads about $4\times$ fewer weight bytes but does the same FLOPs, so the ridge moves to about $295.5/4=73.9$ tokens and collapse starts near $B\approx15$ for $K=4$ ([LLM Weight and Activation Quantization](../04_llm_training/compression.md#llm-weight-and-activation-quantization)).
- **Adapt $K$ to load:** Pin a small $K$ or disable speculation above a batch or queue threshold, and re-measure after any model, quantization or traffic change.
- **KV bookkeeping (HG Part I, vLLM):** Slots for the $K$ draft tokens are allocated in the sequence's ordinary KV blocks right after the verified tokens; rejected slots are not counted as computed and are overwritten later, only verified tokens enter the prefix cache, and accepted tokens need no copy. Bookkeeping touches the last few block-table entries, $O(K)$ per step.
- **Draft overhead beyond compute:** An 8B BF16 draft adds 16 GB of weights (computed $8\times10^{9}\times2$ bytes), shrinking the KV budget, plus its own prompt prefill that raises time to first token. N-gram lookup uses no GPU memory; Medusa/EAGLE heads add little.
- **Config names drift:** HG Part I shows `speculative_config` with `method` (`draft_model` or `ngram`), `num_speculative_tokens` and `prompt_lookup_max`; key names change across vLLM releases, so pin a version and read its docs.
- **Samplers must match on every verified position:** Structured-output grammars, logit bias and penalties must apply to draft and target positions alike, or outputs can violate the grammar or lose exactness. Reported log-probs should come from the target distribution.
- **Monitor the right metrics:** Track per-position acceptance, mean acceptance length, draft versus verify time and GPU utilization. Acceptance drops after fine-tuning the target, changing quantization, or a domain shift in traffic.
- **Scheduler interplay:** Verification tokens compete with prefill chunks for the per-step token budget under chunked prefill, and in disaggregated serving speculation runs on the decode workers ([Continuous Batching and Chunked Prefill](inference_serving.md#continuous-batching-and-chunked-prefill)).

**See:** [Prefill vs Decode Compute Characteristics](inference_serving.md#prefill-vs-decode-compute-characteristics) · [Continuous Batching and Chunked Prefill](inference_serving.md#continuous-batching-and-chunked-prefill) · [Disaggregated Serving and Latency SLAs](inference_serving.md#disaggregated-serving-and-latency-slas) · [PagedAttention and Virtual KV Blocks](inference_serving.md#pagedattention-and-virtual-kv-blocks) · [Arithmetic Intensity and Roofline Model](gpu_fundamentals.md#arithmetic-intensity-and-roofline-model) · [LLM Weight and Activation Quantization](../04_llm_training/compression.md#llm-weight-and-activation-quantization) · **Learn more:** [vLLM Speculative Decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/) · [HF: Assisted Generation](https://huggingface.co/blog/assisted-generation)
