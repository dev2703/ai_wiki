# Inference Serving and KV Cache
> Scope: Canonical KV cache mechanics and sizing, prefill vs decode roofline behavior, PagedAttention, continuous batching and chunked prefill, prefix caching/RadixAttention, and disaggregated serving · **Related:** [gpu_fundamentals.md](gpu_fundamentals.md) · [flashattention.md](flashattention.md) · [speculative_decoding.md](speculative_decoding.md) · [03_transformers/attention.md](../03_transformers/attention.md) · **Source:** HG Part I + broader LLM systems

### KV Cache Mechanics and Memory Sizing

**What:** Stores previously computed key ($K$) and value ($V$) tensors across autoregressive decode steps so each new token attends to past context without recomputing earlier projections. This trades linear $O(T)$ per-request GPU memory for reducing total generation work from $O(T^3)$ (recomputing $O(T^2)$ at each of $T$ steps) to $O(T^2)$ total, or $O(T)$ attention work per decode step.

**Why/When:** Canonical serving optimization for every causal decoder LLM; determines maximum concurrent batch size, context-length ceiling, and HBM bandwidth load during decode.

**Key eq:** Factor `2` counts $K$ and $V$ for $L$ layers, $n_{\mathrm{kv}}$ **KV** heads (not query heads under GQA/MQA), head dim $d_h$, $b$ bytes/elem (`2` BF16/FP16, `1` FP8), seq len $T$, batch $B$; MLA caches compressed latent + RoPE key with no `2x` ($M_{\mathrm{KV,MLA}} = L \cdot (d_c + d_{\mathrm{rope}}) \cdot b \cdot T \cdot B$):

$$
M_{\mathrm{KV}} = 2 \cdot L \cdot n_{\mathrm{kv}} \cdot d_h \cdot b \cdot T \cdot B \quad (\text{bytes, MHA/MQA/GQA})
$$

**Example:**

```python
kv_bpt = lambda L, n_kv, d_h, b=2: 2 * L * n_kv * d_h * b
gqa, mha, mqa = kv_bpt(80, 8, 128), kv_bpt(80, 64, 128), kv_bpt(80, 1, 128)
mla = 61 * (512 + 64) * 2  # DeepSeek-style latent + RoPE key (BF16)
tot = lambda bpt: round(bpt * 32 * 4096 / 1e9, 2)  # B=32, T=4096 (GB)
print("B/tok:", (gqa, mha, mqa, mla), "GB(32x4k):", (tot(gqa), tot(mha), tot(mla)))
tp8_bpt = gqa // 8  # Llama-3 70B BF16 on TP=8 (HG p.144)
print("TP8 B/tok:", tp8_bpt, "1seq_4k_GB:", round(gqa * 4096 / 1e9, 4))
print("max_tok_59.5GB:", int(59.5e9 // tp8_bpt))
# B/tok: (327680, 2621440, 40960, 70272) GB(32x4k): (42.95, 343.6, 9.21)
# TP8 B/tok: 40960 1seq_4k_GB: 1.3422
# max_tok_59.5GB: 1452636
```

**Gotchas & Edge Cases:**

- **Omitting the factor of 2 or using `n_heads` instead of `n_kv`:** Forgetting `K` **and** `V` halves your memory estimate and triggers sudden OOMs; using query head count `64` instead of GQA `n_kv=8` on Llama-3 70B overestimates KV cache by `8x` (`343.6` GB vs `42.95` GB at `B=32, T=4096`).
- **MLA drops the factor of 2:** Multi-Head Latent Attention caches a single low-rank latent vector $c_t$ plus a shared decoupled RoPE key $k_t^R$ per layer rather than full per-head $K$ and $V$ matrices. See [Multi-Head Latent Attention](../03_transformers/attention.md#multi-head-latent-attention) for the projection math and matrix-absorption trick.
- **Store post-RoPE keys, never pre-RoPE:** Rotating $K$ before writing to the cache lets each decode step rotate only the single new query and key. Storing pre-RoPE keys forces re-rotating all $T$ cached keys on every step (and breaks when sliding-window eviction shifts positions).
- **TP sharding stops shrinking KV cache once `TP > n_kv`:** Each TP rank normally holds `n_kv / TP` KV heads. If `n_kv=8` and you run `TP=16`, KV heads must be replicated across pairs of ranks, halting per-GPU KV savings and wasting HBM.
- **Dynamic growth causes mid-generation OOMs:** Model weights stay static, while KV cache grows token-by-token across long reasoning traces or unbudgeted `max_tokens`. Cap concurrency by KV block capacity (not weight fit alone) and reserve headroom.
- **Low-precision KV quantization degrades long-context recall:** Casting KV cache to FP8/INT8 halves memory and decode bandwidth, yet uncalibrated per-tensor scaling clips outlier channels (especially RoPE/sink dimensions) and harms needle-in-a-haystack retrieval. Use per-head/per-token or groupwise scaling and validate on long-context evals.
- **Cached decode can differ slightly from full prefill:** Single-token matmuls pick different cuBLAS/attention reduction orders than batched prefill GEMMs, introducing small BF16/FP16 logit drift that can occasionally flip greedy argmax near ties.
- **Sliding-window and hybrid caches change sizing:** Windowed layers cap KV per sequence at $W$ tokens rather than $T$ (see [Attention Sinks and Sliding Window](../03_transformers/attention.md#attention-sinks-and-sliding-window)); encoder-decoder cross-attention caches static encoder KV once while decoder self-attention KV grows per token.

**See:** [MQA and GQA](../03_transformers/attention.md#mqa-and-gqa) · [Multi-Head Latent Attention](../03_transformers/attention.md#multi-head-latent-attention) · [GPU Memory Hierarchy and Bandwidth](gpu_fundamentals.md#gpu-memory-hierarchy-and-bandwidth) · [PagedAttention and Virtual KV Blocks](#pagedattention-and-virtual-kv-blocks) · [Acceptance Rate and Speedup Analysis](speculative_decoding.md#acceptance-rate-and-speedup-analysis) · **Learn more:** [Hugging Face KV Cache](https://huggingface.co/docs/transformers/en/kv_cache) · [vLLM PagedAttention (arXiv:2309.06180)](https://arxiv.org/abs/2309.06180)

---

### Prefill vs Decode Compute Characteristics

**What:** Autoregressive serving splits into two opposite hardware regimes: **prefill** processes all $T_{\mathrm{in}}$ prompt tokens in parallel (large GEMMs, **compute-bound**) to emit the first token, while **decode** emits one token per active request per step (tiny GEMMs reading all weights plus the full KV cache, **memory-bandwidth-bound**).

**Why/When:** Determines latency metrics (TTFT vs ITL/TPOT), GPU selection (FLOPs vs HBM bandwidth), quantization payoff (weight-only INT4 helps low-batch decode far more than prefill), and batching strategy.

**Key eq:** Assuming BF16 weights (`2` B/param) and `2` FLOPs/param/token (ignoring $O(T^2)$ attention FLOPs, which overtake linear layers past $T \approx N / (2Ld)$ — ≈`53k` for Llama-3 70B decode, ≈`107k` causal prefill; ≈`30k` for 8B-class models):

$$
I_{\mathrm{lin}} \approx \frac{2 N_{\mathrm{params}} T_{\mathrm{tok}}}{2 N_{\mathrm{params}} + M_{\mathrm{KV}}(B, T)}, \qquad \mathrm{TTFT} \approx \frac{2 N_{\mathrm{params}} T_{\mathrm{in}}}{P_{\mathrm{eff}}}, \qquad \mathrm{ITL} \approx \frac{2 N_{\mathrm{params}} + M_{\mathrm{KV}}}{B_{\mathrm{eff}}}
$$

**Example:**

```python
P, kv_bpt = 70e9, 327_680  # Llama-3 70B BF16 on 8x H100 SXM
w_bytes = P * 2  # 140 GB total weights
p_eff, b_eff = 8 * 990e12 * 0.50, 8 * 3.35e12 * 0.80  # 50% MFU, 80% BW
ai_p = (2 * P * 1024) / (w_bytes + kv_bpt * 1024)
print("prefill(1024):", round(ai_p, 2), "FLOP/B, TTFT:", round(2 * P * 1024 / p_eff * 1e3, 2), "ms")  # 1021.55, 36.2 ms
for B in (1, 16, 128, 512):
    kv_b = kv_bpt * B * 2048  # T=2048 ctx per seq
    ai = (2 * P * B) / (w_bytes + kv_b)
    print(f"B={B}: KV={round(kv_b/1e9, 2)}GB, AI={round(ai, 2)}, ITL={round((w_bytes+kv_b)/b_eff*1e3, 2)}ms")
# B=1: 0.67GB, AI=1.0, 6.56ms | B=16: 10.74GB, 14.86, 7.03ms
# B=128: 85.9GB, AI=79.33, 10.54ms | B=512: 343.6GB, 148.22, 22.56ms
```

**Gotchas & Edge Cases:**

- **Weights dominate small-batch decode; KV reads dominate large-batch/long-context decode:** At `B=1, T=2048`, weights (`140` GB) dwarf KV (`0.67` GB), pinning AI at `1.0` FLOP/B. At `B=512, T=2048`, KV (`343.6` GB) is `2.45x` larger than weights—weight quantization alone stops speeding up decode once KV reads dominate.
- **KV capacity often caps batch size before reaching the ridge point:** Even at `B=512, T=2048`, decode AI (`148.22` FLOP/B) stays half of H100's dense ridge (`295.52` FLOP/B) while consuming `~484` GB of `640` GB total HBM. Compute sits partially idle waiting on HBM.
- **Weight-only quantization speeds up decode, not compute-bound prefill:** INT4/W4A16 cuts weight bytes `4x` (raising low-batch decode AI and throughput up to `~3–4x`), but if activations stay FP16 and kernels dequantize before BF16 Tensor Cores, compute-bound prefill can actually run slower due to dequant overhead. Use W8A8/FP8 Tensor Cores to speed up both.
- **Mixing long prefills with decodes spikes ITL:** Running a single `8k`-token prompt alongside `64` decode requests steals Tensor Cores for `~290` ms on 8×H100 at 50% MFU (`2·70e9·8192 / (8·990e12·0.5) = 289.62` ms), causing visible token stutter across every user. Fix with chunked prefill or disaggregated serving.
- **TTFT includes queueing wait, not just forward time:** The formula above measures service time only (`1024`-token prefill AI `1021.55` FLOP/B is well above the `295.52` H100 ridge). Near capacity ($\rho \to 1$), queueing delay explodes nonlinearly and dominates p99 TTFT.
- **Very long prefills shift to quadratic attention compute:** At short/medium prompts (`1k–4k`), FFN/linear projections (`~2 N T`) dominate. Attention FLOPs overtake linear layers past $T \approx N / (2 L d)$ (≈`53k` for Llama-3 70B decode, ≈`107k` causal prefill; ≈`30k` for 8B-class models), lengthening TTFT superlinearly.
- **CUDA graphs work easily for decode, poorly for dynamic prefill:** Decode runs fixed shapes (`1` token/req), letting CUDA graphs erase CPU launch overhead. Variable prompt lengths require bucketed padding or eager execution for prefill.
- **Per-layer TP AllReduce latency hits decode disproportionately:** At `B=1`, each TP AllReduce moves only a few kilobytes, making decode latency-bound on NVLink/sync overhead every layer, whereas prefill amortizes that sync across thousands of tokens.

**See:** [Arithmetic Intensity and Roofline Model](gpu_fundamentals.md#arithmetic-intensity-and-roofline-model) · [Continuous Batching and Chunked Prefill](#continuous-batching-and-chunked-prefill) · [Disaggregated Serving and Latency SLAs](#disaggregated-serving-and-latency-slas) · [Lossless Speculative Decoding and Rejection Sampling](speculative_decoding.md#lossless-speculative-decoding-and-rejection-sampling) · **Learn more:** [vLLM Optimization](https://docs.vllm.ai/en/latest/configuration/optimization/) · [DistServe (arXiv:2401.09670)](https://arxiv.org/abs/2401.09670)

---

### PagedAttention and Virtual KV Blocks

**What:** Applies OS virtual-memory paging to the KV cache: each sequence's logical KV timeline is split into fixed-size **blocks** mapped via a per-sequence **block table** to non-contiguous physical blocks in a pre-allocated GPU pool. This eliminates external fragmentation and bounds internal fragmentation to at most one partially filled tail block per sequence.

**Why/When:** Core memory manager of vLLM and modern serving engines; unlocks dynamic growth without knowing output length upfront, cheap prefix/beam sharing via copy-on-write, and higher concurrent batch sizes.

**Key eq:** Each physical block stores $s_{\mathrm{blk}}$ tokens (HG p.144 claims a later default of `64`; the CUDA default has long been `16`, so check `--block-size` on your version):

$$
B_{\mathrm{blk}} = 2 \cdot L \cdot n_{\mathrm{kv}} \cdot d_h \cdot b \cdot s_{\mathrm{blk}}, \qquad n_{\mathrm{blk}} = \lceil T / s_{\mathrm{blk}} \rceil, \qquad W_{\mathrm{int}} \le s_{\mathrm{blk}} - 1 \text{ tokens/seq}
$$

**Example:**

```python
import math
lens, blk, max_len = [7, 5, 19], 4, 32
n_blks = [math.ceil(t / blk) for t in lens]
paged_w = [c * blk - t for c, t in zip(n_blks, lens)]
contig_w = [max_len - t for t in lens]
bpt_tp8 = 2 * 80 * 1 * 128 * 2  # 40,960 B/tok/GPU (Llama-3 70B TP=8)
print("n_blks:", n_blks, "paged_waste:", paged_w, "sum:", sum(paged_w))
print("contig_waste:", contig_w, "sum:", sum(contig_w))
print("blk16_MB:", round(bpt_tp8 * 16 / 1e6, 4), "blk64_MB:", round(bpt_tp8 * 64 / 1e6, 4))
# n_blks: [2, 2, 5] paged_waste: [1, 3, 1] sum: 5
# contig_waste: [25, 27, 13] sum: 65
# blk16_MB: 0.6554 blk64_MB: 2.6214
```

**Gotchas & Edge Cases:**

- **Contiguous pre-allocation wastes 60–80% of KV memory:** Kwon et al. measured only `~20–40%` effective KV utilization in static contiguous allocators due to reserved `max_len` slack (internal) and holes between freed sequences (external). Paging removes external fragmentation completely and trims internal waste to `< s_blk` tokens/sequence.
- **Block size trades waste against kernel locality:** Small blocks (`8–16`) reduce tail waste and enable fine-grained prefix sharing, but inflate block-table metadata and fragment HBM reads. Larger blocks (`32–64`) improve memory coalescing and FlashAttention tile alignment at slightly higher tail waste.
- **Copy-on-Write (CoW) prevents sibling corruption:** When parallel samples or beam search share a physical block (`ref_count > 1`), appending to a partially filled shared block must allocate a new physical block and copy existing entries before writing—mutating in place silently corrupts other beams.
- **Ref-count leaks slowly exhaust the pool:** Aborted HTTP streams, exceptions, or speculative draft-slot rollbacks must decrement block reference counts on every exit path. A single leaked block per request eventually triggers OOM/preemption under steady load.
- **Preemption: CPU swap vs recomputation:** Original vLLM V0 could swap evicted KV blocks to CPU DRAM over PCIe; current vLLM V1 drops the CPU swap path and **recomputes** preempted sequences (HG p.145), because HBM->PCIe->HBM round-trips often cost more than fast batched recompute.
- **Scattered gathers require specialized kernels:** Standard contiguous FlashAttention cannot read non-contiguous physical blocks directly. Serving engines dispatch fused paged-attention kernels (see [FlexAttention, Paged, and Sparse Kernels](flashattention.md#flexattention-paged-and-sparse-kernels)) that walk the block table inside the kernel loop.
- **Only full blocks are safely immutable for sharing:** A partially filled tail block still accepts writes from its owner, so content-hashed prefix caches share only **full** blocks (unless using copy-on-write forks).
- **Default block size changes across versions:** Check the engine's configured `--block-size` explicitly (HG p.144 claims a later default of `64`; the CUDA default has long been `16`) because prefix-cache hit granularity and memory-alignment tuning depend on it.

**See:** [KV Cache Mechanics and Memory Sizing](#kv-cache-mechanics-and-memory-sizing) · [Continuous Batching and Chunked Prefill](#continuous-batching-and-chunked-prefill) · [Prefix Caching and RadixAttention](#prefix-caching-and-radixattention) · [FlexAttention, Paged, and Sparse Kernels](flashattention.md#flexattention-paged-and-sparse-kernels) · **Learn more:** [vLLM PagedAttention Docs](https://docs.vllm.ai/en/latest/design/paged_attention/) · [vLLM Paper (arXiv:2309.06180)](https://arxiv.org/abs/2309.06180)

---

### Continuous Batching and Chunked Prefill

**What:** **Continuous batching** (iteration-level scheduling) updates the active batch after every single decode step—immediately retiring finished requests and admitting waiting ones instead of waiting for the slowest sequence. **Chunked prefill** slices long prompts into bounded token chunks interleaved with active decodes inside one unified forward pass so long prompts cannot stall decode latency.

**Why/When:** Standard scheduling loop of vLLM, SGLang, and TensorRT-LLM; dramatically increases GPU throughput while keeping inter-token latency smooth under mixed prompt/output lengths.

**Key eq:** With active prefill chunks $\mathcal{P}$ of sizes $c_i$, active 1-token decodes $\lvert \mathcal{D} \rvert$, and `max_num_batched_tokens` $B_{\mathrm{tok}}$:

$$
\text{Token budget: } \sum_{i \in \mathcal{P}} c_i + \lvert \mathcal{D} \rvert \le B_{\mathrm{tok}}, \qquad u_{\mathrm{static}} = \frac{\sum_{i=1}^{B} T_i}{B \cdot \max_i T_i}
$$

**Example:**

```python
lens, B = [500, 10, 12, 15, 20, 30, 80, 120], 4
static_2w = max(lens[:4]) + max(lens[4:])
slots, q, steps = [0] * B, list(lens), 0
while q or any(s > 0 for s in slots):
    slots = [q.pop(0) if (s == 0 and q) else s for s in slots]
    slots = [max(0, s - 1) for s in slots]
    steps += 1
print(f"static(B=8)={round(sum(lens)/(8*max(lens)), 4)} | static(2x4)={static_2w}, util={round(sum(lens)/(B*static_2w), 4)}")
print(f"cont(B=4) steps={steps}, util={round(sum(lens)/(B*steps), 4)}, chunks={4096 // 512}")
# static(B=8)=0.1968 | static(2x4)=620, util=0.3173
# cont(B=4) steps=500, util=0.3935, chunks=8
```

**Gotchas & Edge Cases:**

- **Static batching suffers severe head-of-line blocking:** One `500`-token generation forces a `10`-token request in the same static batch to idle for `490` iterations, dropping slot utilization to `19.68%` at `B=8` above. Iteration-level scheduling frees slots the exact step EOS is emitted.
- **Chunked prefill trades TTFT for ITL smoothness:** Smaller `max_num_batched_tokens` (`256–512`) limits prefill work per step and keeps p99 ITL tight, while larger budgets (`2048–8192`) saturate Tensor Cores better for prefill and lower TTFT. Tune the budget to your ITL SLA.
- **Preemption thrashing cascades under tight KV headroom:** Admitting too many new prompts fills the block pool so active decodes run out of blocks to append `1` new token. Preempting LIFO sequences frees blocks, but immediately re-admitting waiting prompts loops into recomputation thrashing. Leave block headroom or cap max admitted sequences.
- **Cross-chunk causal masking and RoPE offsets:** Chunk $k$ of a split prompt must use absolute position IDs starting at its token offset and attend causally both to all prior cached chunks $0 \dots k-1$ and within chunk $k$. Off-by-one offsets silently corrupt prompt encodings.
- **Mixed prefill+decode batches complicate kernel dispatch:** Active decodes want paged decode kernels while prefill chunks want compute-bound varlen FlashAttention. Engines either pack everything into a unified ragged/varlen attention kernel or split execution so neither path falls back to slow reference math.
- **Recomputing a nearly finished preempted sequence wastes significant work:** Under recompute-based preemption (e.g., vLLM V1), evicting a sequence with `10k` generated tokens discards its KV and forces a ~`10k`-token re-prefill (~`0.35` s on 8×H100 at 50% MFU) that delays everyone behind it. Prefer prioritizing running sequences over new waiting prefills (HG p.146).
- **Strict decode priority can starve incoming prefills:** Always reserving remaining budget for decode lets a burst of long generations block new requests in the `waiting` queue indefinitely, spiking p99 TTFT. Reserve a minimum prefill chunk quota or use aging.
- **Dynamic batch membership breaks batch-invariant determinism:** Even at temperature `0`, the same prompt can produce slightly different logits across steps as other requests enter or leave the continuous batch, changing GEMM reduction orders.

**See:** [Prefill vs Decode Compute Characteristics](#prefill-vs-decode-compute-characteristics) · [PagedAttention and Virtual KV Blocks](#pagedattention-and-virtual-kv-blocks) · [Disaggregated Serving and Latency SLAs](#disaggregated-serving-and-latency-slas) · [Speculative Decoding in Production Serving](speculative_decoding.md#speculative-decoding-in-production-serving) · **Learn more:** [vLLM Optimization](https://docs.vllm.ai/en/latest/configuration/optimization/) · [vLLM Paper (arXiv:2309.06180)](https://arxiv.org/abs/2309.06180)

---

### Prefix Caching and RadixAttention

**What:** Reuses already-computed KV cache blocks across requests sharing an identical leading token prefix (system prompts, tool schemas, few-shot examples, multi-turn chat history). **vLLM Automatic Prefix Caching (APC)** hashes full fixed-size blocks chained from the prefix start, while **SGLang RadixAttention** indexes cached token sequences in an LRU radix tree (compressed prefix trie) allowing arbitrary-position splits.

**Why/When:** Eliminates redundant prefill compute and duplicate KV memory across multi-turn agents, shared system prompts, RAG documents, and tree-of-thought/self-consistency fan-outs.

**Key eq:** Block-hash chain key $h_j = H(h_{j-1},\, \text{tokens}_j,\, \text{meta})$ ensures identical text after diverging prefixes never collides:

$$
T_{\mathrm{prefill}} = T_{\mathrm{total}} - T_{\mathrm{hit}}, \qquad \mathrm{TTFT}_{\mathrm{speedup}} \approx \frac{T_{\mathrm{total}}}{T_{\mathrm{total}} - T_{\mathrm{hit}}} \quad (\text{linear prefill regime})
$$

**Example:**

```python
bpt = 2 * 80 * 8 * 128 * 2  # Llama-3 70B BF16: 327,680 B/tok
ns, sh = 128 * 1000 * bpt, 1 * 1000 * bpt  # 1000-tok sys prompt, 128 users
def hit_len(a, b, blk=16):
    lcp = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return lcp, (lcp // blk) * blk
p1, p2 = list(range(50)), list(range(35)) + [999] + list(range(36, 50))
print(f"sys1000x128: {round(ns/1e9, 2)}GB -> {round(sh/1e9, 2)}GB ({round(ns/sh, 1)}x)")  # 41.94GB -> 0.33GB (128.0x)
print(f"diverge@35: radix={hit_len(p1, p2)[0]}, apc16={hit_len(p1, p2)[1]}")  # radix=35, apc16=32
print(f"TTFT speedup (2000 total, 1500 hit): {round(2000 / 500, 1)}x")  # 4.0x
```

**Gotchas & Edge Cases:**

- **Exact token-ID match invalidates on retokenization boundaries:** Prefix caching matches **token IDs**, not characters. A trailing space, newline, or BPE merge across a prompt seam alters token IDs from that point onward, invalidating the entire suffix even when text looks identical. Always append after stable boundaries.
- **Volatile tokens at the front destroy 100% of cache hits:** Putting a request timestamp, UUID, or user ID at the start of the system prompt changes block `0`, invalidating every downstream block. Order prompts **static-first** (system prompt, tool defs, shared docs) and **volatile-last** (timestamps, user query).
- **Block-hash APC loses partial tail blocks:** With `block_size=16`, diverging at token `35` yields only `32` reusable tokens (dropping tokens `32–34`). RadixAttention splits tree edges at exact token boundaries to capture all `35`, though paged KV storage still manages physical pages beneath it.
- **Hashing a block without its parent prefix is wrong:** Two requests sharing identical text in block `2` after different block `1`s produce completely different causal KV states. Always hash the full chain `(parent_hash, block_tokens, extra_keys)`!
- **Missing adapter/multimodal keys cause cross-context leaks:** Requests using different LoRA adapters, image inputs, or prompt-tuning vectors compute different KV states for identical text tokens. Include adapter ID, multimodal embedding hash, and model/revision ID in the cache key.
- **Cross-tenant timing side channel (security):** A dramatic TTFT drop reveals to an attacker whether another user recently queried the same sensitive prompt prefix. Enable per-tenant cache salting/namespaces for multi-tenant confidential workloads.
- **Round-robin load balancing breaks cache locality:** Sending consecutive turns of a chat or requests sharing a prefix to different replicas yields `0%` hit rates. Pair prefix caching with prefix-aware / session-sticky routing across workers.
- **LRU eviction thrashing hides under memory pressure:** Hot system prompts stay resident only while not evicted by bursts of unique long documents. Reference-count active prefixes and pin ultra-hot prefixes if the pool runs near saturation.

**See:** [PagedAttention and Virtual KV Blocks](#pagedattention-and-virtual-kv-blocks) · [Special Tokens and Chat Templates](../03_transformers/tokenization.md#special-tokens-and-chat-templates) · [Tokenization Failure Modes](../03_transformers/tokenization.md#tokenization-failure-modes) · [Disaggregated Serving and Latency SLAs](#disaggregated-serving-and-latency-slas) · **Learn more:** [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) · [SGLang RadixAttention (LMSYS)](https://www.lmsys.org/blog/2024-01-17-sglang/)

---

### Disaggregated Serving and Latency SLAs

**What:** Places compute-bound **prefill** workers and memory-bandwidth-bound **decode** workers on separate GPU pools, transferring each request's computed KV cache once from prefill to decode over NVLink or GPUDirect RDMA. Isolating the two phases eliminates prefill-induced decode stutter and lets each pool independently optimize parallelism, batching, and hardware to maximize SLA-constrained **goodput**.

**Why/When:** Production pattern for large-scale LLM serving (e.g., DistServe, Splitwise, Mooncake) when strict TTFT and p99 ITL/TPOT SLAs must hold simultaneously under heavy mixed-length traffic.

**Key eq:** **Goodput** counts only requests meeting **both** TTFT and decode TPOT/ITL SLAs (unlike raw tok/s, which hides tail violations):

$$
t_{\mathrm{xfer}} = \frac{M_{\mathrm{KV}}(T_{\mathrm{in}})}{B_{\mathrm{link}}} + t_{\mathrm{lat}}, \qquad \text{Goodput} = \frac{\lvert \lbrace r : \mathrm{TTFT}_r \le S_{\mathrm{TTFT}} \land \mathrm{TPOT}_r \le S_{\mathrm{TPOT}} \rbrace \rvert}{T_{\mathrm{window}}}
$$

**Example:**

```python
kv_4k_gb = 327_680 * 4096 / 1e9  # Llama-3 70B BF16, T_in=4096
kv_tp8_gb = kv_4k_gb / 8  # per-GPU shard with TP=8 on both pools
links = {"NVLink4_unidir": 450.0, "IB_NDR_400Gb": 50.0, "PCIe4_unidir": 32.0, "ETH_100Gb": 12.5}
t_full = {k: round(kv_4k_gb / v * 1e3, 2) for k, v in links.items()}
t_tp8 = {k: round(kv_tp8_gb / v * 1e3, 2) for k, v in links.items()}
print("KV total/TP8 GB:", round(kv_4k_gb, 4), round(kv_tp8_gb, 4))
print("1-link full (ms):", t_full)
print("TP8 shard (ms):", t_tp8)
# KV total/TP8 GB: 1.3422 0.1678
# 1-link full (ms): {'NVLink4_unidir': 2.98, 'IB_NDR_400Gb': 26.84, 'PCIe4_unidir': 41.94, 'ETH_100Gb': 107.37}
# TP8 shard (ms): {'NVLink4_unidir': 0.37, 'IB_NDR_400Gb': 3.36, 'PCIe4_unidir': 5.24, 'ETH_100Gb': 13.42}
```

**Gotchas & Edge Cases:**

- **KV transfer over slow links destroys TTFT:** Moving `1.34` GB (`4k` context, Llama-3 70B BF16) over a single `100 Gb/s` Ethernet link takes `107.37` ms, a large fraction of the `~145` ms `4k` prefill (`2·70e9·4096 / (8·990e12·0.5)`) and added directly to TTFT. Use NVLink (`0.37` ms/shard) or rail-aligned IB NDR GPUDirect RDMA (`3.36` ms/shard), or quantize KV in transit.
- **Blocking send wastes prefill compute:** Waiting until layer `80` completes before starting network transfer puts the entire transfer on the critical path of TTFT. Pipeline sends **layer-by-layer** asynchronously while subsequent layers compute.
- **Confusing TTFT, ITL, TPOT, and E2E latency:** **TTFT** measures arrival-to-first-token (prefill + queue + KV xfer), **ITL** measures every individual gap between consecutive decode tokens (catches stalls), and **TPOT** averages decode time per output token (hides p99 spikes!). Set SLAs on **p99 TTFT and p99 ITL/TPOT**, not means.
- **Mismatched P:D parallelism requires layout re-sharding:** Prefill often wants lower TP (or CP/PP) for compute efficiency, whereas decode wants higher TP (e.g., TP=8) to pool HBM bandwidth. Transferring KV between `TP=2` prefill and `TP=8` decode must re-shard KV heads/blocks cleanly without host copies.
- **Static P:D pool ratios break on workload shifts:** Long-context RAG saturates the prefill pool while leaving decode idle; long reasoning outputs saturate decode while leaving prefill idle. Autoscale or dynamically rebalance replica roles based on input/output token ratio.
- **Disaggregation fragments prefix caching:** Each prefill worker holds only local cached KV unless requests route via prefix-aware affinity or back into a shared distributed KV tier (e.g., host DRAM/RDMA pool).
- **Small scale favors unified chunked prefill:** On a single node or under light traffic, dedicating whole GPUs to separate P and D pools causes underutilization and adds transfer overhead. Disaggregation beats unified chunked prefill mainly at multi-replica/multi-node scale with strict latency SLAs and high input-to-output variance.
- **Unidirectional vs bidirectional link sizing error:** Always divide KV transfer bytes by **unidirectional** link rate (`450 GB/s` NVLink 4, `50 GB/s` IB NDR `400 Gb/s`) because P->D KV traffic flows one way unless you also account for symmetric load.

**See:** [Prefill vs Decode Compute Characteristics](#prefill-vs-decode-compute-characteristics) · [Continuous Batching and Chunked Prefill](#continuous-batching-and-chunked-prefill) · [GPU Interconnects and Topology](gpu_fundamentals.md#gpu-interconnects-and-topology) · [Prefix Caching and RadixAttention](#prefix-caching-and-radixattention) · [Rollout Generation Bottleneck and Stragglers](../07_rl_for_llms/rl_training_systems.md#rollout-generation-bottleneck-and-stragglers) · **Learn more:** [DistServe (arXiv:2401.09670)](https://arxiv.org/abs/2401.09670) · [vLLM Optimization](https://docs.vllm.ai/en/latest/configuration/optimization/)
