# Attention
> Scope: scaled dot-product attention, masks, multi-head/MQA/GQA/MLA variants, cross-attention, sliding-window and sink handling, and common attention failure modes in PyTorch 2.10 · **Related:** [README.md](README.md) · [embeddings_positional.md](embeddings_positional.md) · [transformer_block.md](transformer_block.md) · [prediction_heads.md](prediction_heads.md) · [moe.md](moe.md) · **Source:** HG Part I + broader DL

### Scaled Dot-Product Attention

**What:** Each query scores all keys by dot product, a softmax turns scores into weights, and the output is the weighted sum of values. Dividing by $\sqrt{d_k}$ keeps the logit variance near 1 so the softmax does not saturate as the head dimension grows.

**Why/When:** The core operation of every transformer; fused kernels (FlashAttention) compute it without materialising the $T\times T$ matrix.

**Key eq:**

$$\mathrm{Attn}(Q,K,V)=\mathrm{softmax}\Big(\frac{QK^\top}{\sqrt{d_k}}+M\Big)V,\qquad Q\in\mathbb R^{T_q\times d_k},\ K\in\mathbb R^{T_k\times d_k},\ V\in\mathbb R^{T_k\times d_v}$$

**Example:**

```python
import torch, torch.nn.functional as F
torch.manual_seed(0)
q, k, v = (torch.randn(1, 2, 3, 8) for _ in range(3))
w = torch.softmax(q @ k.transpose(-2, -1) / 8 ** 0.5, -1)
print(torch.allclose(w @ v, F.scaled_dot_product_attention(q, k, v), atol=1e-6))  # True
print(round(w.sum(-1).min().item(), 4), tuple(w.shape))  # 1.0 (1, 2, 3, 3)
x, y = torch.randn(10000, 64), torch.randn(10000, 64)
print(round((x * y).sum(-1).var().item()), round(((x * y).sum(-1) / 8).var().item(), 2))  # 64 1.0
```

**Gotchas & Edge Cases:**

- **Scale is $1/\sqrt{d_k}$, not $1/\sqrt d$:** for unit-variance entries the dot-product variance equals $d_k$ (64 above, 1.0 after dividing by $\sqrt{64}=8$), where $d_k$ is the per-head dimension; using the model width $d$ over-flattens attention. muP-style models use $1/d_k$ and say so; `scale=` overrides the default in SDPA.
- **`dropout_p` ignores `model.eval()`:** `F.scaled_dot_product_attention(..., dropout_p=0.1)` always drops; you must pass `dropout_p=p if self.training else 0.0` yourself, unlike `nn.Dropout` and `nn.MultiheadAttention`.
- **Layout is `[B, H, T, d_k]`:** SDPA expects heads before time, `nn.MultiheadAttention` defaults to `[T, B, d]` (`batch_first=False`), and many hand-written blocks use `[B, T, H, d_k]`. A transposed input runs without error whenever sizes happen to broadcast, silently attending over heads.
- **Backends differ:** CUDA flash kernels need FP16/BF16 and no arbitrary float mask; the memory-efficient and cuDNN kernels accept additive bias; FP32 or odd shapes fall to the math path with $O(T^2)$ memory. Select with `torch.nn.attention.sdpa_kernel` when debugging numerical differences between backends.
- **Precision:** fused kernels accumulate softmax statistics in FP32 even for BF16 inputs; a hand-written BF16 path that computes `q @ k.T` in FP16 can overflow past 65504 for large-norm queries and keys, giving `inf` then NaN. Cast the scores to FP32 before the softmax.
- **Fully masked rows:** in 2.10 on CPU, SDPA returns zeros for a row masked by either a boolean mask or an all-`-inf` float mask, while `nn.MultiheadAttention` with an all-`True` `key_padding_mask` row returns NaN on the **slow** path (e.g., training or `need_weights=True`; eval + `no_grad` + `need_weights=False` can hit a fast path that avoids NaN). CUDA kernels and older versions may differ, and a hand-rolled softmax over `-inf` always gives NaN. Guarantee at least one unmasked key per row. See [Causal and Padding Masks](#causal-and-padding-masks).
- **Quadratic cost:** time and activation memory (without a fused kernel) are $O(T^2d)$ and $O(T^2)$ per head; doubling context quadruples both, which motivates GQA/MLA for the cache and windows for compute.
- **Softmax is shift-invariant, not scale-invariant:** adding a constant to all logits changes nothing, which is what the max-shift in the kernel exploits, but multiplying by a temperature changes sharpness; learnable per-head temperatures and QK-norm modify exactly this. See [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature).
- **Self-attention is permutation-equivariant:** without positional information a set of tokens is indistinguishable from its shuffles, so the added vectors or rotations in [Rotary Position Embedding](embeddings_positional.md#rotary-position-embedding) are mandatory for order.

**See:** [Multi-Head Attention](#multi-head-attention) · [Attention Pathologies](#attention-pathologies) · [Bahdanau and Luong Attention](../02_deep_learning/rnn_lstm.md#bahdanau-and-luong-attention) · [Dot Product and Cosine Similarity](../00_math/linear_algebra.md#dot-product-and-cosine-similarity) · [Matrix Multiplication and Transpose](../00_math/linear_algebra.md#matrix-multiplication-and-transpose) · [Log-Space Arithmetic and Log-Sum-Exp](../00_math/calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) · [Tiling and Online Softmax](../05_llm_systems/flashattention.md#tiling-and-online-softmax) · **Learn more:** [F.scaled_dot_product_attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) · [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)

---

### Causal and Padding Masks

**What:** A causal mask lets position $i$ attend only to $j\le i$; a padding mask hides pad keys so they get zero weight. Masks are applied before the softmax, either as booleans or additive floats ($0$ or a very negative number).

**Why/When:** Autoregressive training and decoding (causal), batched variable-length input (padding), packed documents (block-diagonal).

**Key eq:**

$$M_{ij}=-\infty\ \ \text{if } j\gt i\ \text{or key } j\ \text{is padding},\qquad M_{ij}=0\ \ \text{otherwise}$$

$$\text{SDPA boolean mask: } \mathtt{True}=\text{keep},\qquad \text{nn.MultiheadAttention boolean mask: } \mathtt{True}=\text{ignore}$$

**Example:**

```python
import torch, torch.nn.functional as F
sd = F.scaled_dot_product_attention
q = torch.randn(1, 1, 2, 4); k = v = torch.randn(1, 1, 5, 4)
a = sd(q, k, v, is_causal=True)
tl = torch.ones(2, 5, dtype=torch.bool).tril()
br = torch.ones(2, 5, dtype=torch.bool).tril(diagonal=3)
print(torch.allclose(a, sd(q, k, v, attn_mask=tl), atol=1e-6))  # True
print(torch.allclose(a, sd(q, k, v, attn_mask=br), atol=1e-6))  # False
print(sd(q, k, v, attn_mask=torch.zeros(2, 5, dtype=torch.bool)).abs().sum().item())  # 0.0
```

**Gotchas & Edge Cases:**

- **`is_causal=True` is top-left aligned:** for $T_q\ne T_k$ it equals `tril()` anchored at the top-left (first line True, bottom-right false above), so a single-token decode step with a KV cache would see only key 0. For decoding pass `is_causal=False` (all cached keys are visible), and for chunked prefill build the bottom-right mask `tril(diagonal=T_k-T_q)` yourself.
- **Opposite polarity conventions:** in SDPA a boolean `attn_mask` keeps `True`; in `nn.MultiheadAttention` both `attn_mask` and `key_padding_mask` mask `True` (ignore it). Mixing them inverts the mask with identical shapes and no error; float masks add to logits in both.
- **Additive masks and finite fill values:** `-inf` is safe unless a whole row is masked (NaN in hand-written or `nn.MultiheadAttention` paths, zeros in 2.10 CPU SDPA); `-1e9` is not representable in FP16 (cast gives `-inf`); use `torch.finfo(dtype).min`, and make sure adding it to a large negative logit does not overflow to `-inf` under BF16.
- **Left padding creates fully masked rows:** with a causal mask and left padding, pad *queries* have no valid key and get NaN (or zeros). HF-style code unmasks them or ignores their outputs; verify pad rows never reach the loss or a subsequent LayerNorm that would propagate NaN.
- **Combine masks consistently:** for booleans use logical AND of causal and padding (keep semantics); for floats add. Broadcast shape is `[B, 1, T_q, T_k]` (or `[T_q, T_k]`); a `[B, T]` padding vector must be reshaped to `[B, 1, 1, T_k]` or it broadcasts along the wrong axis.
- **Mask keys, not just queries:** padding masks apply to the key axis; additionally masking the query axis only zeroes outputs, it does not stop other tokens from attending to pads.
- **Packed sequences:** concatenated documents need a block-diagonal causal mask (or `varlen` / FlexAttention document masks) plus position ids that reset per document; otherwise tokens attend across document boundaries and the loss mixes unrelated contexts.
- **Bidirectional prefix/encoder masks:** encoders and prefix-LMs use no causal mask over the prefix; accidentally leaving `is_causal=True` on an encoder hides future tokens and silently halves its context.
- **`attn_mask` with `is_causal`:** 2.10 on CPU accepts both without error and silently intersects them (result equals the causal-AND-mask product), but other backends and versions may ignore or reject one; compose a single explicit mask instead.

**See:** [Scaled Dot-Product Attention](#scaled-dot-product-attention) · [Cross-Attention](#cross-attention) · [Attention Sinks and Sliding Window](#attention-sinks-and-sliding-window) · [Sinusoidal Positional Encoding](embeddings_positional.md#sinusoidal-positional-encoding) · [Encoder-Only, Decoder-Only, and Encoder-Decoder](transformer_block.md#encoder-only-decoder-only-and-encoder-decoder) · [Tensors, Broadcasting, and Einsum](../00_math/linear_algebra.md#tensors-broadcasting-and-einsum) · **Learn more:** [nn.MultiheadAttention](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html)

---

### Multi-Head Attention

**What:** Instead of one attention with width $d$, project into $H$ heads of dimension $d_h=d/H$, run attention in each in parallel, concatenate and project back. Heads can specialise in different relations (syntax, position, copying) at the same parameter and FLOP cost as one wide head.

**Why/When:** Baseline attention in GPT/BERT-class models; head count and $d_h$ (64 or 128) are core architecture hyperparameters.

**Key eq:**

$$\mathrm{MHA}(X)=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_H)\,W_O,\qquad \mathrm{head}_h=\mathrm{Attn}(XW_Q^{h},XW_K^{h},XW_V^{h}),\quad d_h=\frac dH$$

**Example:**

```python
import torch
x = torch.arange(8.).view(1, 2, 4)
good = x.view(1, 2, 2, 2).transpose(1, 2)[0, 0]
bad = x.view(1, 2, 2, 2)[0, 0]
print(good.tolist(), bad.tolist())  # [[0.0, 1.0], [4.0, 5.0]] [[0.0, 1.0], [2.0, 3.0]]
print(sum(p.numel() for p in torch.nn.MultiheadAttention(8, 2).parameters()))  # 288
```

**Gotchas & Edge Cases:**

- **Head split is view then transpose:** `x.view(B, T, H, d_h).transpose(1, 2)` gives head 0 the token features `[0,1]` of *each* token (first output above); `x.view(B, H, T, d_h)` runs without error but mixes features of different tokens into one head (second output). Verify with an `arange` input.
- **Merge needs `contiguous`/`reshape`:** after attention, `out.transpose(1, 2)` is non-contiguous, so `.view(B, T, d)` raises; use `.reshape` or `.contiguous().view`. Never `.view` straight from `[B, H, T, d_h]` to `[B, T, d]`.
- **Parameters are $4d^2$ regardless of $H$:** $Q,K,V,O$ each $d\times d$ (288 = $4\cdot8\cdot8+4\cdot8$ biases above); heads only partition the same matrices, and FLOPs for scores are $2T^2d$ per layer for $QK^\top$ plus the same for $AV$.
- **`embed_dim % num_heads == 0`:** `nn.MultiheadAttention` asserts it; models with non-divisible widths use separate `head_dim` or `kdim`/`vdim`, in which case the output projection maps `H*d_h` to `d`.
- **`nn.MultiheadAttention` defaults:** `batch_first=False`, `need_weights=True` and `average_attn_weights=True` (returns `[B, T, T]` averaged over heads, `[B, H, T, T]` otherwise); asking for weights disables the fused fast path, so training code should pass `need_weights=False`.
- **Many heads are redundant:** pruning or merging heads costs little in some layers, but the effective rank per head is at most $d_h$, so very small $d_h$ (e.g. 16) limits the expressible attention pattern; $d_h=128$ is common in large models and the kernel limit is 256 on flash backends.
- **Scale uses $d_h$:** attention logits divide by $\sqrt{d_h}$, not $\sqrt d$; ported code that uses the full width scales heads wrongly.
- **Head order matters for loading:** fused QKV weights are laid out `[3, H, d_h, d]` in some checkpoints and `[H, 3, d_h, d]` in others; slicing with the wrong layout produces scrambled heads that still have valid shapes.

**See:** [Scaled Dot-Product Attention](#scaled-dot-product-attention) · [MQA and GQA](#mqa-and-gqa) · [Cross-Attention](#cross-attention) · [Feed-Forward Networks and SwiGLU](transformer_block.md#feed-forward-networks-and-swiglu) · [Parameter and FLOP Accounting](transformer_block.md#parameter-and-flop-accounting) · [Tensors, Broadcasting, and Einsum](../00_math/linear_algebra.md#tensors-broadcasting-and-einsum) · **Learn more:** [d2l multi-head attention](https://d2l.ai/chapter_attention/multihead-attention.html) · [Attention? Attention! (Lil'Log)](https://lilianweng.github.io/posts/2018-06-24-attention/)

---

### MQA and GQA

**What:** Multi-query attention shares one key/value head across all query heads; grouped-query attention uses $G$ KV heads, each shared by $H/G$ query heads. Queries stay full-size, so only the KV cache (and K/V projection) shrinks.

**Why/When:** Decoding is memory-bound by KV-cache reads; Llama-3 uses 8 KV heads for 32 query heads, a 4x smaller cache with small quality loss (HG Part I).

**Key eq:**

$$\text{KV bytes/token}=2\cdot L\cdot n_{kv}\cdot d_h\cdot b,\qquad \text{group size}=\frac{H}{n_{kv}},\qquad n_{kv}=H\ (\text{MHA}),\ G\ (\text{GQA}),\ 1\ (\text{MQA})$$

**Example:**

```python
import torch, torch.nn.functional as F
sd = F.scaled_dot_product_attention
q = torch.randn(1, 8, 3, 4); kv = torch.randn(1, 2, 3, 4)
a = sd(q, kv, kv, enable_gqa=True)
print(torch.allclose(a, sd(q, kv.repeat_interleave(4, 1), kv.repeat_interleave(4, 1)), atol=1e-6))  # True
print(torch.allclose(a, sd(q, kv.repeat(1, 4, 1, 1), kv.repeat(1, 4, 1, 1)), atol=1e-6))  # False
kvb = lambda L, nkv, dh: 2 * L * nkv * dh * 2
print([kvb(32, n, 128) for n in (32, 8, 1)])  # [524288, 131072, 16384]
```

**Gotchas & Edge Cases:**

- **Group order is `repeat_interleave`:** query heads $0\ldots3$ share KV head 0, so expand with `repeat_interleave(group, dim=1)`; `repeat` tiles the heads in the wrong order (False above) and silently pairs queries with the wrong KV head. `enable_gqa=True` in SDPA requires `H % n_kv == 0`.
- **Only the cache shrinks:** BF16 bytes per token for 32 layers, $d_h=128$ are 524288 (MHA, 0.5 MiB), 131072 (GQA with 8 KV heads) and 16384 (MQA); the Q projection, attention FLOPs and output projection stay the same. Cache sizing and serving are covered in [KV Cache Mechanics and Memory Sizing](../05_llm_systems/inference_serving.md#kv-cache-mechanics-and-memory-sizing).
- **Converting MHA to GQA:** mean-pool the K and V projection heads within each group and uptrain briefly; picking one head or random pooling loses more quality. Fused-QKV checkpoints need their `[q | k | v]` split sizes changed to `H`, `n_kv`, `n_kv` heads.
- **Quality ordering:** MQA loses the most, GQA with 4 to 8 KV heads is near MHA; reducing $n_{kv}$ below the tensor-parallel degree forces KV heads to be replicated across ranks, which erodes the cache savings.
- **Decode kernels exploit grouping:** batching the $H/G$ query heads of a group into one GEMM against a shared KV head turns a bandwidth-bound matvec into a better-utilised matmul; hand-written code that repeats K/V physically throws that benefit away and reads $H/G$ times more memory.
- **Cache dtype and layout:** the cache is `[B, n_kv, T, d_h]` per layer; paged caches and FP8 KV quantisation change per-token bytes, so recompute the formula with the real dtype $b$.
- **Parameter savings:** K and V projections shrink from $2d^2$ to $2d\cdot n_{kv}d_h$, which is a small share of total parameters; models often re-spend it by widening the FFN.
- **MLA is more aggressive:** compressing KV into a latent beats GQA on cache size but changes the kernel; see [Multi-Head Latent Attention](#multi-head-latent-attention).

**See:** [Multi-Head Attention](#multi-head-attention) · [Multi-Head Latent Attention](#multi-head-latent-attention) · [Parameter and FLOP Accounting](transformer_block.md#parameter-and-flop-accounting) · [Long-Context Architecture Tweaks](transformer_block.md#long-context-architecture-tweaks) · [Tensors, Broadcasting, and Einsum](../00_math/linear_algebra.md#tensors-broadcasting-and-einsum) · **Learn more:** [F.scaled_dot_product_attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

---

### Multi-Head Latent Attention

**What:** MLA compresses each token's hidden state into a small latent $c_t$ with $d_c\ll n_hd_h$ and caches only $c_t$; keys and values are reconstructed by up-projections $W^{UK},W^{UV}$, which can be absorbed into the query and output matrices at decode time. A small decoupled RoPE key is cached alongside.

**Why/When:** Cuts KV cache far below GQA while keeping per-head diversity; used by DeepSeek-V2 and V3, while DeepSeek-V4 moved to a different compressed-attention design (as of 2026-12, per HG Part I).

**Key eq:**

$$c_t=W^{DKV}h_t,\qquad K_t=W^{UK}c_t,\qquad V_t=W^{UV}c_t,\qquad q^\top K_t=(W^{UK\top}q)^\top c_t\ \ (\text{absorption})$$

**Example:**

```python
import torch
torch.manual_seed(0)
d, dh, dc = 16, 4, 3
h = torch.randn(5, d); Wd = torch.randn(dc, d); Wuk = torch.randn(dh, dc); q = torch.randn(dh)
c = h @ Wd.T
s1 = (c @ Wuk.T) @ q
s2 = c @ (Wuk.T @ q)
print(torch.allclose(s1, s2, atol=1e-5))  # True
print(2 * 32 * 128, 512 + 64, round(2 * 32 * 128 / (512 + 64), 1))  # 8192 576 14.2
```

**Gotchas & Edge Cases:**

- **Absorption is a matrix identity:** scoring against the cached latent $c_t$ with the pre-multiplied query $W^{UK\top}q$ gives the same scores as reconstructing keys (`s1 == s2` above), so decode never materialises full keys; the same trick folds $W^{UV}$ into the output projection.
- **Cache size is $d_c+d_{\mathrm{rope}}$ per token per layer:** with illustrative $n_h=32$, $d_h=128$ an MHA cache holds 8192 values per token while a DeepSeek-V2-style illustrative latent ($d_c=512$, $d_{\mathrm{rope}}=64$) holds 576 (14.2x fewer); check the specific model config for exact dimensions.
- **RoPE cannot be absorbed:** a position-dependent rotation sits between $W^{UK}$ and the query, so it would not commute; MLA-style designs therefore typically add a separate low-dimensional RoPE key (often shared across heads) and RoPE query part, concatenated with the non-rotary part before the dot product. See [Rotary Position Embedding](embeddings_positional.md#rotary-position-embedding).
- **Training and decoding use different forms:** training decompresses $K,V$ (standard MHA kernels), decoding uses the absorbed form where each head scores against a shared latent, which behaves like MQA with a large head dimension and has its own kernel requirements; naive implementations that do not absorb lose the speed benefit.
- **Queries are also low-rank (optional):** some DeepSeek-V2-style implementations also compress queries through a second latent to cut activation memory; the query path has its own norm and is not cached.
- **Latent normalisation and precision:** designs typically RMS-normalise the latent before up-projection and cache it in BF16 or FP8; quantising a latent shared by every head error-couples all heads, unlike quantising per-head keys.
- **Low-rank constraint:** keys and values of all heads lie in a $d_c$-dimensional subspace, so MLA is less expressive than MHA at equal head count; quality parity depends on $d_c$ being large enough (HG Part I reports matching or exceeding GQA).
- **Tensor parallelism:** the latent is not split by head, so it is replicated across TP ranks; count the replication when estimating cache memory per GPU.

**See:** [MQA and GQA](#mqa-and-gqa) · [Multi-Head Attention](#multi-head-attention) · [Rotary Position Embedding](embeddings_positional.md#rotary-position-embedding) · [SVD and Low-Rank Approximation](../00_math/linear_algebra.md#svd-and-low-rank-approximation) · [RMSNorm](../02_deep_learning/regularization_norm.md#rmsnorm) · [Sparse Mixture of Experts](moe.md#sparse-mixture-of-experts) · **Learn more:** [Attention? Attention! (Lil'Log)](https://lilianweng.github.io/posts/2018-06-24-attention/)

---

### Cross-Attention

**What:** Queries come from one sequence (decoder or target), keys and values from another (encoder output, image features, memory), so the attention matrix has shape $T_q\times T_k$ with no causal structure between the two. Information flows from the memory into the query stream.

**Why/When:** Encoder-decoder models (T5, Whisper), text-conditioned diffusion U-Nets, VLM connectors with gated cross-attention, and Perceiver-style latent readouts.

**Key eq:**

$$\mathrm{CrossAttn}(X,Z)=\mathrm{softmax}\Big(\frac{(XW_Q)(ZW_K)^\top}{\sqrt{d_k}}+M_{\mathrm{pad}}\Big)ZW_V,\qquad X\in\mathbb R^{T_q\times d},\ Z\in\mathbb R^{T_k\times d_{\mathrm{mem}}}$$

**Example:**

```python
import torch
torch.manual_seed(0)
mha = torch.nn.MultiheadAttention(8, 2, batch_first=True)
x = torch.randn(2, 3, 8); mem = torch.randn(2, 5, 8)
pad = torch.tensor([[False] * 3 + [True] * 2, [False] * 5])
out, w = mha(x, mem, mem, key_padding_mask=pad)
print(tuple(out.shape), tuple(w.shape))  # (2, 3, 8) (2, 3, 5)
print(w[0, :, 3:].abs().sum().item(), round(w.sum(-1).min().item(), 4))  # 0.0 1.0
```

**Gotchas & Edge Cases:**

- **Mask polarity in `nn.MultiheadAttention`:** `key_padding_mask` marks padded memory positions with `True` (ignored): the weights over the last two memory slots of sample 0 are exactly 0, and every row still sums to 1. SDPA's boolean `attn_mask` has the opposite sense; see [Causal and Padding Masks](#causal-and-padding-masks).
- **No causal mask across sequences:** each decoder position may look at the whole memory; only the decoder's self-attention is causal. Applying `is_causal=True` to cross-attention hides memory positions by index, which has no meaning here.
- **K/V are computed once:** the encoder output is projected to keys and values a single time and reused for every decode step, so cross-attention adds a fixed per-sequence cache of size $2\cdot T_k\cdot d$ per layer (both K and V) rather than a growing one; recomputing them each step wastes a full encoder-side projection per generated token.
- **Different dims:** if memory width differs from the model width, set `kdim`/`vdim` in `nn.MultiheadAttention`, or project the memory first; mismatched widths otherwise raise a shape error inside the projection.
- **Positions live in different frames:** RoPE rotates queries and keys by their own sequence positions, so applying it between decoder and encoder positions has no relative meaning; cross-attention usually omits RoPE or uses learned absolute/relative bias on the memory only.
- **Gating for stability:** Flamingo-style layers multiply the cross-attention output by $\tanh(\alpha)$ with $\alpha$ initialised at 0, so the frozen language model is unchanged at step 0; without the gate, random cross-attention perturbs a pretrained residual stream.
- **Empty or all-padded memory:** a sample with no valid memory has a fully masked row, which gives NaN on `nn.MultiheadAttention`'s slow path (e.g., training or `need_weights=True`, verified in 2.10; eval + `no_grad` + `need_weights=False` fast path avoided NaN) and backend-dependent results in SDPA; always keep one dummy memory token (or skip the layer) for such samples.
- **Cost scales with $T_q\cdot T_k$:** very long memory (video frames, documents) makes cross-attention the bottleneck; Perceiver-style bottleneck queries reduce $T_q$ to a fixed latent array.

**See:** [Scaled Dot-Product Attention](#scaled-dot-product-attention) · [Causal and Padding Masks](#causal-and-padding-masks) · [Encoder-Only, Decoder-Only, and Encoder-Decoder](transformer_block.md#encoder-only-decoder-only-and-encoder-decoder) · [Seq2Seq and Teacher Forcing](../02_deep_learning/rnn_lstm.md#seq2seq-and-teacher-forcing) · [Bahdanau and Luong Attention](../02_deep_learning/rnn_lstm.md#bahdanau-and-luong-attention) · **Learn more:** [nn.MultiheadAttention](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html) · [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)

---

### Attention Sinks and Sliding Window

**What:** Sliding-window attention lets each token attend only to the last $w$ tokens, making cost $O(Tw)$ and the KV cache fixed size. Attention sinks are initial tokens that receive large attention mass regardless of content; keeping them plus the recent window (StreamingLLM) stabilises generation past the window.

**Why/When:** Mistral uses a 4096 window (HG Part I); streaming and long chat sessions rely on sink-plus-window caching to run in bounded memory.

**Key eq:**

$$\text{allowed}(i,j)=\big[\,j\le i\,\big]\wedge\big[\,i-j\lt w\ \ \lor\ \ j\lt n_{\mathrm{sink}}\,\big],\qquad \text{cache}=n_{\mathrm{sink}}+w\ \text{tokens}$$

**Example:**

```python
import torch
T, W, S = 8, 3, 1
i, j = torch.arange(T)[:, None], torch.arange(T)[None]
m = (j <= i) & ((j > i - W) | (j < S))
print(m[7].nonzero().flatten().tolist(), m.sum(1).tolist())  # [0, 5, 6, 7] [1, 2, 3, 4, 4, 4, 4, 4]
```

**Gotchas & Edge Cases:**

- **Evicting the first token breaks softmax:** the softmax must sum to 1, so heads dump surplus attention on the first tokens (sinks) even when they are semantically irrelevant; dropping them from a plain window cache sends perplexity and fluency off a cliff, while keeping 1 to 4 initial tokens restores it (row 7 above attends to 0 and the last 3).
- **Sinks are not about meaning:** replacing the first token's text changes little; what matters is that some earlier, always-visible key absorbs probability. Some architectures instead add a learned per-head sink logit to the softmax denominator (as of 2026-12 in some recent open models), which removes the need to keep a real token.
- **Window means information horizon only through depth:** tokens older than $w$ are invisible to a layer, but stacking $L$ layers gives a theoretical receptive field $L\cdot w$; practical retrieval beyond $w$ is weak, and an evicted fact is forgotten, not compressed.
- **Position ids in the rolling cache:** StreamingLLM assigns positions inside the cache (0..n_sink+w-1) rather than original indices; with RoPE the cached keys then have to be re-rotated or stored unrotated, otherwise relative offsets between sinks and recent tokens jump when tokens are evicted. See [Rotary Position Embedding](embeddings_positional.md#rotary-position-embedding).
- **Implementation as a mask is not a saving:** the dense `[T, T]` boolean above still costs $T^2$ unless the kernel skips masked blocks; use FlashAttention `window_size`, FlexAttention block masks, or a rolling buffer with index `pos % w` to get the linear cost.
- **Alternating local/global layers:** several model families interleave sliding-window layers with a few full-attention layers, cutting cost while keeping long-range paths; the mask pattern per layer is part of the config and must be reproduced when exporting.
- **Chunk boundaries and batching:** with a fixed rolling buffer, left-padded batch rows have different valid lengths; the buffer index and mask must be per-row, or the window will include pad slots.
- **Training/inference mismatch:** a model trained with full attention and run with window-only cache degrades; models meant for streaming are trained or fine-tuned with sinks and the same windowing.
- **Sink norm phenomenon:** sink tokens usually have tiny value-vector norms, so large attention to them is a "no-op" write; see [Attention Pathologies](#attention-pathologies) for related massive activations.

**See:** [Causal and Padding Masks](#causal-and-padding-masks) · [Attention Pathologies](#attention-pathologies) · [Long-Context Architecture Tweaks](transformer_block.md#long-context-architecture-tweaks) · [Context Extension with PI, NTK, and YaRN](embeddings_positional.md#context-extension-with-pi-ntk-and-yarn) · [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · **Learn more:** [Attention? Attention! (Lil'Log)](https://lilianweng.github.io/posts/2018-06-24-attention/)

---

### Attention Pathologies

**What:** Failure modes of softmax attention: entropy collapse (logits grow until attention is one-hot and gradients vanish), rank collapse (stacked attention averages tokens toward one vector), dilution (weights flatten as context grows), sinks and massive activations, and numerical NaN/overflow.

**Why/When:** Diagnosing loss spikes, repetition, long-context retrieval failures and quantisation outliers; motivates QK-norm, logit soft-capping and residual/MLP structure around attention.

**Key eq:**

$$H(a)=-\sum_ja_j\log a_j\in[0,\log n],\qquad a=\mathrm{softmax}(s\,z)\ \xrightarrow{s\to\infty}\ \text{one-hot},\qquad \mathrm{rank}\big(A^{k}X\big)\to1$$

**Example:**

```python
import torch
torch.manual_seed(0)
z = torch.tensor([2., 1., 0., -1.])
ent = lambda p: round(-(p * p.clamp_min(1e-30).log()).sum().item(), 4)
print([ent(torch.softmax(s * z, 0)) for s in (1, 10, 100)])  # [0.9475, 0.0005, 0.0]
X = torch.randn(6, 4); A = torch.softmax(torch.randn(6, 6), -1)
spread = lambda M: round((M - M.mean(0)).norm().item(), 4)
print(spread(X), spread(A @ X), spread(torch.linalg.matrix_power(A, 20) @ X))  # 4.4632 1.1925 0.0
```

**Gotchas & Edge Cases:**

- **Entropy collapse from logit growth:** scaling logits by $s=10$ drops the entropy from 0.95 to 0.0005 nats (first line above), after which gradients through the softmax are near zero; training instabilities coincide with growing $\Vert q\Vert\Vert k\Vert$. Fixes are QK-norm, logit soft-capping and tighter weight decay; see [Logit Soft-Capping and z-Loss](prediction_heads.md#logit-soft-capping-and-z-loss).
- **Rank collapse without residuals:** repeatedly applying a fixed row-stochastic $A$ drives all tokens to the same vector (spread 4.46 to 0.0 after 20 applications), which is why attention alone is not enough; skip connections and the MLP restore rank. See [Residual Connections and Highway Paths](../02_deep_learning/training_dynamics.md#residual-connections-and-highway-paths).
- **Dilution with length:** a uniform-ish attention over $n$ keys has entropy $\log n$, so the signal from one relevant token shrinks as $1/n$ unless its logit margin grows like $\log n$; this is the "lost in the middle" and needle-retrieval failure at long context, partly addressed by temperature scaling (YaRN) and length-aware scaling.
- **Sinks and massive activations:** a few residual-stream channels develop values 100x larger on the first or delimiter tokens, and attention parks mass there; these break INT8/FP8 quantisation (per-tensor scales are dominated by outliers) and must be preserved or clipped, not rounded away. See [Attention Sinks and Sliding Window](#attention-sinks-and-sliding-window).
- **Muon and logit blow-up:** optimizers with large update norms can push query/key norms up and cause loss spikes; MuonClip-style QK-clip rescales $W_Q,W_K$ to cap logits (as of 2026-12, per HG Part I). See [Muon](../02_deep_learning/optimizers.md#muon).
- **NaN sources:** fully masked rows, `-inf - -inf`, FP16 `q @ k.T` overflow past 65504, and `0/0` in a hand-written normalisation; log the max absolute logit and clamp or cast scores to FP32 before the softmax.
- **Repetition and induction-copy loops:** heads that copy the previous token's continuation can lock generation into loops; presence/frequency penalties or sampling changes treat the symptom, while data diversity and longer-range heads treat the cause.
- **Attention weights are not explanations:** high weight does not imply causal importance, and returned weights (`need_weights=True`) are averaged over heads by default; use gradient- or ablation-based attribution for claims.
- **Sink-induced dead heads:** many heads sit almost permanently on the first token; counting "active heads" from entropy alone underestimates redundancy, since a near-one-hot head on a sink contributes almost nothing and can be pruned.

**See:** [Scaled Dot-Product Attention](#scaled-dot-product-attention) · [Vanishing and Exploding Gradients](../02_deep_learning/training_dynamics.md#vanishing-and-exploding-gradients) · [Shannon Entropy](../00_math/information_theory.md#shannon-entropy) · [Rank, Span, and Null Space](../00_math/linear_algebra.md#rank-span-and-null-space) · [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · [MoE Training Stability and Router Z-Loss](moe.md#moe-training-stability-and-router-z-loss) · **Learn more:** [Attention (machine learning)](https://en.wikipedia.org/wiki/Attention_(machine_learning)) · [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
