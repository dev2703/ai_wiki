# Transformer Block
> Scope: encoder/decoder topologies, pre- vs post-norm placement, FFN/SwiGLU, residual stream & LayerScale, param/FLOP accounting, and long-context tweaks · **Related:** [README.md](README.md) · [attention.md](attention.md) · [embeddings_positional.md](embeddings_positional.md) · [moe.md](moe.md) · [regularization_norm.md](../02_deep_learning/regularization_norm.md) · **Source:** HG Part I + broader DL

### Encoder-Only, Decoder-Only, and Encoder-Decoder

**What:** Transformer architectures share the same attention + FFN building block arranged in three topologies: **encoder-only** (bidirectional self-attention; BERT/DeBERTa), **decoder-only** (causal self-attention; GPT/Llama/Qwen/DeepSeek), and **encoder-decoder** (bidirectional encoder + causal decoder with cross-attention; T5/BART/Whisper).

**Why/When:** Encoder-only leads embedding, reranking, and low-latency classification; decoder-only dominates general generation and ICL at scale; encoder-decoder suits fixed-input transduction (ASR, translation, vision-to-text).

**Key eq:**

$$\text{Enc: } A_{ij} \text{ full } (i,j \le T), \qquad \text{Dec: } A_{ij} = 0 \text{ for } j \gt i, \qquad \text{Enc-Dec: } \mathrm{CrossAttn}(Q_{\mathrm{dec}}, K_{\mathrm{enc}}, V_{\mathrm{enc}})$$

**Example:**

```python
import torch, torch.nn as nn
torch.manual_seed(0)
enc = nn.TransformerEncoderLayer(d_model=16, nhead=4, dim_feedforward=64, batch_first=True)
dec = nn.TransformerDecoderLayer(d_model=16, nhead=4, dim_feedforward=64, batch_first=True)
x = torch.randn(2, 5, 16); mem = torch.randn(2, 7, 16)
causal = nn.Transformer.generate_square_subsequent_mask(5, dtype=torch.bool)
print(tuple(enc(x).shape), tuple(dec(x, mem, tgt_mask=causal).shape))              # (2, 5, 16) (2, 5, 16)
print(enc.norm_first, causal[0, 1].item(), causal[1, 0].item())                    # False True False
# Decoder-only uses causal self-attention only (no cross-attention)
print(sum(p.numel() for p in enc.parameters()), sum(p.numel() for p in dec.parameters())) # 3280 4400
```

**Gotchas & Edge Cases:**

- **`nn.Transformer*` defaults to `batch_first=False` AND `norm_first=False`:** Out of the box, PyTorch's built-in layers expect `[T, B, d]` (not `[B, T, d]`) and use unstable **post-norm** (`False` above), unlike every modern LLM! Always pass `batch_first=True, norm_first=True` explicitly.
- **Mask polarity flips between APIs:** `generate_square_subsequent_mask(..., dtype=torch.bool)` sets `True` to **mask out** (`causal[0, 1] == True` above), matching `nn.TransformerDecoderLayer` / `nn.MultiheadAttention`, whereas `F.scaled_dot_product_attention` uses `True` to **keep**! Mixing them silently leaks future tokens or produces all-NaN rows.
- **`nn.TransformerDecoderLayer` is NOT decoder-only:** It includes a **cross-attention** block expecting encoder `memory` (`4400` params vs `3280` above). To build a GPT/Llama-style decoder-only stack, use `TransformerEncoderLayer` with `is_causal=True` and a causal mask — or write the block directly!
- **Prefix-LM vs causal decoder:** Prefix-LM keeps bidirectional attention over the prompt and causal over the response; it improves encoding slightly yet loses clean single-pass KV-cache reuse across multi-turn prompts and rarely wins at trillion-token scale.
- **Encoder-decoder KV cache complexity:** Serving must maintain *both* a static encoder cross-attention KV cache and a growing decoder self-attention KV cache; decoder-only keeps one uniform cache and simpler tensor-parallel scheduling.
- **BERT-style `[CLS]` pooling vs causal last-token pooling:** Using the first token of a decoder-only model for classification captures **only token 0** (causal mask blocks future tokens!). Always pool the last non-pad token (or mean-pool) for decoder-only classifiers.
- **Bidirectional mask leakage during training:** Forgetting `tgt_is_causal=True` / `tgt_mask` in `TransformerDecoderLayer` lets every target position attend to itself and future tokens, yielding near-zero training loss and total failure at generation time.

**See:** [Causal and Padding Masks](attention.md#causal-and-padding-masks) · [Cross-Attention](attention.md#cross-attention) · [Seq2Seq and Teacher Forcing](../02_deep_learning/rnn_lstm.md#seq2seq-and-teacher-forcing) · [Conditional and Classification Heads](prediction_heads.md#conditional-and-classification-heads) · **Learn more:** [torch.nn.Transformer](https://docs.pytorch.org/docs/stable/generated/torch.nn.Transformer.html) · [torch.nn.TransformerEncoderLayer](https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoderLayer.html) · [torch.nn.TransformerDecoderLayer](https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerDecoderLayer.html)

---

### Pre-Norm vs Post-Norm

**What:** Canonical definitions live in [Layer Normalization](../02_deep_learning/regularization_norm.md#layer-normalization) and [RMSNorm](../02_deep_learning/regularization_norm.md#rmsnorm). **Post-norm** applies normalization *after* the residual addition (classic 2017 Transformer, BERT), bounding activation variance at each layer; **pre-norm** applies it *before* each sublayer (GPT-2/3, Llama, Qwen), leaving an unnormalized identity skip path from input to output.

**Why/When:** Pre-norm enables stable training of deep LLMs without delicate warmup schedules; post-norm (or sandwich/peri-norm) occasionally gives sharper representations at shallow depth or when stabilized with DeepNorm/QK-Norm.

**Key eq:**

$$\text{Post: } h_{\ell+1} = \mathrm{Norm}\bigl(h_\ell + F_\ell(h_\ell)\bigr), \qquad \text{Pre: } h_{\ell+1} = h_\ell + F_\ell\bigl(\mathrm{Norm}(h_\ell)\bigr)$$

**Example:**

```python
import torch, torch.nn as nn
torch.manual_seed(0)
L, d = 12, 16; x0 = torch.randn(1, 4, d)
sub = lambda z: z @ torch.randn(d, d) * 0.5
ln = nn.LayerNorm(d)
h_pre, h_post = x0.clone(), x0.clone()
for _ in range(L):
    h_pre = h_pre + sub(ln(h_pre))          # residual variance grows ~O(L)
    h_post = ln(h_post + sub(h_post))       # residual variance clamped at ~1
print(round(h_pre.var(correction=0).item(), 3), round(h_post.var(correction=0).item(), 3)) # 34.369 1.0
print(nn.TransformerEncoderLayer(d_model=16, nhead=4, norm_first=True).norm_first)         # True
```

**Gotchas & Edge Cases:**

- **Pre-norm requires a *final* norm before the LM head:** Because residual variance grows roughly as $O(L)$ (`34.369` above vs `1.0` for post-norm), forgetting the final `RMSNorm`/`LayerNorm` after block $L-1$ feeds huge, uncalibrated hidden states straight into `lm_head`.
- **Post-norm kills early gradients without long warmup:** Every residual hop passes through a LayerNorm Jacobian, scaling gradients down across deep stacks when weights are near init — causing divergence or stalled training without careful warmup and small LR.
- **Pre-norm *curse of depth* (late-layer redundancy):** Because $\mathrm{Var}(h_\ell)$ grows linearly with $\ell$, each fixed-norm sublayer update $F_\ell(\mathrm{Norm}(h_\ell))$ contributes a shrinking *relative* fraction $O(1/\sqrt{\ell})$ to the residual stream, making deep layers act nearly like identity maps (mitigated by LayerNorm scaling, Peri-LN, or LayerScale).
- **Sandwich / Peri-Norm adds a post-sublayer norm:** Placing a norm both *before* and *after* each sublayer (before the residual add, used in CogView and Gemma-2/3; OLMo-2 uses reordered post-sublayer norms) bounds branch output magnitude while preserving the clean identity skip path — catching loss spikes at scale without hurting gradient flow.
- **Parallel attention + FFN (GPT-J / PaLM style):** Computing $h + \mathrm{Attn}(\mathrm{Norm}(h)) + \mathrm{FFN}(\mathrm{Norm}(h))$ saves one norm pass and enables fused QKV+FFN projections, trimming latency slightly at a tiny quality tradeoff at small scale.
- **Weight-decay / checkpoint-conversion trap:** Pre-norm and post-norm checkpoints have identical parameter names and tensor shapes in custom code — loading one topology's weights into the other runs silently and outputs total garbage!
- **FP16 overflow risk in pre-norm:** Unbounded $O(L)$ residual growth in very deep pre-norm stacks pushes late-layer activations toward FP16's `65504` ceiling (`BF16` avoids this overflow).

**See:** [Layer Normalization](../02_deep_learning/regularization_norm.md#layer-normalization) · [RMSNorm](../02_deep_learning/regularization_norm.md#rmsnorm) · [Residual Stream and Layer Scaling](#residual-stream-and-layer-scaling) · [Residual Connections and Highway Paths](../02_deep_learning/training_dynamics.md#residual-connections-and-highway-paths) · **Learn more:** [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/) · [Transformer Block (d2l)](https://d2l.ai/chapter_transformers/transformer-block.html)

---

### Feed-Forward Networks and SwiGLU

**What:** The token-wise FFN applies the same two-layer MLP independently at every sequence position, storing most of a dense Transformer's parameters (~2/3 of block weights). SwiGLU replaces the standard two-matrix ReLU/GELU MLP with a *gated* three-matrix product: `W_down(SiLU(W_gate x) * (W_up x))`, consistently improving perplexity per parameter and FLOP.

**Why/When:** Standard in Llama, Mistral, Qwen, DeepSeek, Gemma (GeGLU), and PaLM; typically uses hidden width $d_{\mathrm{ff}} = \tfrac{8}{3} d$ rounded up to a hardware-friendly multiple of `64`/`128`/`256`.

**Key eq:**

$$\mathrm{FFN}(x) = W_2\,\phi(W_1 x), \qquad \mathrm{SwiGLU}(x) = W_{\mathrm{down}}\bigl(\mathrm{SiLU}(W_{\mathrm{gate}} x) \odot (W_{\mathrm{up}} x)\bigr), \quad d_{\mathrm{ff}} \approx \frac{8}{3} d$$

**Example:**

```python
import torch, torch.nn as nn, torch.nn.functional as F
d = 4096
d_ff_std = 4 * d
d_ff_swi = int(round((8 * d / 3) / 256) * 256)  # 8/3 d rounded to multiple of 256
print(d_ff_std, d_ff_swi)                        # 16384 11008
print(2 * d * d_ff_std, 3 * d * d_ff_swi)        # 134217728 135266304
torch.manual_seed(0)
x = torch.randn(2, 4, 8)
wg, wu, wd = nn.Linear(8, 16, bias=False), nn.Linear(8, 16, bias=False), nn.Linear(16, 8, bias=False)
y = wd(F.silu(wg(x)) * wu(x))
print(tuple(y.shape), round(y.std().item(), 4))  # (2, 4, 8) 0.1499
```

**Gotchas & Edge Cases:**

- **Setting `d_ff = 4*d` with SwiGLU silently balloons params by 50%!** Because SwiGLU uses **three** matrices (`gate`, `up`, `down`) instead of two, `4*d` produces $12 d^2$ params/block instead of $8 d^2$. Match budget with $d_{\mathrm{ff}} \approx \frac{8}{3} d$ (`11008` for `d=4096` above, giving `135.3M` vs `134.2M`).
- **Round `d_ff` for Tensor Cores:** Unaligned widths (like raw `10922`) waste GPU tile padding and break fused `FP8`/`BF16` GEMM kernels. Always round to a multiple of `64`, `128`, or `256` (e.g., Llama-2 7B uses `11008 = 43 * 256`; Llama-3 8B uses `14336 = 56 * 256`).
- **SwiGLU `bias=False` convention:** Nearly all modern LLMs drop biases in `gate`/`up`/`down` projections to save memory bandwidth and simplify kernel fusion. Loading weights into a layer built with default `bias=True` crashes or leaves random biases!
- **Swapped `gate` vs `up` in fused projections:** Fusing `W_gate` and `W_up` into one `[2*d_ff, d]` matrix saves a kernel launch, yet chunking the output as `(up, gate)` instead of `(gate, up)` breaks checkpoint compatibility completely even though all shapes match.
- **Multiplicative gating creates massive activations / outliers:** Because `SiLU(W_gate x) * (W_up x)` multiplies two unbounded signals, rare tokens produce extreme activation spikes (orders of magnitude larger than normal), breaking naive FP16 or per-tensor INT8 quantization. Use BF16 or per-channel/group quantization.
- **GeGLU vs SwiGLU vs ReGLU:** Gemma uses `GELU` (`approximate='tanh'`) in the gate (`GeGLU`); some sparsity-focused models use `ReLU^2`. Swapping activations without retraining degrades quality heavily.
- **FFN holds ~2/3 of dense block params (even more with GQA):** With GQA reducing K/V projections, the FFN represents `75–85%` of total block parameters — why MoE replaces the dense FFN first!

**See:** [Activation Functions](../02_deep_learning/nn_basics.md#activation-functions) · [Parameter and FLOP Accounting](#parameter-and-flop-accounting) · [Sparse Mixture of Experts](moe.md#sparse-mixture-of-experts) · **Learn more:** [Wikipedia: Swish function](https://en.wikipedia.org/wiki/Swish_function)

---

### Residual Stream and Layer Scaling

**What:** In a residual Transformer, the sequence of hidden states $h_0, h_1, \dots, h_L$ forms a shared additive *residual stream* into which every attention head and FFN reads and writes. Output-projection scaling ($1/\sqrt{2L}$ at init) and **LayerScale** (learnable per-channel multipliers $\gamma_{\mathrm{ls}}$ initialized small, e.g., `1e-2`–`1e-5`) keep stream variance controlled across very deep stacks.

**Why/When:** Explains why mechanistic interpretability treats the stream as a communication bus, and why scaling depth (`L >= 24..100+`) requires explicit branch attenuation at initialization.

**Key eq:**

$$h_L = h_0 + \sum_{\ell=0}^{L-1} \gamma_{\mathrm{attn}}^{(\ell)} \odot \mathrm{Attn}_\ell(\tilde{h}_\ell) + \sum_{\ell=0}^{L-1} \gamma_{\mathrm{ffn}}^{(\ell)} \odot \mathrm{FFN}_\ell(\hat{h}_\ell), \qquad \sigma_{\mathrm{out}} = \frac{\sigma_0}{\sqrt{2L}}$$

**Example:**

```python
import torch
torch.manual_seed(0)
L, d = 8, 16; x = torch.randn(1, 4, d)
ls = torch.full((d,), 1e-2)                 # LayerScale small per-channel init
out_scale = 1.0 / (2.0 * L) ** 0.5          # GPT-2 output projection scaling
h_plain, h_scaled, h_ls = x.clone(), x.clone(), x.clone()
for _ in range(L):
    delta = torch.randn_like(x)
    h_plain = h_plain + delta; h_scaled = h_scaled + out_scale * delta; h_ls = h_ls + ls * delta
print(round(h_plain.var().item(), 3), round(h_scaled.var().item(), 3), round(h_ls.var().item(), 3)) # 8.098 1.309 1.092
print(round(out_scale, 4))                                                                          # 0.25
```

**Gotchas & Edge Cases:**

- **Residual variance grows linearly without scaling:** Adding $L$ unit-variance deltas inflates stream variance from `1` to `1 + L` (`9` expected, `8.098` observed above for 8 layers; adding both attention and FFN gives `1 + 2L`). GPT-2 scales `W_o` and `W_down` init std by $1/\sqrt{2L}$ (`0.25` above, variance `1.309`); omitting this makes early training chaotic in deep models.
- **Zero-init residual branches vs dead symmetry:** Initializing a residual branch output matrix or LayerScale vector to *exact* `0` gives clean identity start, yet slows early symmetry breaking if both factors of a product are zero (e.g., `W_down` and `W_up`). Zero only the **last** linear projection or use tiny nonzero LayerScale (`1e-4`–`1e-2`).
- **Don't apply weight decay to LayerScale vectors:** Standard AdamW decay pulls small $\gamma_{\mathrm{ls}}$ values right back to `0`, effectively deleting layers! Put LayerScale in the `weight_decay=0.0` parameter group.
- **In-place `h += sublayer(h)` autograd risk:** Only safe if `h` is not reused by a branch needing its pre-update value (e.g., saved by LayerNorm backward or `torch.utils.checkpoint`). Prefer out-of-place `h = h + sublayer(h)` unless verified.
- **DeepNorm scales the *skip* branch (`alpha * h`):** DeepNorm (post-norm) multiplies the residual highway by $\alpha = (2L)^{1/4}$ and shrinks init of `v, o, ffn` weights by $\beta = (8L)^{-1/4}$ to train 1000-layer Transformers stably — do not confuse with pre-norm `1/sqrt(2L)` scaling!
- **Residual stream superposition & precision:** Late layers encode many features additively in the same $d$-dimensional vector, creating massive magnitude disparities between dominant outlier dimensions and quiet dimensions; truncating the stream to FP16/INT8 degrades downstream layers disproportionately.

**See:** [Pre-Norm vs Post-Norm](#pre-norm-vs-post-norm) · [Residual Connections and Highway Paths](../02_deep_learning/training_dynamics.md#residual-connections-and-highway-paths) · [Xavier and He Initialization](../02_deep_learning/training_dynamics.md#xavier-and-he-initialization) · **Learn more:** [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/)

---

### Parameter and FLOP Accounting

**What:** Back-of-the-envelope Transformer sizing counts dense parameters per block as MHA/GQA attention projections plus dense FFN (or MoE) weights, and estimates dense training compute as $C \approx 6 N D$ FLOPs ($2N$ forward, $4N$ backward) plus the quadratic attention term $12 L d T$ per token for long contexts.

**Why/When:** Sanity-checks VRAM budgets (`~16–18` bytes/param for mixed-precision AdamW training, `~2` bytes/param for BF16 inference), Chinchilla compute-optimal ratios, and MFU (Model FLOPs Utilization).

**Key eq:**

$$P_{\mathrm{block}} = \underbrace{2d^2 + 2 d (H_{\mathrm{kv}} d_h)}_{\text{GQA/MHA } Q,K,V,O} + \underbrace{3 d d_{\mathrm{ff}}}_{\text{SwiGLU}} + 2d, \qquad \text{FLOPs/tok}_{\mathrm{train}} \approx 6 N_{\mathrm{non\text{-}emb}} + 12 L d T$$

**Example:**

```python
# Llama-style 7B-class config: L=32, d=4096, d_ff=11008, H=32, H_kv=32, V=32000
L, d, d_ff, V = 32, 4096, 11008, 32000
p_attn = 4 * d * d                          # MHA: Q, K, V, O
p_ffn = 3 * d * d_ff                        # SwiGLU: gate, up, down
p_block = p_attn + p_ffn + 2 * d            # + 2 RMSNorm gains
p_emb = V * d                               # untied: + V * d for LM head
p_total = L * p_block + 2 * p_emb + d
print(round(p_block / 1e6, 2), round(p_total / 1e9, 3))    # 202.38 6.738
# Training FLOPs/token ≈ 6 * N_non_emb (+ attention 12 * L * d * T for long T)
T = 4096; n_non_emb = L * p_block + p_emb
print(round(6 * n_non_emb / 1e9, 2), round(12 * L * d * T / 1e9, 2)) # 39.64 6.44
```

**Gotchas & Edge Cases:**

- **Forgetting the $12 L d T$ attention term at long context:** The classic `6ND` rule omits attention matmuls ($QK^\top$ and $AV$)! For `7B` at `T=4096`, attention adds `6.44` GFLOPs/token (~`16%` of `39.64`); at `T=128k`, attention dominates total training compute! (Note: causal masking halves actual FLOPs if FlashAttention skips the upper triangle, though some MFU reports still count full $T^2$.)
- **Embedding lookup vs LM-head FLOPs:** The input embedding table lookup uses ~`0` FLOPs (just indexing), while the output `lm_head` costs $6 V d$ FLOPs/token (forward + backward) — `262M` params at `V=128k, d=2048` is non-negligible for smaller models!
- **MoE active params $\neq$ total memory:** Sparse MoE uses `6 * N_active * D` FLOPs (plus small router overhead), yet requires GPU memory for **all** `N_total` weights, gradients, and optimizer states!
- **GQA shrinks KV projections AND KV cache:** Reducing `H_kv` from `32` to `8` cuts K/V projection params by `4x` and **KV cache VRAM by `4x`** — while keeping `Q` and `O` sizes unchanged.
- **Activation checkpointing adds `~2ND` recompute FLOPs:** Full activation checkpointing raises training cost from `6ND` to **`8ND`** FLOPs; MFU calculations that assume `6ND` look artificially higher or lower depending on whether recomputation is excluded (`hardware FLOPs` vs `model FLOPs`).
- **Tied vs untied param count:** Subtract $V \cdot d$ when `lm_head` is tied to `embed_tokens`. In `1B`-class models with `V=128k`, embeddings alone can exceed 20–30% of total parameters!
- **Attention-FLOP conventions differ:** PaLM (App. B) uses $6N + 12LdT$ per token, counting $QK^\top$ and $AV$ over the full square; Kaplan et al. count $2LTd$ per forward token ($\approx 6LdT$ for training); causal kernels that skip the upper triangle do about half of PaLM's term. State your convention when comparing MFU.

**See:** [Feed-Forward Networks and SwiGLU](#feed-forward-networks-and-swiglu) · [MQA and GQA](attention.md#mqa-and-gqa) · [Weight Tying and Parameter Sharing](../02_deep_learning/nn_basics.md#weight-tying-and-parameter-sharing) · [Sparse Mixture of Experts](moe.md#sparse-mixture-of-experts) · **Learn more:** [Transformer Block (d2l)](https://d2l.ai/chapter_transformers/transformer-block.html)

---

### Long-Context Architecture Tweaks

**What:** Naive full causal attention scales as $O(T^2)$ compute and $O(L \cdot T)$ KV-cache VRAM. Production long-context architectures cut both by interleaving **sliding-window local attention** with sparse **global full-attention** layers, combining **GQA/MLA**, **QK-Norm**, **RoPE base/YaRN scaling**, and hybrid attention + linear/SSM layers ([Hybrid Transformer-SSM Architectures](../13_state_space_models/linear_rnns_hybrids.md#hybrid-transformer-ssm-architectures)).

**Why/When:** Enables `128k` to `1M+` token contexts (Gemma-3, Command-R, Llama-4, Jamba, DeepSeek-V3) without prohibitive KV-cache memory or attention score collapse.

**Key eq:**

$$\text{KV}_{\mathrm{hybrid}} = \bigl(L_{\mathrm{full}}\, T + L_{\mathrm{swa}}\, W\bigr) \cdot 2 H_{\mathrm{kv}} d_h \cdot b, \qquad \text{ratio} \approx \frac{L_{\mathrm{full}} T + L_{\mathrm{swa}} W}{L T}$$

**Example:**

```python
# Sliding window + global (hybrid SWA/full) KV-cache memory ratio
L, T, W = 32, 131072, 4096
# 5:1 local:global interleaving (every 6th layer is full attention)
n_full = L // 6 + (1 if L % 6 else 0)
n_swa = L - n_full
full_kv = L * T
hybrid_kv = n_full * T + n_swa * W
print(n_full, n_swa, round(hybrid_kv / full_kv, 4))  # 6 26 0.2129
# Approximate FLOP ratio for attention scores at T=131072, W=4096
full_attn = L * T * T
hybrid_attn = n_full * T * T + n_swa * T * W
print(round(hybrid_attn / full_attn, 4))             # 0.2129
```

**Gotchas & Edge Cases:**

- **Pure sliding-window breaks exact long-range retrieval:** Even though effective receptive field grows as $L \cdot W$, information diffuses across hops and loses verbatim needle-in-a-haystack recall! Keep periodic full-attention layers (e.g., 1:5 global:local as in Gemma-3) or attention+SSM interleaving.
- **Forgetting to adjust RoPE `theta` base or temperature scaling:** Extending from `4k` to `128k` without increasing RoPE base (e.g., `10k -> 500k` / `1M` via ABF, NTK, or YaRN) aliases relative positions and causes sudden perplexity explosions past trained length.
- **Attention dilution at long context:** As $T$ grows, softmax spreads mass across many irrelevant tokens, flattening attention scores and diluting signal (log-$n$ attention scaling, QK-Norm, and sink tokens mitigate this — see [Attention Sinks and Sliding Window](attention.md#attention-sinks-and-sliding-window)).
- **SWA ring-buffer eviction edge case:** If a sliding-window layer evicts early tokens without preserving attention sinks (token 0–3), logits can drift sharply once sequence length passes `W`!
- **Training-inference window mismatch:** Evaluating a model trained with `W=4096` using full attention (or vice versa) shifts attention entropy immediately and breaks calibration; match mask semantics or fine-tune with the target pattern.
- **Long-context training requires sequence/ring parallelism:** Activations and KV tensors at `T >= 128k` overflow a single GPU even with batch size 1; distribute the sequence axis across devices ([Context, Ring, and Expert Parallelism](../05_llm_systems/distributed_training.md#context-ring-and-expert-parallelism)) and use FlashAttention to avoid materializing the $T \times T$ score matrix.
- **Effective context $\neq$ nominal context window:** Models claiming `128k`–`1M` context often degrade sharply on multi-hop reasoning or retrieval well before the limit (evaluate with RULER / needle-in-a-haystack across depths, not just perplexity!).

**See:** [Attention Sinks and Sliding Window](attention.md#attention-sinks-and-sliding-window) · [Context Extension with PI, NTK, and YaRN](embeddings_positional.md#context-extension-with-pi-ntk-and-yarn) · [Multi-Head Latent Attention](attention.md#multi-head-latent-attention) · [NoPE and Position Implicitness](embeddings_positional.md#nope-and-position-implicitness) · **Learn more:** [torch.nn.Transformer](https://docs.pytorch.org/docs/stable/generated/torch.nn.Transformer.html)
