# Embeddings and Positional Encodings
> Scope: token embeddings and weight tying, absolute/learned/rotary/ALiBi position schemes, context-extension rescaling (PI/NTK/YaRN) and position-free (NoPE) attention · **Related:** [README.md](README.md) · [tokenization.md](tokenization.md) · [attention.md](attention.md) · [transformer_block.md](transformer_block.md) · [prediction_heads.md](prediction_heads.md) · **Source:** HG Part I + broader DL

### Token Embeddings and Weight Tying

**What:** An embedding table $E\in\mathbb R^{V\times d}$ maps each token id to a row, which is exactly a one-hot vector times $E$. Weight tying reuses the same matrix as the output projection, so logits are $hE^\top$ and the vocabulary parameters are counted once.

**Why/When:** The first layer of every language model; tying saves $V\cdot d$ parameters and is common in small and mid-size LMs, where the embedding table is a large share of the weights.

**Key eq:**

$$x_t=E[\mathrm{id}_t]=\mathrm{onehot}(\mathrm{id}_t) E,\qquad \mathrm{logits}=h E^\top\ \ (\text{tied}),\qquad \text{saved params}=V d$$

**Example:**

```python
import torch
emb = torch.nn.Embedding(10, 4); head = torch.nn.Linear(4, 10, bias=False)
ids = torch.tensor([3, 3, 7])
print(torch.allclose(emb(ids), torch.nn.functional.one_hot(ids, 10).float() @ emb.weight))  # True
head.weight = emb.weight
print(head.weight is emb.weight, sum(p.numel() for p in torch.nn.ModuleList([emb, head]).parameters()))  # True 40
print(sum(p.numel() for m in (emb, head) for p in m.parameters()))  # 80
```

**Gotchas & Edge Cases:**

- **Parameter count is easy to double:** `model.parameters()` deduplicates the shared tensor (40 above), but summing per module counts it twice (80), and the saved amount is $V\cdot d$, about 524M for $V=128\text{k}$, $d=4096$. Checkpoint size, FLOP and memory accounting must use the deduplicated count.
- **Index dtype and range:** ids must be `int64` or `int32`; an id $\ge V$ raises `IndexError` on CPU but a device-side assert on CUDA that surfaces at a later, unrelated kernel. Resizing the vocabulary after adding special tokens requires `resize_token_embeddings`-style handling of the new rows (initialise to the mean embedding, not random ${\mathcal N(0,1)}$).
- **`padding_idx` freezes one row:** its gradient is exactly zero (the row stays at its init, zero) while other rows still move; but it is a convention, not a mask, so attention still sees the pad row unless you pass a padding mask. See [Causal and Padding Masks](attention.md#causal-and-padding-masks).
- **`max_norm` mutates weights in place during forward:** `nn.Embedding(max_norm=...)` renormalises the looked-up rows under `no_grad`, which interacts badly with optimizers that keep state, tied heads and `torch.compile`; prefer explicit normalisation or weight decay.
- **Init scale and tying interact:** `nn.Embedding` initialises $\mathcal N(0,1)$ while Linear layers use about $1/\sqrt{d}$; with tied weights the output logits explode at step 0 unless the table is re-initialised (e.g. ${\mathcal N(0,0.02)}$) or the input embeddings are scaled by $\sqrt d$ as in the original Transformer. Rare tokens receive gradient mostly from the softmax denominator, so they drift toward a common negative direction.
- **Tied head changes the optimum:** input embeddings want to be similar for interchangeable tokens, while output rows must separate them for the softmax; tying works well at small scale but many large models untie, trading $V\cdot d$ parameters for a head that can specialise. Treat it as a tuning choice, not free.
- **Weight decay and sparse gradients:** under AdamW the embedding table is usually put in the no-decay group (otherwise rarely seen rows shrink toward 0); `sparse=True` embeddings work only with SGD, Adagrad or `SparseAdam`, not AdamW. See [AdamW and Decoupled Weight Decay](../02_deep_learning/optimizers.md#adamw-and-decoupled-weight-decay).
- **Untrained rows are real bugs:** tokens that never appeared in training (glitch tokens) keep near-initial embeddings and can produce erratic outputs; see [Tokenization Failure Modes](tokenization.md#tokenization-failure-modes).
- **Pad vocab to a multiple of 64/128:** Tensor Core GEMMs for the LM head and embedding gather run faster on aligned $V$; the extra rows must be masked in the softmax, otherwise they receive probability mass.

**See:** [Weight Tying and Parameter Sharing](../02_deep_learning/nn_basics.md#weight-tying-and-parameter-sharing) · [Language Modeling Head](prediction_heads.md#language-modeling-head) · [Subword Tokenization Tradeoffs](tokenization.md#subword-tokenization-tradeoffs) · [Parameter and FLOP Accounting](transformer_block.md#parameter-and-flop-accounting) · [Dot Product and Cosine Similarity](../00_math/linear_algebra.md#dot-product-and-cosine-similarity) · **Learn more:** [torch.nn.Embedding](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html)

---

### Sinusoidal Positional Encoding

**What:** Fixed sine and cosine waves at geometrically spaced wavelengths are added to the token embeddings. For each frequency $\omega_i$, the pair $(\sin\omega_ip,\cos\omega_ip)$ at position $p+k$ is a fixed rotation of the pair at $p$, so relative offsets are linear functions of the encodings.

**Why/When:** The original Transformer's parameter-free choice; still useful as a baseline and in diffusion/time-step embeddings.

**Key eq:**

$$PE(p,2i)=\sin\frac{p}{10000^{2i/d}},\qquad PE(p,2i+1)=\cos\frac{p}{10000^{2i/d}},\qquad PE(p)\cdot PE(q)=\sum_{i}\cos\big(\omega_i(p-q)\big)$$

**Example:**

```python
import torch
def pe(pos, d=4):
    i = torch.arange(d // 2); w = 10000.0 ** (-2 * i / d)
    return torch.stack([torch.sin(pos * w), torch.cos(pos * w)], -1).flatten()
print([round(v, 4) for v in pe(1.0).tolist()])  # [0.8415, 0.5403, 0.01, 0.9999]
print(torch.allclose(pe(5.0) @ pe(8.0), pe(10.0) @ pe(13.0), atol=1e-5))  # True
print(round((pe(0.0) @ pe(0.0)).item(), 4))  # 2.0
```

**Gotchas & Edge Cases:**

- **Dot product sees only $\lvert p-q\rvert$:** $PE(5)\cdot PE(8)=PE(10)\cdot PE(13)$ (second line), a symmetric function of the offset, so the raw encoding cannot tell "3 before" from "3 after"; direction must be learned through the later $W_QW_K^\top$ projection.
- **Norm is constant:** $\Vert PE(p)\Vert^2=d/2$ (2.0 for $d=4$), so the encoding competes with token embeddings of scale $\mathcal N(0,1)$ or $0.02$; the original recipe multiplies embeddings by $\sqrt d$ before adding to keep the position signal proportionate. Adding rather than concatenating also entangles content and position.
- **Interleaved vs concatenated layout:** the paper interleaves sin at even and cos at odd indices (as above); other code stacks all sines then all cosines. Both are fine alone but loading a pretrained model with the other layout silently breaks it.
- **Precision of $p\cdot\omega$:** compute the table in FP32/FP64 and cache it with `register_buffer(..., persistent=False)`; in BF16 the product $p \omega_0$ (e.g. 4096) has 8-bit mantissa error larger than the high-frequency period, destroying fine position.
- **Poor extrapolation in practice:** despite being defined for any $p$, models trained to length $L$ degrade beyond it because attention heads learn $L$-specific patterns of the low-frequency phases; "theoretically unbounded" is not "works unbounded" (HG Part I).
- **Base 10000 is a convention:** the longest wavelength is $2\pi\cdot10000$ positions; for contexts well under that, many low-frequency channels are nearly constant and carry little position information, which is why long-context variants change the base.
- **Not trained, but still fed:** the table is a buffer, not a parameter; ensure it is on the right device and dtype, and sliced to the current sequence length (`pe[:T]`) rather than the maximum.
- **Relative-position claim is approximate:** $PE(p+k)=R_kPE(p)$ is exact, but attention then applies $W_Q,W_K$ which do not commute with $R_k$, so exact relative-position invariance is not preserved; that motivates rotary embeddings below.

**See:** [Learned Positional Embeddings](#learned-positional-embeddings) · [Rotary Position Embedding](#rotary-position-embedding) · [Scaled Dot-Product Attention](attention.md#scaled-dot-product-attention) · [Special Matrices](../00_math/linear_algebra.md#special-matrices) · **Learn more:** [Transformer positional encoding (Kazemnejad)](https://kazemnejad.com/blog/transformer_architecture_positional_encoding/) · [d2l positional information](https://d2l.ai/chapter_attention/positional-information.html)

---

### Learned Positional Embeddings

**What:** A trainable table $P\in\mathbb R^{L_{\max}\times d}$ is indexed by position and added to the token embedding, $h_p=E[x_p]+P[p]$. The model learns whatever positional features it needs, but only for positions seen in training.

**Why/When:** GPT-2 and BERT; simple and flexible for fixed-length tasks, and the standard in ViT patch grids.

**Key eq:**

$$h^{(0)}_p=E[x_p]+P[p],\qquad P\in\mathbb R^{L_{\max}\times d},\qquad \text{number of params}=L_{\max} d$$

**Example:**

```python
import torch
pos = torch.nn.Embedding(4, 3)
x = torch.zeros(2, 4, 3) + pos(torch.arange(4))
print(tuple(x.shape), pos.weight.numel())  # (2, 4, 3) 12
def ok(n):
    try: pos(torch.arange(n)); return True
    except IndexError: return False
print(ok(4), ok(5))  # True False
```

**Gotchas & Edge Cases:**

- **Hard maximum length:** index $L_{\max}$ and beyond raises `IndexError` on CPU (second line above) or a CUDA device-side assert; there is no extrapolation, so inference beyond the trained length needs interpolation or retraining.
- **Late positions are undertrained:** most documents are shorter than $L_{\max}$, so the last rows get few gradient updates and are noisy; packing documents or length curricula even this out.
- **Broadcast shape:** `pos(arange(T))` is `[T, d]` and is added to `[B, T, d]` by broadcasting; building it on the wrong device or with `arange(L_max)` instead of `arange(T)` raises a shape error or silently adds padding positions.
- **Left padding shifts positions:** with left-padded batches, `arange(T)` assigns pad slots positions 0..k-1 and real tokens the wrong ones; pass explicit `position_ids` from the attention mask (`cumsum(-1) - 1`). Training with right padding and generating with left padding is a classic train/serve mismatch.
- **Packing and document boundaries:** when multiple documents are packed into one sequence, positions should restart per document (together with a block-diagonal mask), otherwise the model sees positions that never occurred at that offset in single-document training.
- **Extending length:** copy or linearly interpolate the table to a larger $L'$ and fine-tune; ViT interpolates 2D positional grids (bicubic) when image resolution changes, which is the same idea as position interpolation for RoPE.
- **Parameter cost:** $L_{\max} d$ extra weights (e.g. 2048x768 is 1.6M), negligible compared with the token table but not free for very long contexts, and each row needs its own optimizer state; decide on the decay group.
- **Not shift-invariant:** the same phrase at positions 3 and 300 has unrelated added vectors, so the model must relearn patterns per position region; relative schemes (RoPE, ALiBi) build in translation equivariance.

**See:** [Sinusoidal Positional Encoding](#sinusoidal-positional-encoding) · [Rotary Position Embedding](#rotary-position-embedding) · [Context Extension with PI, NTK, and YaRN](#context-extension-with-pi-ntk-and-yarn) · [Encoder-Only, Decoder-Only, and Encoder-Decoder](transformer_block.md#encoder-only-decoder-only-and-encoder-decoder) · [Causal and Padding Masks](attention.md#causal-and-padding-masks) · **Learn more:** [Designing positional encoding (HF)](https://huggingface.co/blog/designing-positional-encoding)

---

### Rotary Position Embedding

**What:** RoPE rotates each 2D pair of the query and key vector by $\mathrm{Rot}(m\theta_i)$, a plane rotation with angle proportional to the token position $m$. The dot product of a rotated query at $m$ and key at $n$ then depends only on $m-n$, so relative position enters attention without any added vector or bias.

**Why/When:** Default in most open decoder LLMs (Llama, Qwen, Mistral per HG Part I); keeps values unrotated and composes with KV caching.

**Key eq:**

$$\theta_i=b^{-2i/d},\qquad R_m=\mathrm{blockdiag}\big(\mathrm{Rot}(m\theta_0),\dots,\mathrm{Rot}(m\theta_{d/2-1})\big),\qquad (R_mq)^\top(R_nk)=q^\top R_{n-m}k$$

**Example:**

```python
import torch
def rope(x, pos, base=10000.0):
    d = x.numel(); th = base ** (-torch.arange(d // 2) * 2.0 / d)
    c, s = torch.cos(pos * th), torch.sin(pos * th); a, b = x[: d // 2], x[d // 2 :]
    return torch.cat([a * c - b * s, a * s + b * c])
q = torch.tensor([1., 2., 3., 4.]); k = torch.tensor([0.5, -1., 2., 1.])
print(round((rope(q, 7.) @ rope(k, 3.)).item(), 4), round((rope(q, 14.) @ rope(k, 10.)).item(), 4))  # -2.3887 -2.3887
print(round((q @ k).item(), 4), round((rope(q, 3.) @ rope(k, 3.)).item(), 4))  # 8.5 8.5
print(torch.allclose(rope(q, 5.).norm(), q.norm()))  # True
```

**Gotchas & Edge Cases:**

- **Pairing convention must match the weights:** this code pairs `(x[:d/2], x[d/2:])` (GPT-NeoX/HF Llama, "rotate-half"); the RoFormer paper and GPT-J pair adjacent `(x[0::2], x[1::2])`. Using the wrong one on the same $q,k$ gives $-2.3887$ vs $12.2861$ for offset 4 and garbage attention, with identical shapes and no error; converting checkpoints requires permuting the $W_Q,W_K$ rows.
- **Relative and norm preserving:** equal offsets give equal scores ($-2.3887$ for both $(7,3)$ and ${(14,10)}$), and offset 0 recovers $q\cdot k$ (8.5); each rotation preserves vector norm. Only $q$ and $k$ are rotated, never $v$, so there is no positional signal in the value stream.
- **Compute angles in FP32:** `pos * theta` for positions in the tens of thousands loses the high-frequency phase in BF16/FP16; compute cos/sin in FP32 (cache a `[T, d/2]` table), then cast the rotated $q,k$. Large `base` or long contexts make this worse.
- **Frequencies span many scales:** $\theta_0=1$ rad per position wraps every 6 tokens, while the lowest frequencies rotate by a small fraction of a turn over the whole context, so they act as near-absolute/semantic channels. Raising `base` (Llama 3 uses 500000, Code Llama 1e6) stretches the low frequencies for longer contexts.
- **Partial rotary:** many models rotate only a fraction of each head dimension (`rotary_dim < head_dim`, e.g. 25% in GPT-NeoX-style) and leave the rest position-free; shapes of `cos`/`sin` must match `rotary_dim`, not `head_dim`.
- **KV cache stores rotated keys:** keys carry their absolute position baked in, so evicting or shifting a cache (sliding windows, prefix sharing, StreamingLLM) requires consistent position ids; re-rotating cached keys by a delta is possible because rotations compose. See [Attention Sinks and Sliding Window](attention.md#attention-sinks-and-sliding-window).
- **`position_ids` with padding:** use positions from the attention mask (`cumsum(-1) - 1`, clamped at 0), otherwise left-padding shifts all real positions by the pad count and the offsets are wrong versus training.
- **MLA decouples RoPE:** latent-compressed keys cannot absorb a position-dependent rotation, so [Multi-Head Latent Attention](attention.md#multi-head-latent-attention) keeps a separate small RoPE sub-vector per head.
- **Complex-number form:** `torch.polar`-based implementations treat pairs as complex numbers; BF16 complex is unsupported, so cast to FP32 first and watch memory for `[B, T, H, d/2]` complex temporaries.

**See:** [Context Extension with PI, NTK, and YaRN](#context-extension-with-pi-ntk-and-yarn) · [ALiBi and Relative Position Biases](#alibi-and-relative-position-biases) · [Scaled Dot-Product Attention](attention.md#scaled-dot-product-attention) · [Special Matrices](../00_math/linear_algebra.md#special-matrices) · [Dot Product and Cosine Similarity](../00_math/linear_algebra.md#dot-product-and-cosine-similarity) · **Learn more:** [Rotary embeddings (EleutherAI)](https://blog.eleuther.ai/rotary-embeddings/)

---

### ALiBi and Relative Position Biases

**What:** ALiBi adds a static, head-specific penalty $-m_h\lvert i-j\rvert$ to the attention logits and uses no positional embedding at all. Learned relative biases (T5) instead add a per-head scalar looked up from a bucketed distance $i-j$.

**Why/When:** Cheap length extrapolation (BLOOM and MPT use ALiBi per HG Part I); relative biases suit encoder-decoder models.

**Key eq:**

$$\mathrm{softmax}_j\Big(\frac{q_i\cdot k_j}{\sqrt{d_k}}-m_h\lvert i-j\rvert\Big),\qquad m_h=2^{-8h/H}\ \ (h=1,\dots,H)$$

**Example:**

```python
import torch
H, T = 8, 4
slopes = 2 ** (-8 * torch.arange(1, H + 1) / H)
print([round(s, 6) for s in slopes[[0, 1, 7]].tolist()])  # [0.5, 0.25, 0.003906]
print([round(v, 4) + 0.0 for v in (-slopes[0] * (3 - torch.arange(T))).tolist()])  # [-1.5, -1.0, -0.5, 0.0]
```

**Gotchas & Edge Cases:**

- **Sign and direction:** the bias must be non-positive and grow in magnitude with distance (row for query 3 above: $-1.5,-1.0,-0.5,0$); a sign error rewards far tokens and the model collapses. With causal masking use $i-j\ge0$; in bidirectional use $\lvert i-j\rvert$, which cannot distinguish left from right.
- **Slopes are geometric per head:** $m_h=2^{-8h/H}$ gives 0.5 down to $2^{-8}=0.0039$ for $H=8$; steep heads attend locally and flat heads globally. For non-power-of-two $H$ implementations interleave slopes from the next power of two, so head counts matter when porting.
- **Added after scaling:** the bias is added to the logits that are already scaled by $1/\sqrt{d_k}$ in most code, so a slope's effect is independent of $d_k$; adding it before the scale divides it by $\sqrt{d_k}$.
- **Extrapolation is real but limited:** it degrades gracefully beyond the training length because distant tokens are penalised, but recall of far content weakens as the bias dominates; scaling laws and long-context evaluation show RoPE with extension methods often wins at very long length.
- **Kernel and memory cost:** a dense `[H, T, T]` float bias fed to SDPA forces the memory-efficient or math backend because the flash backend does not take arbitrary float masks; FlashAttention-2 packages take `alibi_slopes` natively and avoid materialising it. See [Scaled Dot-Product Attention](attention.md#scaled-dot-product-attention).
- **Position ids and padding:** the bias is built from token positions; with left padding the distance between real tokens is unchanged, but biases for pad slots still enter the softmax unless masked; combine with an explicit padding mask in the same additive form (use `-inf`/`finfo.min` there, not the ALiBi value).
- **T5 relative bias:** a learned `[num_buckets, H]` table indexed by exact distance for small offsets and logarithmically spaced buckets beyond (clamped at a max distance), shared across layers; distances above the cap all share one bias, so the model cannot resolve exact far offsets.
- **No positional signal in values or the residual stream:** relative-bias schemes inject position only through logits, so tasks needing absolute position (e.g. "the 5th token") must learn it from the causal-mask structure; see [NoPE and Position Implicitness](#nope-and-position-implicitness).

**See:** [Rotary Position Embedding](#rotary-position-embedding) · [Causal and Padding Masks](attention.md#causal-and-padding-masks) · [Multi-Head Attention](attention.md#multi-head-attention) · [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · **Learn more:** [Designing positional encoding (HF)](https://huggingface.co/blog/designing-positional-encoding)

---

### Context Extension with PI, NTK, and YaRN

**What:** To use a RoPE model beyond its trained length $L$, rescale the frequencies so positions fall back into the rotation range seen in training. Position Interpolation (PI) divides every position by $s=L'/L$; NTK-aware scaling raises the RoPE base so high frequencies stay and low ones stretch; YaRN interpolates per frequency band and adds an attention temperature.

**Why/When:** Cheap long-context adaptation (a short fine-tune, or none for dynamic NTK) of an existing RoPE model instead of retraining from scratch.

**Key eq:**

$$\text{PI: }\theta_i\to\theta_i/s,\qquad \text{NTK: }b'=b s^{ d/(d-2)},\qquad \text{YaRN: }\theta_i\to\big[(1-\gamma_i)\tfrac{\theta_i}{s}+\gamma_i\theta_i\big],\ \ q,k\text{ scale }\sqrt{1/t}\approx0.1\ln s+1$$

**Example:**

```python
import torch
d, s, base = 8, 4.0, 10000.0
th = base ** (-torch.arange(0, d, 2) / d)
ntk = (base * s ** (d / (d - 2))) ** (-torch.arange(0, d, 2) / d)
print([round(v, 4) for v in th.tolist()])  # [1.0, 0.1, 0.01, 0.001]
print([round(v, 4) for v in (th / s).tolist()])  # [0.25, 0.025, 0.0025, 0.0003]
print([round(v, 4) for v in (ntk / th).tolist()])  # [1.0, 0.63, 0.3969, 0.25]
```

**Gotchas & Edge Cases:**

- **PI shrinks every frequency by $s$:** the second line above divides all $\theta_i$ by 4, including the highest frequency, so adjacent tokens become 4x harder to tell apart; PI therefore needs a short fine-tune and costs local resolution, whereas high-frequency dims never needed interpolation.
- **NTK-aware keeps the top frequency:** the ratio $\theta'_i/\theta_i$ runs from 1.0 for $i=0$ to exactly $1/s=0.25$ for the lowest-frequency dim (third line), because $b'=b s^{d/(d-2)}$ makes the last dimension scale by exactly $s$; it often works with no fine-tuning but extrapolates the low frequencies slightly beyond what they saw.
- **YaRN is a per-dimension ramp:** wavelengths much shorter than $L$ stay unscaled, wavelengths longer than $L$ are interpolated by $1/s$, and a linear ramp blends them; YaRN also scales attention logits via a temperature (about $0.1\ln s+1$ applied to $q$ and $k$ together, as in HF `attention_factor`, so logits receive its square). Forgetting the factor loses perplexity at long length.
- **Dynamic NTK changes the base at inference:** as the sequence grows beyond $L$ the base is recomputed per step, so cached keys were rotated with a smaller base than new keys; the cache becomes inconsistent unless it is recomputed or the dynamic scaling is applied only to new positions.
- **Short-context degradation:** static scaling alters all positions, so quality at lengths $\le L$ can drop a little (PI most, YaRN least); evaluate at short and long length and prefer the method trained for the target.
- **Config must match across stacks:** HF `rope_scaling` (`rope_type`, `factor`, `original_max_position_embeddings`), vLLM and llama.cpp each implement variants (Llama 3.1 uses its own frequency-smoothing "llama3" type); serving with a different method than the fine-tune silently degrades long-context quality.
- **Evaluate with retrieval, not only perplexity:** low perplexity at 128k can coexist with failed passkey/needle retrieval because perplexity is dominated by local context; use retrieval and multi-hop tests, and see [Long-Context Architecture Tweaks](transformer_block.md#long-context-architecture-tweaks).
- **Precision and base interplay:** very large bases (500k to 1M) plus BF16 cos/sin tables lose phase resolution; compute the table in FP32 regardless of the scaling method.

**See:** [Rotary Position Embedding](#rotary-position-embedding) · [Long-Context Architecture Tweaks](transformer_block.md#long-context-architecture-tweaks) · [Attention Sinks and Sliding Window](attention.md#attention-sinks-and-sliding-window) · [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · **Learn more:** [Rotary embeddings (EleutherAI)](https://blog.eleuther.ai/rotary-embeddings/) · [Designing positional encoding (HF)](https://huggingface.co/blog/designing-positional-encoding)

---

### NoPE and Position Implicitness

**What:** NoPE (no positional encoding) trains a causal decoder with no explicit position signal at all. The causal mask still leaks order, because a token at position $i$ can attend to exactly $i+1$ keys, so uniform attention yields an average over a prefix whose magnitude reveals $i$.

**Why/When:** Studies at small scale show NoPE can generalise to longer lengths than explicit schemes, and some long-context architectures explore interleaved RoPE/NoPE layer patterns (e.g. iRoPE-style designs; check the model config before assuming which layers carry RoPE).

**Key eq:**

$$o_i=\sum_{j\le i}\frac{e^{s_{ij}}}{\sum_{k\le i}e^{s_{ik}}}v_j\ \ \xrightarrow{\ s_{ij}\equiv c\ }\ \ o_i=\frac{1}{i+1}\sum_{j\le i}v_j$$

**Example:**

```python
import torch
v = torch.tensor([1., 0., 0., 0.]).view(1, 1, 4, 1)
q = k = torch.zeros(1, 1, 4, 1)
sd = torch.nn.functional.scaled_dot_product_attention
print([round(x, 4) for x in sd(q, k, v, is_causal=True).flatten().tolist()])  # [1.0, 0.5, 0.3333, 0.25]
print([round(x, 4) for x in sd(q, k, v).flatten().tolist()])  # [0.25, 0.25, 0.25, 0.25]
```

**Gotchas & Edge Cases:**

- **Causal masking leaks position:** identical tokens still produce outputs $1,\tfrac12,\tfrac13,\tfrac14$ (first line), so the position index is decodable from the average; without the mask (second line) the output is permutation-invariant and a bidirectional NoPE encoder cannot represent order at all.
- **Needs a causal, BOS-like anchor:** the implicit count works best when the first token is a consistent start token (sink-like) that early layers can attend to as a reference; packing documents without resetting masks or dropping the start token weakens the implicit signal.
- **Absolute, not relative:** the leaked signal is the prefix length, an absolute position in the causal frame; it does not directly give translation-invariant relative offsets, so exact local patterns (copying the previous token) must be learned from content and prefix structure.
- **Depth and capacity requirement:** decoding the count and then using it requires several layers; shallow or narrow NoPE models underperform RoPE, and evidence of length generalisation at large scale is mixed and benchmark-dependent.
- **Hybrid designs:** an illustrative iRoPE-style design interleaves RoPE (local/chunked) layers with NoPE global-attention layers to preserve local precision while allowing very long global context; conflicting RoPE settings across layer types make config porting error-prone.
- **Length generalisation is still bounded:** softmax over a growing number of keys dilutes attention (entropy rises with $n$), so NoPE still degrades at lengths far beyond training unless temperature or scaling is adjusted; see [Attention Pathologies](attention.md#attention-pathologies).
- **Checking for it:** a quick test is to randomly permute the prefix and see whether logits change; a bidirectional encoder without positions will be exactly invariant, a causal NoPE decoder will not.
- **Interaction with padding:** left-padded batches change the number of attendable keys for the first real token if pad keys are not masked out; always supply the padding mask, since there is no explicit position id to fix it.

**See:** [Causal and Padding Masks](attention.md#causal-and-padding-masks) · [Attention Sinks and Sliding Window](attention.md#attention-sinks-and-sliding-window) · [Rotary Position Embedding](#rotary-position-embedding) · [Encoder-Only, Decoder-Only, and Encoder-Decoder](transformer_block.md#encoder-only-decoder-only-and-encoder-decoder) · **Learn more:** [Designing positional encoding (HF)](https://huggingface.co/blog/designing-positional-encoding)
