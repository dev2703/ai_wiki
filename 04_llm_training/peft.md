# Parameter-Efficient Fine-Tuning (PEFT)
> Scope: LoRA formulation, rank/target selection, QLoRA, rsLoRA/LoRA+/DoRA/AdaLoRA, prefix/prompt tuning, IA3, and adapter serving/merging · **Related:** [00_math/linear_algebra.md](../00_math/linear_algebra.md) · [02_deep_learning/optimizers.md](../02_deep_learning/optimizers.md) · [03_transformers/transformer_block.md](../03_transformers/transformer_block.md) · [hallucination_safety.md](hallucination_safety.md) · **Source:** HG Part I + broader LLM

### LoRA Formulation and Scaling

**What:** Low-Rank Adaptation (LoRA) freezes each pretrained weight matrix $W$ and learns a low-rank update $\Delta W = BA$ scaled by $\alpha/r$, where $r \ll \min(d_{\mathrm{out}}, d_{\mathrm{in}})$ and LoRA scale $\alpha$ is always set relative to rank $r$. Because fine-tuning updates typically occupy a low intrinsic-dimensional subspace, LoRA captures task adaptation while cutting trainable parameters and optimizer memory below 1% of full fine-tuning.

**Why/When:** Standard default for adapting 7B–70B+ LLMs to domain data, chat formats, or per-tenant tasks when storing full optimizer states per run is infeasible or base weights must stay shared across tasks.

**Key eq:**

$$
W' = W + \frac{\alpha}{r} B A, \quad W \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}, \  B \in \mathbb{R}^{d_{\mathrm{out}} \times r}, \  A \in \mathbb{R}^{r \times d_{\mathrm{in}}}
$$

$$
y = x W^{\top} + \frac{\alpha}{r} (x A^{\top}) B^{\top}, \quad \text{init: } A \sim \mathcal{N}(0, \sigma^2), \  B = 0
$$

**Example:**

```python
import math, torch
torch.manual_seed(0)
d_in, d_out, r, alpha = 64, 32, 4, 8
W = torch.randn(d_out, d_in) * 0.02
A = (torch.randn(r, d_in) / math.sqrt(d_in)).requires_grad_()
B = torch.zeros(d_out, r, requires_grad=True)
x = torch.randn(2, d_in)
y0 = x @ W.T
y = y0 + (alpha / r) * ((x @ A.T) @ B.T)
((y - 1.0) ** 2).mean().backward()
print("step0_diff:", round((y - y0).abs().max().item(), 6), "params:", r * (d_in + d_out), "vs", d_in * d_out)  # 0.0, 384 vs 2048
print("grad_A_norm:", round(A.grad.norm().item(), 4), "grad_B_norm:", round(B.grad.norm().item(), 4))  # 0.0, 0.9454
```

**Gotchas & Edge Cases:**

- **Zeroing both $A$ and $B$ freezes training permanently:** Setting $A=0$ and $B=0$ makes both $\partial \mathcal{L}/\partial A$ and $\partial \mathcal{L}/\partial B$ identically zero on every step. Always initialize $B=0$ and $A$ random (Kaiming uniform in Hugging Face PEFT or ${\mathcal{N}(0, \sigma^2)}$), so $\Delta W = 0$ at step 0 while $B$ gets nonzero gradient immediately; $A$'s gradient is zero on step 1 only, then nonzero once $B \neq 0$.
- **Swapping $A$ and $B$ initialization changes step-0 symmetry:** Zeroing $A$ instead of $B$ produces the same step-0 identity forward pass, but breaks code/optimizers that assume `lora_B` starts at zero (e.g., LoRA+ asymmetric LR ratios, adapter-norm logging, or LoRA-FA freezing $A$). Stick to the standard $B=0$, random $A$ convention.
- **Changing $r$ with fixed `lora_alpha` silently rescales the effective step size:** Standard LoRA multiplies updates by $\alpha/r$. Doubling $r$ while holding `lora_alpha` fixed halves the forward scaling and changes gradient magnitude through $B$ and $A$; either set `alpha = r` / `alpha = 2*r`, re-tune learning rate $\eta$, or use rsLoRA scaling $\alpha/\sqrt{r}$.
- **Missing activation checkpointing still explodes memory:** LoRA eliminates optimizer states for frozen $W$, not activations saved for backpropagation through $W$ and $(x A^{\top}) B^{\top}$. Without gradient checkpointing on long contexts, activations dominate VRAM even though trainable parameters are tiny.
- **Adapter dropout placement differs from full-FT dropout:** `lora_dropout` applies to the input $x$ entering the adapter branch only (`dropout(x) @ A.T @ B.T`), leaving the frozen base path untouched. Setting `lora_dropout` high (above 0.1) on short runs or tiny datasets noisifies the low-rank gradient early without regularizing $W$.
- **Learning rate $\eta$ must be ~5–10x higher than full fine-tuning:** Because $B$ starts at zero and updates are confined to a small subspace with low effective curvature early on, full-FT rates (e.g., `1e-5`–`2e-5`) barely move adapters. Typical LoRA AdamW rates are `1e-4` to `3e-4` with warmup and cosine decay.
- **Weight decay on $A$ and $B$ interacts with $\alpha/r$ scaling:** In AdamW, decoupled decay shrinks $A$ and $B$ toward zero (shrinking $\Delta W$ toward the frozen base model $W$, acting like a prior toward pretraining), not toward zero weights overall. Aggressive decay combined with small $\alpha/r$ underfits domain shifts.
- **Matmul order matters for FLOPs and activations:** Computing `x @ (A.T @ B.T)` materializes a full `[d_in, d_out]` matrix every step, erasing LoRA's compute advantage. Always associate as `(x @ A.T) @ B.T` so intermediate activations have width $r$, not $d_{\mathrm{out}}$.

**See:** [SVD and Low-Rank Approximation](../00_math/linear_algebra.md#svd-and-low-rank-approximation) · [Rank, Span, and Null Space](../00_math/linear_algebra.md#rank-span-and-null-space) · [AdamW and Decoupled Weight Decay](../02_deep_learning/optimizers.md#adamw-and-decoupled-weight-decay) · [LoRA Rank, Target Modules, and Capacity](#lora-rank-target-modules-and-capacity) · [rsLoRA, LoRA+, DoRA, and AdaLoRA](#rslora-lora-dora-and-adalora) · **Learn more:** [LoRA Paper (arXiv:2106.09685)](https://arxiv.org/abs/2106.09685) · [HF PEFT LoRA Docs](https://huggingface.co/docs/peft/en/package_reference/lora)

### LoRA Rank, Target Modules, and Capacity

**What:** A LoRA adapter's parameter budget and expressivity are governed jointly by its rank $r$ and which linear layers it targets. Adapting only `q_proj` and `v_proj` minimizes memory, whereas targeting all attention and MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) captures far more knowledge capacity—often mattering more than raising $r$ on attention alone.

**Why/When:** Primary design choice when configuring LoRA for simple style/format tasks ($r=8$ to $16$) vs knowledge-heavy coding, math, or multilingual adaptation ($r=32$ to $64$, all-linear).

**Key eq:**

$$
P_{\mathrm{layer}} = r(d_{\mathrm{out}} + d_{\mathrm{in}}), \quad \text{ratio} = \frac{r(d_{\mathrm{out}} + d_{\mathrm{in}})}{d_{\mathrm{out}} d_{\mathrm{in}}}
$$

$$
\mathrm{rank}(\Delta W) = \mathrm{rank}\left(\frac{\alpha}{r} B A\right) \le r \le \min(d_{\mathrm{out}}, d_{\mathrm{in}})
$$

**Example:**

```python
d_model, d_kv, d_ff, L = 4096, 1024, 14336, 32
attn = [(d_model, d_model), (d_kv, d_model), (d_kv, d_model), (d_model, d_model)]
mlp = [(d_ff, d_model), (d_ff, d_model), (d_model, d_ff)]
for r in (8, 16, 64):
    qv = L * sum(r * (o + i) for o, i in (attn[0], attn[2]))
    at = L * sum(r * (o + i) for o, i in attn)
    al = L * sum(r * (o + i) for o, i in attn + mlp)
    print(f"r={r:2d}: qv={qv/1e6:.2f}M attn={at/1e6:.2f}M all={al/1e6:.2f}M")
# r= 8: qv=3.41M attn=6.82M all=20.97M | r=16: qv=6.82M attn=13.63M all=41.94M | r=64: qv=27.26M attn=54.53M all=167.77M
```

**Gotchas & Edge Cases:**

- **Attention-only LoRA underfits compared to all-linear at equal param budget:** On an 8B GQA+SwiGLU model, `r=64` on `q,v` alone uses 27.26M parameters—more than `r=8` on all 7 linear layers (20.97M)—yet leaves the MLP (~81% of block weights; `176.16M / 218.10M = 80.8%`) frozen. Prefer `target_modules="all-linear"` at modest $r$ over high-r `q,v`-only.
- **GQA shrinks `k_proj`/`v_proj` capacity automatically:** Because `d_kv` is often `4x`–`8x` smaller than `d_model` under GQA, adapting `k_proj` and `v_proj` adds far fewer parameters than `q_proj` or `o_proj`—verify exact shapes per module name when porting configs from MHA models.
- **Untied embeddings and `lm_head` are excluded by `"all-linear"`:** Adding new special tokens, chat delimiters, or a new language fails if `embed_tokens` and `lm_head` stay frozen, because LoRA cannot train rows for unseen token IDs. Pass them via `modules_to_save` (note: full weights are saved, exploding checkpoint size for huge vocabularies like 128k–256k).
- **Rank $r$ caps update expressivity per step, not across epochs:** Unlike full fine-tuning, a single weight matrix's final $\Delta W$ after convergence still has rank at most $r$ (unless you merge and re-attach a fresh adapter iteratively). If training loss plateaus well above full fine-tuning, raise $r$ or widen `target_modules`.
- **Huge rank ($r \ge 128$) loses the memory advantage:** When $r(d_{\mathrm{out}} + d_{\mathrm{in}})$ approaches $d_{\mathrm{out}} d_{\mathrm{in}}$ (for `d_kv=1024, d_model=4096`, `r=819` already equals full matrix size), LoRA adds adapter matmul overhead and stores more states than full fine-tuning; switch to full FT or distributed sharding.
- **Norm layers and biases are usually frozen (`bias="none"`):** Training RMSNorm/LayerNorm scales adds tiny parameter count and can destabilize checkpoints when switching adapters at serving time unless saved separately alongside `A, B`.
- **MoE routers and expert weights need explicit targeting:** Blindly applying `target_modules="all-linear"` may wrap the router gate (`gate`) or only some fused expert tensors depending on implementation (3D batched `nn.Parameter` experts are skipped by `nn.Linear`-based matchers). Inspect `model.print_trainable_parameters()` and printed module names before launching.
- **Non-exact naming differences break configs silently:** Architectures using fused `qkv_proj` or `gate_up_proj` skip configs listing `q_proj, k_proj, v_proj` without error or adapt fewer layers than expected; always assert the count of wrapped modules.

**See:** [MQA and GQA](../03_transformers/attention.md#mqa-and-gqa) · [Feed-Forward Networks and SwiGLU](../03_transformers/transformer_block.md#feed-forward-networks-and-swiglu) · [Parameter and FLOP Accounting](../03_transformers/transformer_block.md#parameter-and-flop-accounting) · [Special Tokens and Chat Templates](../03_transformers/tokenization.md#special-tokens-and-chat-templates) · [Sparse Mixture of Experts](../03_transformers/moe.md#sparse-mixture-of-experts) · [LoRA Formulation and Scaling](#lora-formulation-and-scaling) · **Learn more:** [LoRA Paper (arXiv:2106.09685)](https://arxiv.org/abs/2106.09685) · [HF PEFT LoRA Docs](https://huggingface.co/docs/peft/en/package_reference/lora)

### QLoRA and Quantized Fine-Tuning

**What:** QLoRA freezes the pretrained base model in 4-bit NormalFloat (NF4) quantized format, applies **double quantization** to compress the per-block scaling constants themselves, and backpropagates through the frozen quantized weights into BF16 LoRA adapters using **paged optimizers** to spill optimizer spikes to CPU RAM. This slashes 70B-model fine-tuning memory enough to fit on a single 48 GB GPU without changing the LoRA objective.

**Why/When:** Used whenever single- or few-GPU VRAM cannot hold BF16 base weights plus activations and adapters (e.g., tuning 32B–70B models on a 48 GB or 80 GB GPU). Compression-for-inference trade-offs live in [Quantization Fundamentals](compression.md#quantization-fundamentals) and [LLM Weight and Activation Quantization](compression.md#llm-weight-and-activation-quantization).

**Key eq:**

$$
\tilde{W} = \mathrm{dequant}_{\mathrm{NF4}}(W_q, c_k), \quad y = x \tilde{W}^{\top} + \frac{\alpha}{r}(x A^{\top}) B^{\top}
$$

$$
\text{bits/param}_{\mathrm{DQ}} = 4 + \frac{8}{64} + \frac{32}{64 \times 256} = 4.127 \quad (\text{vs } 4 + \frac{32}{64} = 4.5 \text{ without DQ})
$$

**Example:**

```python
import torch
torch.manual_seed(0)
b_no_dq, b_dq = 4 + 32 / 64, 4 + 8 / 64 + 32 / (64 * 256)
w = torch.randn(10000).clamp(-3.0, 3.0)
c = w.abs().max()
wn = w / c
nf4 = torch.tensor([-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
                    0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0])
q_nf4 = nf4[(wn.unsqueeze(1) - nf4).abs().argmin(dim=1)] * c
q_int4 = torch.round(wn * 7).clamp(-7, 7) / 7 * c
print("bits_no_dq:", round(b_no_dq, 4), "bits_dq:", round(b_dq, 4), "70B_GB:", round(70e9 * b_dq / 8 / 1e9, 2))  # 4.5, 4.127, 36.11
print("rmse_nf4:", round((w - q_nf4).pow(2).mean().sqrt().item(), 4), "rmse_int4:", round((w - q_int4).pow(2).mean().sqrt().item(), 4))  # 0.0977, 0.1224
```

**Gotchas & Edge Cases:**

- **NF4 assumes zero-mean Gaussian weights with blockwise absmax scaling:** Applying NF4 to skewed tensors or massive outlier channels without small block sizes (default `64`) wastes quantization bins. Notice NF4 includes an exact `0.0` level and is asymmetric (`-0.0911` vs `+0.0796`) because quantiles split positive and negative halves with 7 negative / 8 positive non-zero levels.
- **Dequantization overhead slows step time significantly vs BF16 LoRA:** Every forward and backward pass dequantizes NF4 blocks back into `bnb_4bit_compute_dtype` (BF16/FP16) on the fly before GEMM. When VRAM allows BF16 base weights (e.g., 8B model on an 80 GB GPU), standard BF16 LoRA is typically much faster per step.
- **Leaving `bnb_4bit_compute_dtype` at FP32 destroys speed and memory:** `bitsandbytes` historically defaulted compute dtype to `float32`, silently inflating GEMM time and intermediate tensors. Always set `bnb_4bit_compute_dtype=torch.bfloat16` on Ampere+ GPUs (or `float16` with `GradScaler` on older GPUs).
- **Double quantization saves ~0.37 bits/param, not half the memory:** DQ quantizes the FP32 absmax scales into 8-bit values with a second-level FP32 scale per 256 blocks (~3 GB saved on a 70B model). Do not expect DQ to change throughput or accuracy dramatically; keep it enabled when VRAM is tight.
- **Paged optimizers only prevent OOM spikes—PCIe thrashing kills throughput:** `paged_adamw_32bit` / `paged_adamw_8bit` allocates unified CUDA memory so optimizer states page to host RAM during long-sequence activation spikes. If steady-state VRAM exceeds GPU capacity, constant host-device paging drops step speed by an order of magnitude.
- **Merge rounding drift when merging into 4-bit vs FP16/BF16:** Calling `merge_and_unload()` directly on a bitsandbytes 4-bit model dequantizes, adds BF16 $\frac{\alpha}{r} B A$, and re-quantizes into NF4—making it lossy because small adapter updates get rounded away. Always reload the full-precision (BF16/FP16) base checkpoint, merge adapters in BF16/FP32, and *then* run PTQ (GPTQ/AWQ/FP8) if quantized serving is needed.
- **Full-FT vs QLoRA 70B memory math depends on optimizer precision:** BF16 weights (140 GB) + BF16 grads (140 GB) + FP32 AdamW moments `m, v` (560 GB) = **840 GB** (1,120 GB with FP32 master weights). QLoRA drops base weights to ~36 GB (4.127 bits/param) plus ~0.4–2 GB for adapters/moments, leaving room for activations on a single 48 GB GPU.
- **Mixed-precision casting mismatch on embeddings and norms:** For stability, QLoRA keeps LayerNorm/RMSNorm, embeddings, and `lm_head` in FP16/BF16/FP32 rather than 4-bit. Calling `prepare_model_for_kbit_training()` casts norms to FP32 and enables gradient checkpointing; skipping it causes silent NaNs or zero gradients when input embeddings lack `requires_grad`.

**See:** [Core ML Distributions](../00_math/probability_stats.md#core-ml-distributions) · [Gradient Clipping and Mixed Precision](../02_deep_learning/optimizers.md#gradient-clipping-and-mixed-precision) · [LoRA Formulation and Scaling](#lora-formulation-and-scaling) · [Adapter Serving and Merging](#adapter-serving-and-merging) · **Learn more:** [QLoRA Paper (arXiv:2305.14314)](https://arxiv.org/abs/2305.14314) · [bitsandbytes Documentation](https://huggingface.co/docs/bitsandbytes/main/en/index)

### rsLoRA, LoRA+, DoRA, and AdaLoRA

**What:** Four targeted fixes address standard LoRA's optimization flaws without changing its core deployment appeal. **rsLoRA** rescales updates by $\alpha/\sqrt{r}$ to stabilize high ranks; **LoRA+** assigns a higher learning rate $\eta_B = \rho \eta_A$ ($\rho \approx 16$) to $B$ than $A$; **DoRA** decouples column magnitudes from directions; and **AdaLoRA** reallocates rank dynamically across layers via SVD-style importance pruning.

**Why/When:** Turn on **rsLoRA** when sweeping or training $r \ge 64$, **LoRA+** for nearly free convergence speedup, **DoRA** when closing the reasoning gap to full fine-tuning at low rank, and **AdaLoRA** under a strict global parameter budget.

**Key eq:**

$$
\text{rsLoRA: } W' = W + \frac{\alpha}{\sqrt{r}} B A, \qquad \text{LoRA+: } \eta_B = \rho \eta_A \  (\rho \approx 16)
$$

$$
\text{DoRA (PyTorch } [d_{\mathrm{out}}, d_{\mathrm{in}}]\text{): } W' = m \odot \frac{W_0 + \frac{\alpha}{r} B A}{\Vert W_0 + \frac{\alpha}{r} B A \Vert_{\mathrm{row}}}, \qquad \text{AdaLoRA: } \Delta W = P \Lambda Q
$$

**Example:**

```python
import math, torch
alpha = 16
print("lora_scale:  ", [round(alpha / r, 4) for r in (4, 16, 64, 256)])  # [4.0, 1.0, 0.25, 0.0625]
print("rslora_scale:", [round(alpha / math.sqrt(r), 4) for r in (4, 16, 64, 256)])  # [8.0, 4.0, 2.0, 1.0]
torch.manual_seed(0)
W0 = torch.randn(4, 6)
m = W0.norm(dim=1, keepdim=True)
V = W0 + torch.randn(4, 6) * 0.2
W_dora = m * (V / V.norm(dim=1, keepdim=True))
err = (W_dora.norm(dim=1) - m.squeeze(1)).abs().max().item()
cos = torch.nn.functional.cosine_similarity(W0, W_dora, dim=1).mean().item()
print("dora_norm_err:", round(err, 6), "mean_cos:", round(cos, 4))  # 0.0, 0.9766
```

**Gotchas & Edge Cases:**

- **rsLoRA without lowering $\alpha$ multiplies updates by $\sqrt{r}$:** Switching `use_rslora=True` at $r=64$ with $\alpha=128$ jumps scaling from `2.0` to `16.0` (an 8x step-size spike that can diverge training!). Always re-scale `lora_alpha` or learning rate $\eta$ when toggling rsLoRA.
- **LoRA+ ratio $\rho$ is architecture- and task-dependent:** Setting $\eta_B = 16 \eta_A$ (while leaving $\eta_A$ lower than standard LoRA, e.g. `1e-4` for $A$ and `1.6e-3` for $B$) accelerates feature learning in wide layers, but raising $\eta_B$ directly from an already-hot LoRA LR (`3e-4 * 16 = 4.8e-3`) causes loss spikes early in training.
- **DoRA row vs column orientation mismatch:** The DoRA paper defines $W \in \mathbb{R}^{d \times k}$ with column-wise norm $\Vert \cdot \Vert_c$ matching $m \in \mathbb{R}^{1 \times k}$. In PyTorch `nn.Linear`, weights are stored transposed as `[out, in]` (`x @ W.T`), so each paper column corresponds to a **row** (`dim=1`) with learnable vector $m \in \mathbb{R}^{d_{\mathrm{out}} \times 1}$.
- **DoRA slows training and complicates unmerged serving:** Every forward pass computes row-wise norms of $W_0 + \frac{\alpha}{r} B A$ (materializing the full matrix!) and multiplies by $m$. Training runs a reported ~20–40% slower than LoRA with higher activation memory; at inference, merge `W_dora` into $W_0$ for zero overhead, because unmerged multi-tenant DoRA cannot stay purely low-rank without caching per-adapter norms.
- **Detaching the norm denominator in DoRA cuts memory:** Following the DoRA implementation trick, treating the denominator norm $\Vert V \Vert_c$ as detached (`.detach()`) avoids differentiating through the norm reduction and keeps memory closer to standard LoRA while preserving most of the directional decoupling benefit.
- **DoRA interacts badly with QLoRA dequantization cost:** Computing the norm of the merged base+adapter matrix requires dequantizing $W_0$ and holding the full BF16 matrix temporarily, inflating both memory and step latency relative to plain QLoRA.
- **AdaLoRA's orthogonal regularization adds a separate loss term:** $P$ and $Q$ must stay near-orthogonal ($\Vert P^{\top} P - I \Vert_F^2 + \Vert Q Q^{\top} - I \Vert_F^2$) or singular-value importance scores become meaningless. Forgetting the penalty, or forgetting to call `model.base_model.update_and_allocate(global_step)` after every `optimizer.step()`, turns AdaLoRA into an unpruned over-parameterized adapter (PEFT adds the orth penalty only when the loss is computed in `forward`).
- **AdaLoRA checkpoint ranks vary per layer:** After pruning, different layers end up with different effective ranks $r_l$, which breaks naive serving loaders that assume a uniform fixed rank tensor shape across all layers.

**See:** [Vectors and Norms](../00_math/linear_algebra.md#vectors-and-norms) · [Dot Product and Cosine Similarity](../00_math/linear_algebra.md#dot-product-and-cosine-similarity) · [SVD and Low-Rank Approximation](../00_math/linear_algebra.md#svd-and-low-rank-approximation) · [LoRA Formulation and Scaling](#lora-formulation-and-scaling) · [Adapter Serving and Merging](#adapter-serving-and-merging) · **Learn more:** [DoRA Paper (arXiv:2402.09353)](https://arxiv.org/abs/2402.09353) · [rsLoRA (arXiv:2312.03732)](https://arxiv.org/abs/2312.03732) · [HF PEFT LoRA Docs](https://huggingface.co/docs/peft/en/package_reference/lora)

### Prefix Tuning, Prompt Tuning, and IA3

**What:** Instead of adding low-rank weight deltas, **Prompt Tuning** prepends $l_p$ learnable continuous embeddings to the input layer; **Prefix Tuning** prepends virtual key/value pairs at *every* transformer layer; and **IA3** learns elementwise scaling vectors that amplify or inhibit inner activations of $K$, $V$, and the FFN intermediate layer. All three use far fewer trainable parameters than LoRA, trading expressivity for extreme storage efficiency.

**Why/When:** Useful for massive multi-task serving with thousands of tiny adapters (e.g., few-shot or classification tuning) or constrained memory regimes where even rank-8 LoRA adapters exceed storage budgets.

**Key eq:**

$$
\text{Prefix: } \mathrm{Attn}(Q, [P_K^{(l)}; K], [P_V^{(l)}; V]), \quad P_K^{(l)}, P_V^{(l)} \in \mathbb{R}^{l_p \times d_{kv}}
$$

$$
\text{IA3: } K' = l_k \odot K, \quad V' = l_v \odot V, \quad h_{\mathrm{ff}}' = l_{\mathrm{ff}} \odot \mathrm{act}(x W_{\mathrm{up}}^{\top})
$$

**Example:**

```python
import torch
L, d, d_kv, d_ff, lp = 32, 4096, 1024, 14336, 20
p_prompt, p_prefix, p_ia3 = lp * d, 2 * L * lp * d_kv, L * (2 * d_kv + d_ff)
p_lora = L * 8 * (2 * (d_kv + d) + (d + d_ff))
print("prompt:", p_prompt, "prefix:", p_prefix, "ia3:", p_ia3, "lora_r8:", p_lora)  # 81920, 1310720, 524288, 7340032
torch.manual_seed(0)
x, W, l = torch.randn(2, 8), torch.randn(4, 8), torch.randn(4)
y_act = (x @ W.T) * l
y_merged = x @ (l[:, None] * W).T
print("ia3_merge_max_err:", round((y_act - y_merged).abs().max().item(), 7))  # 5e-07
```

**Gotchas & Edge Cases:**

- **Prompt/Prefix Tuning consumes real context window and KV-cache slots:** Virtual tokens occupy $l_p$ positions out of the model's `max_position_embeddings` and persist in KV cache throughout generation. With sliding-window attention or RoPE context limits, long prefixes eat into usable sequence length and shift position indices for all real tokens.
- **Random init makes Prompt Tuning notoriously hard to optimize:** Initializing soft prompts from $\mathcal{N}(0, 1)$ destabilizes early attention. Initialize from actual vocabulary token embeddings matching the task description (PEFT `PromptTuningInit.TEXT`), and expect much higher learning rates (`1e-3` to `3e-2`) than LoRA.
- **Prefix Tuning requires an MLP reparameterization during training:** Optimizing raw $P_K^{(l)}, P_V^{(l)}$ directly is unstable and sensitive to learning rate. Reparameterize via a small shared bottleneck MLP during training, then discard the MLP and save only the projected prefix KV tensors at inference.
- **Soft-prompt adapters cannot be merged into weights:** Unlike LoRA and IA3, Prompt Tuning and Prefix Tuning always incur extra attention work over the $l_p$ virtual tokens at inference—never zero latency overhead.
- **IA3 initialization must be ones, not zeros:** Zeroing $l_k, l_v, l_{\mathrm{ff}}$ wipes out all keys, values, and FFN activations at step 0, collapsing outputs and gradients. Initialize every IA3 vector to `1.0` so the initial network matches the pretrained model identically.
- **IA3 merges cleanly only into linear projections with no intervening nonlinearity:** Rescaling $K$ and $V$ folds into `k_proj` and `v_proj` (`l[:, None] * W` for `[out, in]`), and rescaling `down_proj`'s *input* folds into `down_proj`'s columns (`W * l[None, :]`), NOT into `up_proj` across a nonlinear activation like SiLU/GELU.
- **IA3 fails on tasks needing heavy knowledge injection or formatting shifts:** With only one scalar per channel, IA3 modulates existing features rather than adding new directions; when fine-tuning complex reasoning, tool-call syntax, or new domain facts, it plateaus well below LoRA.
- **Batched multi-tenant serving breaks naive Prompt Tuning:** Different prompts in a batch with different `lp` lengths require masked padding or custom kernels; IA3's elementwise multiplies vectorize more cleanly across heterogeneous requests than variable-length virtual prefixes.

**See:** [Scaled Dot-Product Attention](../03_transformers/attention.md#scaled-dot-product-attention) · [Causal and Padding Masks](../03_transformers/attention.md#causal-and-padding-masks) · [MQA and GQA](../03_transformers/attention.md#mqa-and-gqa) · [Feed-Forward Networks and SwiGLU](../03_transformers/transformer_block.md#feed-forward-networks-and-swiglu) · [LoRA Formulation and Scaling](#lora-formulation-and-scaling) · **Learn more:** [Prefix-Tuning Paper (arXiv:2101.00190)](https://arxiv.org/abs/2101.00190) · [HF PEFT Prompt Tuning Docs](https://huggingface.co/docs/peft/en/package_reference/prompt_tuning) · [HF PEFT IA3 Docs](https://huggingface.co/docs/peft/en/package_reference/ia3)

### Adapter Serving and Merging

**What:** A single trained LoRA adapter merges linearly into $W$ for zero-overhead inference ($W_{\mathrm{merged}} = W + \frac{\alpha}{r} B A$). Serving hundreds or thousands of customer adapters simultaneously keeps $W$ frozen and shared while evaluating each request's low-rank delta $\Delta Y_i = \frac{\alpha_i}{r_i}(x_i A_i^{\top}) B_i^{\top}$ dynamically via batched multi-LoRA kernels (e.g., Punica/S-LoRA style).

**Why/When:** Merging is optimal for single-model deployment and latency-critical serving; unmerged dynamic serving is optimal for SaaS platforms hosting many per-tenant or per-task adapters on one GPU pool.

**Key eq:**

$$
\text{Single merge: } W_{\mathrm{merged}} = W + \frac{\alpha}{r} B A \qquad \text{Multi-adapter linear mix: } W_{\mathrm{mix}} = W + \sum_{j} w_j \frac{\alpha_j}{r_j} B_j A_j
$$

$$
\text{Naive factor averaging fails: } \Bigl(\sum_j w_j B_j\Bigr)\Bigl(\sum_j w_j A_j\Bigr) \neq \sum_j w_j (B_j A_j)
$$

**Example:**

```python
import torch
torch.manual_seed(0)
W = torch.randn(16, 16)
A1, B1 = torch.randn(2, 16) * 0.1, torch.randn(16, 2) * 0.1
A2, B2 = torch.randn(2, 16) * 0.1, torch.randn(16, 2) * 0.1
exact = 0.5 * (B1 @ A1) + 0.5 * (B2 @ A2)
naive = (0.5 * B1 + 0.5 * B2) @ (0.5 * A1 + 0.5 * A2)
W16, dW_tiny, dW_big = W.half(), (1e-3 * (B1 @ A1)).half(), (0.5 * (B1 @ A1)).half()
lost = ((W16 + dW_tiny) == W16).float().mean().item()
rt_err = (((W16 + dW_big) - dW_big) - W16).abs().max().item()
print("mix_vs_avg_fro:", round((exact - naive).norm().item(), 4))  # 0.1089
print("fp16_swallowed_frac:", round(lost, 4), "fp16_unmerge_err:", round(rt_err, 6))  # 0.9922, 0.000977
```

**Gotchas & Edge Cases:**

- **Averaging $A$ and $B$ separately introduces spurious cross-terms:** Because matrix multiplication is bilinear, $(0.5 B_1 + 0.5 B_2)(0.5 A_1 + 0.5 A_2)$ mixes $B_1 A_2$ and $B_2 A_1$ across unrelated adapter bases (which are only defined up to invertible $r \times r$ transforms!). Combine adapters in full $\Delta W$ space via concatenation (`cat` along rank) or weighted sum of $B_j A_j$ (or TIES/DARE merging).
- **Small adapter updates are silently swallowed in BF16/FP16 merges:** At weight magnitude 1, FP16 spacing is $2^{-10} \approx 9.77 \times 10^{-4}$ and BF16 spacing is $2^{-7} = 0.0078125$. Always cast $W$, $B$, and $A$ to FP32 during `merge_and_unload()`, add $\frac{\alpha}{r} B A$, and cast the merged result back once.
- **Repeated merge/unmerge cycles permanently corrupt base weights:** Adding $\Delta W_1$ to BF16/FP16 $W$, serving, then subtracting $\Delta W_1$ and adding $\Delta W_2$ accumulates irreversible rounding drift. Keep an immutable copy of the base weight $W$ or use dynamic unmerged serving when swapping adapters frequently.
- **Merged vs unmerged inference produces slightly different logits:** Unmerged computation evaluates `x @ W.T + (x @ A.T) @ B.T` with separate GEMMs and rounding boundaries; merged evaluates `x @ W_merged.T`. Expect tiny numerical diffs that occasionally flip argmax tokens on near-tie logits—run evals in the exact mode you deploy.
- **Multi-LoRA serving requires matching target modules and memory budgeting:** Dynamic batching servers (`vLLM`, `SGLang`, Punica-style kernels) must reserve GPU/CPU adapter-cache slots for active LoRA weights (`max_loras`, `max_lora_rank`), which reduces KV-cache headroom. Heterogeneous ranks waste padding unless segmented kernels pack them cleanly.
- **Adapters are tied to the exact base checkpoint and chat template:** Applying a LoRA trained on `Base` to an `Instruct` model (or a different minor release with shifted embeddings) degrades quality unpredictably. Pin base-model SHA hashes, tokenizer revision, and `modules_to_save` entries alongside every adapter artifact.
- **Merging into FP8/INT4 requires re-quantizing *after* FP32/BF16 merge:** Quantized base weights cannot accurately absorb arbitrary low-rank deltas in place. Re-quantizing after merging can still perturb small adapter updates unless calibration data reflects the adapted domain rather than generic pretraining text.
- **Zero-latency claims apply only to static merges, not dynamic routing:** In multi-tenant serving, per-token adapter lookups and segmented shrink/expand GEMMs (`SGMV`/`BGMV`) add small decode latency overhead that grows with the number of distinct active adapters inside a batch.

**See:** [Matrix Multiplication and Transpose](../00_math/linear_algebra.md#matrix-multiplication-and-transpose) · [LoRA Formulation and Scaling](#lora-formulation-and-scaling) · [QLoRA and Quantized Fine-Tuning](#qlora-and-quantized-fine-tuning) · [rsLoRA, LoRA+, DoRA, and AdaLoRA](#rslora-lora-dora-and-adalora) · **Learn more:** [LoRA Paper (arXiv:2106.09685)](https://arxiv.org/abs/2106.09685) · [HF PEFT LoRA Docs](https://huggingface.co/docs/peft/en/package_reference/lora)
