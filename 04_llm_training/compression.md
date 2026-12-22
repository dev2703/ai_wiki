# Model Compression
> Scope: quantization fundamentals, LLM weight/activation quantization, pruning, knowledge distillation (canonical home), low-rank/SVD compression, and compression evaluation · **Related:** [README.md](README.md) · [peft.md](peft.md) · [sft.md](sft.md) · [speculative_decoding.md](../05_llm_systems/speculative_decoding.md) · [linear_algebra.md](../00_math/linear_algebra.md) · [information_theory.md](../00_math/information_theory.md) · **Source:** HG Part I + broader LLM

### Quantization Fundamentals

**What:** Quantization maps real values $x$ to a small integer grid $q$ using a scale $s$ and an integer zero-point $z$, then dequantizes as $\hat{x}=s(q-z)$. Symmetric schemes fix $z=0$ and center the grid on zero; asymmetric schemes shift it to cover a skewed range. Any in-range value has rounding error at most $s/2$.

**Why/When:** Every INT8, INT4 and FP8 deployment starts from this affine map: weight-only LLM serving, KV-cache compression, QLoRA base weights. Granularity (per-tensor, per-channel, per-group) decides how far one outlier damages its neighbours.

**Key eq:**

$$q = \mathrm{clamp}\left(\mathrm{round}(x/s) + z,\ q_{\min},\ q_{\max}\right), \qquad \hat{x} = s\,(q - z)$$

$$s_{\mathrm{sym}} = \frac{\max\lvert x\rvert}{q_{\max}},\ z=0 \qquad s_{\mathrm{asym}} = \frac{x_{\max}-x_{\min}}{q_{\max}-q_{\min}},\ z = q_{\min} - \mathrm{round}(x_{\min}/s)$$

**Example:**

```python
import torch
x = torch.tensor([-0.9, -0.1, 0.0, 0.3, 2.5])
s = x.abs().max() / 127                       # symmetric INT8: z = 0
q = torch.clamp(torch.round(x / s), -127, 127) + 0.0
print(q.tolist(), [round(v, 4) for v in (q * s).tolist()])  # [-46.0, -5.0, 0.0, 15.0, 127.0] [-0.9055, -0.0984, 0.0, 0.2953, 2.5]
s2 = (x.max() - x.min()) / 255                # asymmetric UINT8
z = torch.round(-x.min() / s2)                # zero-point
q2 = torch.clamp(torch.round(x / s2) + z, 0, 255) + 0.0
print(z.item(), q2.tolist(), [round(v, 4) for v in ((q2 - z) * s2).tolist()])  # 68.0 [0.0, 60.0, 68.0, 90.0, 255.0] [-0.9067, -0.1067, 0.0, 0.2933, 2.4933]
print(round(s.item(), 4), round(s2.item(), 4))  # 0.0197 0.0133
```

**Gotchas & Edge Cases:**

- **Signed range `[-128, 127]` vs `[-127, 127]`:** Symmetric INT8 conventionally uses the restricted range $[-127, 127]$ so `-q` is always representable and $s=\max\lvert x\rvert/127$. Dividing by 128 instead sends $+2.5$ to $+128$ (verified: `+2.5 -> 128.0`), which overflows INT8 unless clamped to 127, creating a one-sided clipping error.
- **Zero must be exactly representable:** The zero-point is an integer so real $0$ maps to a grid point (padding, ReLU zeros, masked positions). If the range excludes zero, for example $x\in[2,5]$, the formula gives $z=-170$, outside $[0,255]$; extend the range to include $0$ first (then $s=5/255=0.0196$).
- **Round-half-to-even:** `torch.round([0.5, 1.5, 2.5])` returns `[0., 2., 2.]`, whereas C `roundf` and some ONNX/CUDA kernels round half away from zero. Simulated (fake-quant) and deployed kernels can then disagree by one level on exact ties.
- **One outlier steals the grid:** Per-tensor INT8 with a single activation of magnitude 40 gives $s=40/127=0.315$, so every value below $0.157$ rounds to 0. Fix with per-channel or per-group scales, or by moving the outlier elsewhere (see the next card).
- **Granularity must be factorable out of the GEMM:** Weights take one scale per output channel and activations one per tensor or token, because those scales factor out of the reduction sum. A per-input-channel scale does not, which is why SmoothQuant rescales explicitly instead.
- **Static vs dynamic activation scales:** Static scales calibrated with min/max clip any batch with a larger outlier; dynamic per-token scales need an extra reduction per layer. Percentile or MSE observers beat raw min/max when activations are heavy-tailed.
- **FP8 casts do not saturate:** E4M3 has max $448$ and no inf; E5M2 has max $57344$ and an inf. In torch, `torch.float8_e4m3fn` turns $480$ and $500$ into `nan` ($460\to448$), and E5M2 turns $70000$ into `inf`. Clamp to $\pm448$ (or $\pm57344$) after dividing by a per-tensor or per-block scale; E4M3 suits forward tensors, E5M2 gradients.
- **Zero or tiny group scale:** An all-zero group gives $s=0$ and `0/0 = nan`. Clamp $s\ge\epsilon_{\mathrm{scale}}$, and store scales in FP16/BF16 only if they cannot underflow.
- **`reduce_range` mismatch:** PyTorch observers can use a 7-bit activation range on older x86 (`fbgemm`) kernels to avoid `u8 x s8` saturation. Calibrating with it and deploying without it (or vice versa) shifts every scale by 2x.

**See:** [Gradient Clipping and Mixed Precision](../02_deep_learning/optimizers.md#gradient-clipping-and-mixed-precision) · [Floating-Point Formats](../STYLE.md#floating-point-formats) · [Tensor Cores and Low-Precision MMA](../05_llm_systems/gpu_fundamentals.md#tensor-cores-and-low-precision-mma) · [QLoRA and Quantized Fine-Tuning](peft.md#qlora-and-quantized-fine-tuning) · [LLM Weight and Activation Quantization](#llm-weight-and-activation-quantization) · **Learn more:** [PyTorch Quantization](https://docs.pytorch.org/docs/stable/quantization.html) · [HF Quantization Overview](https://huggingface.co/docs/transformers/en/quantization/overview)

### LLM Weight and Activation Quantization

**What:** LLM quantization splits into weight-only (W4A16: GPTQ, AWQ, NF4) and weight-plus-activation (W8A8: SmoothQuant, FP8). GPTQ minimizes the layer output error $\Vert WX-\hat{W}X\Vert_F^2$ column by column with Hessian updates; AWQ scales salient input channels before rounding; SmoothQuant moves activation outliers into the weights through an exact per-channel rescale.

**Why/When:** W4A16 cuts decode weight traffic about 4x versus BF16 on memory-bound serving. W8A8 or FP8 is needed when compute-bound prefill and large batches must run on low-precision Tensor Cores. HG Part I notes AWQ protects only the 0.1-1% of channels with large activations.

**Key eq:**

$$\hat{W} = \arg\min_{\hat{W}\in\mathrm{grid}} \Vert WX - \hat{W}X\Vert_F^2, \qquad H = 2XX^\top$$

$$Y = XW = \left(X\,\mathrm{diag}(d)^{-1}\right)\left(\mathrm{diag}(d)\,W\right), \qquad d_j = \frac{\max\lvert X_j\rvert^{\alpha_{\mathrm{SQ}}}}{\max\lvert W_j\rvert^{1-\alpha_{\mathrm{SQ}}}}$$

**Example:**

```python
import torch
w = torch.tensor([0.10, -0.20, 0.15, -0.05, 3.0, -2.5, 2.8, -3.1])
def int4(v): return torch.round(v / (v.abs().max() / 7)).clamp(-7, 7) * (v.abs().max() / 7)
tq, gq = int4(w), torch.cat([int4(g) for g in w.view(2, 4)])   # per-tensor vs groups of 4
print([round(v, 3) + 0.0 for v in tq.tolist()], [round(((w - q) ** 2).mean().item(), 4) for q in (tq, gq)])  # [0.0, 0.0, 0.0, 0.0, 3.1, -2.657, 2.657, -3.1] [0.0163, 0.0069]
X = torch.tensor([[1.0, 40.0], [2.0, -30.0]]); W = torch.tensor([[0.5, 0.1], [-0.4, 0.2]])
d = X.abs().amax(0) ** 0.5 / W.abs().amax(1) ** 0.5   # alpha_SQ = 0.5; X [tokens, in], W [in, out]
print(X.abs().amax(0).tolist(), [round(v, 4) for v in (X / d).abs().amax(0).tolist()])  # [2.0, 40.0] [1.0, 4.0]
print(torch.allclose(X @ W, (X / d) @ (W * d[:, None]), atol=1e-5))  # True
```

**Gotchas & Edge Cases:**

- **Per-tensor INT4 erases small weights:** In the example one outlier group sets the scale, so all four small weights quantize to exactly `0.0` (MSE $0.0163$); groups of 4 cut the MSE to $0.0069$. Real GPTQ/AWQ checkpoints use groups of 64-128 along the input dimension.
- **Group metadata is not free:** A group of $n_{\mathrm{grp}}=128$ with one FP16 scale costs $4+16/128=4.125$ bits per weight; $n_{\mathrm{grp}}=32$ costs $4.5$. Adding a 4-bit zero-point per group gives $4.15625$ at $n_{\mathrm{grp}}=128$. Quote effective bits, not nominal bits.
- **SmoothQuant $\alpha_{\mathrm{SQ}}$ trades difficulty:** At $\alpha_{\mathrm{SQ}}=0.5$ the per-channel max of $X$ and $W$ equalize (channel 1 above: both $4.0$ after smoothing); a larger $\alpha_{\mathrm{SQ}}$ pushes more range into the weights and can make those the new bottleneck. The product $XW$ is unchanged because the rescale is exact.
- **Smoothing must fold into a preceding op:** The division by $d$ is absorbed into the previous norm scale $g$ ([RMSNorm](../02_deep_learning/regularization_norm.md#rmsnorm)) or linear layer. Inputs fed by a residual add or a SwiGLU product need an explicit rescale op, which can erase the speedup.
- **Calibration set shift:** GPTQ builds its Hessian $H$ from a calibration sample (the paper uses 128 random 2048-token segments of C4). Calibrating on English web text and serving code or other languages overfits the Hessian; use domain-matched calibration data and keep it disjoint from evaluation.
- **Emergent outlier features:** Hidden dimensions with magnitude $\ge 6$ appear in a few channels once models pass roughly 6.7B parameters, and naive per-tensor W8A8 collapses there. LLM.int8() keeps those columns in FP16 (mixed-precision decomposition); SmoothQuant smooths them instead.
- **GPTQ act-order vs group size:** Quantizing columns in descending Hessian-diagonal order (`desc_act`) improves accuracy but scrambles group membership, so kernels need a group-index gather and can run slower. Pick the one your serving kernel supports.
- **W4A16 does not speed up prefill:** Weights are dequantized to BF16 and multiplied on BF16 Tensor Cores, so the gain is bandwidth only. Once tokens per pass exceed the roofline ridge (large batch or long prefill), W4A16 is no faster than BF16.
- **Simulated vs deployed numerics:** Evaluating dequantized weights ("fake quant") hides kernel effects such as FP16 accumulation overflow. Run the final accuracy checks through the real serving kernel.

**See:** [Quantization Fundamentals](#quantization-fundamentals) · [RMSNorm](../02_deep_learning/regularization_norm.md#rmsnorm) · [Parameter and FLOP Accounting](../03_transformers/transformer_block.md#parameter-and-flop-accounting) · [Arithmetic Intensity and Roofline Model](../05_llm_systems/gpu_fundamentals.md#arithmetic-intensity-and-roofline-model) · [Prefill vs Decode Compute Characteristics](../05_llm_systems/inference_serving.md#prefill-vs-decode-compute-characteristics) · [QLoRA and Quantized Fine-Tuning](peft.md#qlora-and-quantized-fine-tuning) · **Learn more:** [GPTQ](https://arxiv.org/abs/2210.17323) · [AWQ](https://arxiv.org/abs/2306.00978) · [HF Quantization Overview](https://huggingface.co/docs/transformers/en/quantization/overview)

### Structured and Unstructured Pruning

**What:** Pruning removes parameters judged unimportant. Unstructured pruning zeros individual weights and needs sparse kernels; 2:4 semi-structured pruning keeps 2 of every 4 contiguous weights for NVIDIA sparse Tensor Cores; structured pruning deletes whole heads, neurons or layers so dense kernels shrink directly. Magnitude scores $\lvert w\rvert$, Wanda scores $\lvert w\rvert\cdot\Vert x\Vert_2$, SparseGPT updates survivors with inverse-Hessian corrections.

**Why/When:** Reduces memory and FLOPs on over-parameterized LLMs; one-shot methods (SparseGPT, Wanda) hold quality near 50-60% unstructured sparsity without retraining, per HG Part I. Structured pruning plus distillation produces smaller dense models.

**Key eq:**

$$S_{ij} = \lvert W_{ij}\rvert \cdot \Vert X_j\Vert_2, \qquad \text{keep the top-}k\text{ scores within each output row } i$$

$$\mathrm{sparsity} = 1 - \frac{\mathrm{nnz}(W)}{\mathrm{numel}(W)}, \qquad \text{2:4 pattern: exactly } \tfrac{1}{2}$$

**Example:**

```python
import torch
w = torch.tensor([0.9, -0.1, 0.4, -0.7, 0.2, 0.05, -0.6, 0.3])
xn = torch.tensor([0.1, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])    # input-channel L2 norms
def keep(score, k=4): return (score >= score.topk(k).values[-1]).int().tolist()
print("mag  ", keep(w.abs()))    # mag   [1, 0, 1, 1, 0, 0, 1, 0]
print("wanda", keep(w.abs() * xn))    # wanda [0, 1, 1, 1, 0, 0, 1, 0]
m24 = torch.cat([(g.abs() >= g.abs().topk(2).values[-1]).int() for g in w.view(2, 4)])
print("2:4  ", m24.tolist())    # 2:4   [1, 0, 0, 1, 0, 0, 1, 1]
```

**Gotchas & Edge Cases:**

- **Unstructured sparsity is not a speedup:** Dense GEMM kernels multiply zeros anyway. Real gains need sparse formats or hardware; A100/H100 natively accelerate only the 2:4 pattern (up to 2x math, usually less end to end per HG Part I).
- **2:4 is a layout, not just a ratio:** The 2-of-4 groups run along the reduction (input) dimension, and the compressed matrix keeps 2 values plus 2-bit indices per group. For FP16 that is $36/64=0.5625$ of dense size, not 0.5.
- **Wanda ranks within each output row:** In the example the weight $0.9$ (input norm $0.1$, score $0.09$) is dropped and $-0.1$ (input norm $5$, score $0.5$) is kept, differing from magnitude pruning. A single global magnitude threshold instead collapses layers whose weights are small in scale.
- **Calibration vs update:** Wanda needs only activation norms from a small calibration set and no weight update; SparseGPT also updates surviving weights (OBS-style), costs more, and holds up better above 50% sparsity.
- **Perplexity hides pruning damage:** 50% unstructured pruning can keep WikiText perplexity close while hurting reasoning, long-context retrieval and instruction following; evaluate as in [Compression Evaluation and Failure Modes](#compression-evaluation-and-failure-modes).
- **Structured pruning needs recovery training:** Removing heads, FFN neurons or layers without retraining collapses quality. Recipes such as Sheared-LLaMA and Minitron follow pruning with continued pretraining or distillation (see [Knowledge Distillation](#knowledge-distillation)).
- **Shape constraints:** Prune KV heads together with their query group under GQA, and keep head dimension and FFN widths multiples of 64/128 and divisible by the tensor-parallel degree. Odd shapes fall back to slow or padded kernels.
- **Masks do not survive naive fine-tuning:** Dense fine-tuning refills the pruned zeros. Reapply the mask each step or use LoRA on the frozen sparse base; merging a dense LoRA delta destroys the 2:4 pattern.
- **Combined with quantization:** Pruning 50% on top of 4-bit weights roughly halves size again, minus index storage (HG Part I); mixed with the sparsity metadata this makes the real compression ratio smaller than the headline one.

**See:** [Lasso and Elastic Net](../01_classic_ml/linear_models.md#lasso-and-elastic-net) · [MQA and GQA](../03_transformers/attention.md#mqa-and-gqa) · [Feed-Forward Networks and SwiGLU](../03_transformers/transformer_block.md#feed-forward-networks-and-swiglu) · [Sparse Mixture of Experts](../03_transformers/moe.md#sparse-mixture-of-experts) · [Adapter Serving and Merging](peft.md#adapter-serving-and-merging) · [Knowledge Distillation](#knowledge-distillation) · **Learn more:** [Pruning (Wikipedia)](https://en.wikipedia.org/wiki/Pruning_(artificial_neural_network))

### Knowledge Distillation

**What:** Knowledge distillation trains a small student to match a teacher's temperature-softened output distribution, which carries inter-class similarity ("dark knowledge") that one-hot labels lack. The loss mixes a soft-target KL scaled by $T^2$ with hard-label cross-entropy. Logit-level KD needs a shared vocabulary; sequence-level KD instead fine-tunes on teacher generations.

**Why/When:** Compresses a teacher into a deployable model (Llama 3.2 1B/3B were trained with Llama 3.1 8B/70B logits as token-level targets, per HG Part I) and underlies reasoning-trace and synthetic-data distillation. Also trains speculative-decoding drafters.

**Key eq:**

$$p_i = \frac{e^{z^{\mathrm{t}}_i/T}}{\sum_j e^{z^{\mathrm{t}}_j/T}}, \qquad q_i = \frac{e^{z^{\mathrm{s}}_i/T}}{\sum_j e^{z^{\mathrm{s}}_j/T}}$$

$$\mathcal{L} = \alpha_{\mathrm{KD}}\, T^2 D_{\mathrm{KL}}(p \Vert q) + (1-\alpha_{\mathrm{KD}})\,\mathrm{CE}(y, q_{T=1}), \qquad \frac{\partial D_{\mathrm{KL}}(p\Vert q)}{\partial z^{\mathrm{s}}_i} = \frac{1}{T}(q_i - p_i)$$

**Example:**

```python
import torch, torch.nn.functional as F
t = torch.tensor([[4.0, 1.0, 0.5, -1.0]])      # teacher logits
def grad_norm(T, scale):
    s = torch.tensor([[1.0, 2.0, 0.0, 0.5]], requires_grad=True)
    kl = F.kl_div(F.log_softmax(s / T, -1), F.softmax(t / T, -1), reduction="batchmean")
    (kl * T**2 if scale else kl).backward()
    return round(s.grad.norm().item(), 4)
print(grad_norm(1, 0), grad_norm(4, 0), grad_norm(4, 1))  # 0.8957 0.0626 1.0019
s = torch.tensor([[1.0, 2.0, 0.0, 0.5]]); lq, p = F.log_softmax(s, -1), F.softmax(t, -1)
print(round(F.kl_div(lq, p, reduction="batchmean").item(), 4), round(F.kl_div(lq, p).item(), 4))  # 1.1822 0.2956
```

**Gotchas & Edge Cases:**

- **Missing $T^2$ lets hard labels dominate:** The gradient is $(q_i-p_i)/T$ and $q-p$ itself shrinks roughly as $1/T$ for near zero-mean logits, so the soft term falls about $1/T^2$. In the example the gradient norm drops from $0.8957$ ($T=1$) to $0.0626$ ($T=4$), a ratio of 14.3, approaching $T^2=16$ only as $T\to\infty$; multiplying by $T^2$ restores $1.0019$ so $T$ and $\alpha_{\mathrm{KD}}$ can be tuned independently.
- **`F.kl_div` argument order:** `F.kl_div(input, target)` computes $D_{\mathrm{KL}}(\text{target}\Vert\text{input})$ with `input` as **log**-probabilities, so student `log_softmax` goes first and teacher probabilities second. Swapping them, or passing raw logits, returns a wrong number without raising an error; use `log_target=True` if the teacher supplies log-probs.
- **Default `reduction='mean'` divides by $B\cdot V$ (torch 2.10; a switch to `batchmean` behaviour is announced for the next major release):** In the example it gives $0.2956=1.1822/4$ (V = 4); at $V=128{,}000$ the KD term would shrink 128,000x relative to the CE term. Use `reduction='batchmean'`, then average over valid (non-padding) tokens.
- **Forward vs reverse KL:** Standard KD minimizes forward $D_{\mathrm{KL}}(p\Vert q)$, which is mass-covering and can push a small student to spread probability over implausible tokens. Reverse KL $D_{\mathrm{KL}}(q\Vert p)$ (MiniLLM) is mode-seeking but needs student samples and a policy-gradient-style estimator; GKD uses a generalized JSD with on-policy student outputs.
- **Tokenizer or vocab mismatch:** Logit-level KD needs identical token ids, including padded vocabulary size; slice teacher logits to the real vocab if one model pads rows. With different tokenizers use sequence-level KD or a cross-tokenizer loss (for example Universal Logit Distillation).
- **Sequence-level vs logit-level:** Sequence-level KD is SFT on teacher generations (greedy, beam or sampled), the only option for black-box APIs without logits; it loses dark knowledge and can amplify teacher hallucinations. Training on teacher prefixes also creates exposure bias, which on-policy distillation reduces.
- **Logit storage explodes:** Full-vocab logits at $V=128{,}000$ in 2 bytes cost $256{,}000$ bytes per token, about $256$ TB for $10^9$ tokens. Store top-$k$ and renormalize (biasing the tail) or run the teacher online at roughly 2x compute.
- **Temperature applies only in training:** Apply the same $T$ to teacher and student, serve the student at $T=1$, and keep the teacher in `eval()` under `no_grad`. Compute softmax and KL in FP32 even if logits are BF16; KL is invariant to adding a constant to all logits.
- **Capacity gap and inherited errors:** A teacher far larger than the student (HG Part I: students near a tenth of teacher size lose more per compression step) can distill worse than a mid-size one, and teacher miscalibration or bias transfers. Mixing in hard labels via $\alpha_{\mathrm{KD}}$ (typically $0.5$-$0.9$ with $T$ in $[2,20]$ for classification) anchors the student; LLM token-level KD often uses $T=1$.

**See:** [KL Divergence](../00_math/information_theory.md#kl-divergence) · [Cross-Entropy](../00_math/information_theory.md#cross-entropy) · [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · [Label Smoothing and Mixup](../02_deep_learning/regularization_norm.md#label-smoothing-and-mixup) · [Tokenization Failure Modes](../03_transformers/tokenization.md#tokenization-failure-modes) · [Language Modeling Head](../03_transformers/prediction_heads.md#language-modeling-head) · [SFT Objective and Completion-Only Masking](sft.md#sft-objective-and-completion-only-masking) · [Draft Models, Medusa, EAGLE, and MTP](../05_llm_systems/speculative_decoding.md#draft-models-medusa-eagle-and-mtp) · [Rejection Sampling Fine-Tuning and STaR](../07_rl_for_llms/synthetic_data.md#rejection-sampling-fine-tuning-and-star) · [Reasoning-Trace Distillation and On-Policy Self-Distillation](../08_reasoning/reasoning_models.md#reasoning-trace-distillation-and-on-policy-self-distillation) · **Learn more:** [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) · [Knowledge Distillation (Wikipedia)](https://en.wikipedia.org/wiki/Knowledge_distillation)

### Low-Rank Factorization and SVD Compression

**What:** Low-rank factorization replaces $W\in\mathbb{R}^{m\times n}$ by $AB$ with $A\in\mathbb{R}^{m\times r}$ and $B\in\mathbb{R}^{r\times n}$, cutting parameters from $mn$ to $r(m+n)$. Truncated SVD is the Frobenius-optimal choice (Eckart-Young), but it ignores input activations, so activation-aware variants whiten with $XX^\top$ statistics before truncating.

**Why/When:** Compresses attention and FFN projections, embeddings and KV projections (the architecture-level version is MLA). Used as a post-training compressor, as a LoRA-style initialization for quantization residuals, and as a cheap structured alternative to pruning.

**Key eq:**

$$W \approx U_r\Sigma_r V_r^\top = AB, \qquad \Vert W - AB\Vert_F = \sqrt{\textstyle\sum_{i\gt r}\sigma_i^2}$$

$$r(m+n) \lt mn \iff r \lt \frac{mn}{m+n}$$

**Example:**

```python
import torch
torch.manual_seed(0)
W = torch.randn(64, 8) @ torch.randn(8, 64) + 0.05 * torch.randn(64, 64)
U, S, Vh = torch.linalg.svd(W)
r = 8
A, B = U[:, :r] * S[:r], Vh[:r]               # W ~ A @ B: A [64, r], B [r, 64]
err = torch.linalg.norm(W - A @ B)
print(A.numel() + B.numel(), W.numel())       # 1024 4096
print(round(err.item(), 4), round(S[r:].pow(2).sum().sqrt().item(), 4))  # 2.7665 2.7665
print(round((err / torch.linalg.norm(W)).item(), 4))  # 0.0145
x = torch.randn(3, 64)
print(tuple((x @ B.T @ A.T).shape))           # (3, 64)
```

**Gotchas & Edge Cases:**

- **Break-even rank:** Factorization only saves parameters when $r\lt mn/(m+n)$: $r\lt2048$ for a $4096\times4096$ matrix and $r\lt2985.2$ for a $4096\times11008$ FFN matrix. Real savings need $r$ far below that.
- **Pretrained spectra are flat:** The demo matrix is rank 8 plus noise, which is why $r=8$ gives a relative error of $0.0145$. Trained LLM weights are close to full rank, so plain SVD at useful ranks raises perplexity quickly; do not extrapolate demo errors.
- **Frobenius-optimal is not output-optimal:** Eckart-Young minimizes $\Vert W-AB\Vert_F$, not $\Vert WX-ABX\Vert_F$. Activation-aware methods (ASVD, SVD-LLM) rescale or whiten by activation statistics, for example a Cholesky factor of $XX^\top$, before truncating.
- **Thin matmuls underuse the GPU:** Two skinny GEMMs double kernel launches and, at small $r$, underutilize Tensor Cores. Memory-bound decode speedup tracks the parameter ratio only when kernels are efficient; always benchmark.
- **Decompose in FP32 or FP64:** `torch.linalg.svd` on BF16/FP16 weights is unsupported or inaccurate. Cast up, decompose, truncate, then cast the factors back; use `torch.svd_lowrank` (randomized) when the full SVD is too slow.
- **Where to put $\Sigma$:** `A = U*S, B = Vh` makes $A$ large and $B$ orthonormal. Splitting $\sqrt{\Sigma}$ across both balances their scales, which helps later quantization of the factors and Adam fine-tuning.
- **Heal after truncation:** A short fine-tune of the factors, or distillation from the uncompressed model, recovers much of the loss. Link this with [Knowledge Distillation](#knowledge-distillation).
- **LoRA is not SVD compression:** LoRA learns a low-rank delta on a frozen $W$, whereas SVD compression approximates $W$ itself. LoftQ-style initializations combine them, using a low-rank $AB$ to absorb the quantization residual $W-Q(W)$.
- **Per-layer rank allocation:** Attention and FFN projections tolerate different ranks; allocate by singular-value energy or measured sensitivity. Tied embeddings must be factorized once, not twice.

**See:** [SVD and Low-Rank Approximation](../00_math/linear_algebra.md#svd-and-low-rank-approximation) · [Rank, Span, and Null Space](../00_math/linear_algebra.md#rank-span-and-null-space) · [PCA](../01_classic_ml/dim_reduction.md#pca) · [Multi-Head Latent Attention](../03_transformers/attention.md#multi-head-latent-attention) · [Token Embeddings and Weight Tying](../03_transformers/embeddings_positional.md#token-embeddings-and-weight-tying) · [LoRA Formulation and Scaling](peft.md#lora-formulation-and-scaling) · [QLoRA and Quantized Fine-Tuning](peft.md#qlora-and-quantized-fine-tuning) · **Learn more:** [SVD-LLM (arXiv:2403.07378)](https://arxiv.org/abs/2403.07378)

### Compression Evaluation and Failure Modes

**What:** Judge compression by paired comparison against the uncompressed model on the target workload, not by WikiText perplexity alone. Report size including scale and index metadata, $\Delta\mathrm{NLL}=\ln(\mathrm{PPL}_q/\mathrm{PPL}_{\mathrm{fp}})$, task accuracy with confidence intervals, and probes for long context, code, math, tool-call validity and safety refusals, because averages hide localized damage.

**Why/When:** Decides whether an INT4, pruned or distilled model ships. Quantization and pruning often barely move perplexity while collapsing needle retrieval, math accuracy, JSON validity or refusal boundaries.

**Key eq:**

$$\mathrm{bits}_{\mathrm{eff}} = b + \frac{b_{\mathrm{scale}} + b_{\mathrm{zp}}}{n_{\mathrm{grp}}}, \qquad \mathrm{GB} = \frac{N_{\mathrm{params}}\cdot\mathrm{bits}_{\mathrm{eff}}}{8\times10^{9}}$$

$$\Delta\mathrm{NLL} = \ln\frac{\mathrm{PPL}_q}{\mathrm{PPL}_{\mathrm{fp}}}, \qquad \mathrm{SE} = \sqrt{\frac{\hat{p}(1-\hat{p})}{n}}$$

**Example:**

```python
import math
P = 70e9                                      # parameters
for name, bits in [("bf16", 16), ("int8", 8), ("int4", 4), ("int4 g128", 4 + 16 / 128)]:
    print(name, round(P * bits / 8 / 1e9, 2))  # GB: 140.0, 70.0, 35.0, 36.09
print(round(math.log(5.12 / 5.00), 4))        # 0.0237 nats/token for PPL 5.00 -> 5.12
agree = [1, 1, 1, 0, 1, 1, 0, 1, 1, 1]        # quantized == bf16 answer, per prompt
p = sum(agree) / len(agree)
print(p, round(math.sqrt(p * (1 - p) / len(agree)), 4))  # 0.8 0.1265
print(128000 * 4096 * 2 / 1e9)                # 1.048576 GB: one BF16 lm_head
```

**Gotchas & Edge Cases:**

- **Perplexity is a blunt probe:** A PPL move from $5.00$ to $5.12$ is only $\Delta\mathrm{NLL}=0.0237$ nats per token, yet damage concentrates in rare, high-stakes tokens: exact-match retrieval, arithmetic, code syntax, JSON. Always add task evals next to [Perplexity](../00_math/information_theory.md#perplexity).
- **Small samples lie:** Agreement of $8/10$ has a standard error of $0.1265$, a 95% interval of about $\pm0.25$. Use hundreds of paired prompts and a paired bootstrap or McNemar test, and report flip rate (prompts that change correctness) alongside accuracy.
- **Nominal vs effective bits:** INT4 with $n_{\mathrm{grp}}=128$ and an FP16 scale is $4.125$ bits per weight, so 70B parameters occupy $36.09$ GB, not $35.0$. Embeddings, `lm_head` and norms usually stay BF16 (a $128{,}000\times4096$ BF16 head is $1.048576$ GB), so file size is not parameters times bits.
- **Weight-only compression leaves the KV cache alone:** At long context or large batch the KV cache dominates memory, and FP8/INT8 KV quantization has its own error that accumulates with context; see [KV Cache Mechanics and Memory Sizing](../05_llm_systems/inference_serving.md#kv-cache-mechanics-and-memory-sizing).
- **Calibration leakage and shift:** Calibrating GPTQ/AWQ/Wanda on text that overlaps the eval set inflates scores (see [Data Leakage](../01_classic_ml/ml_fundamentals.md#data-leakage)), while calibrating on English web text hurts code and multilingual use. Match calibration to the deployment domain and hold evaluation out.
- **MoE experts get starved:** Rarely routed experts see few calibration tokens, so their Hessians or activation norms are noisy and their quantization or pruning error is larger; keep routers in high precision and check expert-level usage ([Sparse Mixture of Experts](../03_transformers/moe.md#sparse-mixture-of-experts)).
- **Safety and behavior drift:** Compression can move refusal boundaries, instruction following and calibration even when accuracy holds; rerun the refusal and jailbreak suites on the final artifact ([Safety Training and Guardrail Layers](hallucination_safety.md#safety-training-and-guardrail-layers)).
- **Sensitive layers:** First and last blocks, `lm_head`, embeddings and `down_proj` layers that receive massive activations are the usual failure points. Run a per-layer sensitivity sweep and keep the worst layers at 8 bits or BF16.
- **Speed claims are workload-specific:** HG Part I's size/speed/quality comparison is illustrative. Measure tokens per second at your batch size and context length; W4A16 gains shrink beyond the roofline ridge, and LoRA merged into quantized weights must be re-rounded and re-evaluated ([Adapter Serving and Merging](peft.md#adapter-serving-and-merging)).

**See:** [Perplexity](../00_math/information_theory.md#perplexity) · [LLN, CLT, and Confidence Intervals](../00_math/probability_stats.md#lln-clt-and-confidence-intervals) · [Calibration, Brier Score, and ECE](../01_classic_ml/metrics.md#calibration-brier-score-and-ece) · [Data Leakage](../01_classic_ml/ml_fundamentals.md#data-leakage) · [Safety Training and Guardrail Layers](hallucination_safety.md#safety-training-and-guardrail-layers) · [Speculative Decoding in Production Serving](../05_llm_systems/speculative_decoding.md#speculative-decoding-in-production-serving) · [Evaluation Pitfalls and Goodhart Failure Modes](../09_evaluation/eval_design.md#evaluation-pitfalls-and-goodhart-failure-modes) · **Learn more:** [HF Quantization Overview](https://huggingface.co/docs/transformers/en/quantization/overview)
