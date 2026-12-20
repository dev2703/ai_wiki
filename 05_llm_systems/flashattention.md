# FlashAttention and Fused Attention Kernels
> Scope: HBM-bound attention, tiling with online softmax, recomputation backward, FlashAttention-1/2/3/4 evolution, and FlexAttention / paged / block-sparse kernels · **Related:** [README.md](README.md) · [distributed_training.md](distributed_training.md) · [gpu_fundamentals.md](gpu_fundamentals.md) · [inference_serving.md](inference_serving.md) · **Source:** HG Part I–II + broader LLM systems

### Standard Attention HBM Bottleneck

**What:** Standard attention materializes the $T\times T$ score matrix $S$ and probability matrix $P$ in HBM, writing and re-reading each, so it is bound by memory traffic and capacity rather than FLOPs. Its HBM accesses scale as $\Theta(Td+T^2)$, while SRAM tiling cuts them to $\Theta(T^2d^2/M_{\mathrm{SRAM}})$.

**Why/When:** The reason long-context training runs out of memory without a fused kernel, and the motivation for every FlashAttention variant and for the fused backends behind `F.scaled_dot_product_attention`.

**Key eq:**

$$\text{standard: }\Theta(Td+T^2)\ \text{HBM accesses},\qquad \text{tiled: }\Theta\Big(\frac{T^2d^2}{M_{\mathrm{SRAM}}}\Big),\qquad d\le M_{\mathrm{SRAM}}\le Td$$

$$\mathrm{bytes}(S)=T^2\,b\ \ \text{per head},\qquad b=\text{bytes per element},\quad M_{\mathrm{SRAM}}=\text{on-chip SRAM in elements}$$

**Example:**

```python
T, d, H, b = 8192, 128, 32, 2
S = T * T * b
print(S, round(S / 1e6, 1))  # 134217728 134.2
print(round(S * H / 1e9, 2), round(2 * S * H / 1e9, 2), round(4 * T * T * b / 1e6, 1))  # 4.29 8.59 536.9
# element traffic: S and P each written then read (4 T^2) plus Q, K, V in and O out (4 T d)
std, M = 4 * T * T + 4 * T * d, 98304
fa = T * T * d * d / M  # order of the tiled bound, constants dropped
print(round(std / 1e6, 1), round(fa / 1e6, 1), round(std / fa, 1))  # 272.6 11.2 24.4
print(round(32768 ** 2 * b / 1e9, 2))  # 2.15
```

**Gotchas & Edge Cases:**

- **Bytes per head, then per layer:** at $T=8192$ in BF16 one head's $S$ is 134.2 MB (134217728 bytes); 32 heads is 4.29 GB, and storing $P$ as well doubles it to 8.59 GB for a single layer. At $T=32768$ one head alone is 2.15 GB, which is why the quadratic term, not the weights, sets the context limit without a fused kernel.
- **Traffic, not FLOPs, is the cost:** each element of $S$ makes four HBM trips (write $S$, read $S$, write $P$, read $P$), 536.9 MB per head at $T=8192$, while softmax does a handful of FLOPs per element. The $QK^\top$ and $PV$ matmuls are fine; the elementwise glue between them is what starves the Tensor Cores.
- **The tiled bound has conditions:** $\Theta(T^2d^2/M_{\mathrm{SRAM}})$ holds for $d\le M_{\mathrm{SRAM}}\le Td$ and drops constants; the 24.4x in the example is an order-of-magnitude illustration with $M_{\mathrm{SRAM}}=98304$ elements (192 KB of BF16), not a measured speedup. HG reports 2–4x wall-clock gains over optimized baselines.
- **Exact, not approximate:** FlashAttention changes the memory schedule, not the math, so outputs match standard attention up to rounding. FLOPs stay $O(T^2d)$; only the backward pass does extra arithmetic (see [FlashAttention Forward and Recomputation Backward](#flashattention-forward-and-recomputation-backward)).
- **Silent fallback from the flash backend:** FP32 inputs, a float `attn_mask`, or an unsupported `head_dim` disqualify the flash backend. Memory-efficient keeps $O(T)$ workspace (the dense mask itself is $O(T^2)$). Only the math backend — also forced by `nn.MultiheadAttention(need_weights=True)` — materializes $S$. Pin the backend with `torch.nn.attention.sdpa_kernel` in a test so a regression raises instead of degrading.
- **Returning attention weights defeats fusion:** interpretability hooks that need $P$ force materialization; compute probabilities for a few sampled queries separately instead of switching the whole model to the math path.
- **Memory is per layer, not per model:** without checkpointing every layer keeps its own $S$ or $P$ for backward, so the 8.59 GB above multiplies by the layer count; this is why [Activation Checkpointing](distributed_training.md#mfu-activation-checkpointing-and-fault-tolerance) was applied to attention first.
- **Do not restate the attention formula in kernels:** scale $1/\sqrt{d_k}$, masks and GQA head sharing are defined once in [Scaled Dot-Product Attention](../03_transformers/attention.md#scaled-dot-product-attention) and [MQA and GQA](../03_transformers/attention.md#mqa-and-gqa); the kernel must reproduce them exactly.

**See:** [Scaled Dot-Product Attention](../03_transformers/attention.md#scaled-dot-product-attention) · [Attention Pathologies](../03_transformers/attention.md#attention-pathologies) · [Tiling and Online Softmax](#tiling-and-online-softmax) · [Parameter and FLOP Accounting](../03_transformers/transformer_block.md#parameter-and-flop-accounting) · [GPU Memory Hierarchy and Bandwidth](gpu_fundamentals.md#gpu-memory-hierarchy-and-bandwidth) · [Arithmetic Intensity and Roofline Model](gpu_fundamentals.md#arithmetic-intensity-and-roofline-model) · **Learn more:** [FlashAttention (Dao et al.)](https://arxiv.org/abs/2205.14135) · [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)

---

### Tiling and Online Softmax

**What:** Online softmax consumes keys and values tile by tile, keeping a running max $m$, normalizer $\ell$ and output accumulator per query row. When a tile raises the max, earlier partial sums are multiplied by $e^{m^{\mathrm{old}}-m^{\mathrm{new}}}$, so the final result equals the full softmax up to floating-point rounding without ever holding a whole row.

**Why/When:** The core trick behind FlashAttention, FlexAttention, ring attention and any chunked or paged attention kernel that cannot see all keys at once.

**Key eq:**

$$m^{\mathrm{new}}=\max\big(m^{\mathrm{old}},\max_j s_j\big),\qquad \ell^{\mathrm{new}}=e^{m^{\mathrm{old}}-m^{\mathrm{new}}}\ell^{\mathrm{old}}+\sum_j e^{s_j-m^{\mathrm{new}}}$$

$$O^{\mathrm{new}}=\frac{e^{m^{\mathrm{old}}-m^{\mathrm{new}}}\,\ell^{\mathrm{old}}\,O^{\mathrm{old}}+e^{S-m^{\mathrm{new}}}V}{\ell^{\mathrm{new}}}$$

**Example:**

```python
import torch
torch.manual_seed(0)
s, v = torch.randn(8) * 3, torch.randn(8, 2)  # one query row: 8 scores, V is [8, 2]
m, l, o = torch.tensor(-float("inf")), torch.tensor(0.0), torch.zeros(2)
for t, vt in zip(s.split(4), v.split(4)):  # two tiles of 4 keys
    m2 = torch.maximum(m, t.max()); a = torch.exp(m - m2); p = torch.exp(t - m2)
    l, o, m = l * a + p.sum(), o * a + p @ vt, m2  # o stays unnormalized here
print(torch.allclose(o / l, torch.softmax(s, 0) @ v, atol=1e-6), round(m.item(), 4))  # True 4.623
ninf = torch.tensor(-float("inf"))
print((ninf - ninf).item(), torch.exp(ninf - torch.tensor(1.0)).item())  # nan 0.0
```

**Gotchas & Edge Cases:**

- **All-masked tile gives `NaN`:** with $m^{\mathrm{old}}=-\infty$ and a fully masked first tile, $m^{\mathrm{new}}=-\infty$ and $e^{m^{\mathrm{old}}-m^{\mathrm{new}}}$ is $e^{-\infty-(-\infty)}=e^{\mathrm{NaN}}$, which poisons the whole row (the last line above prints `nan`). Kernels guard with `m_safe = where(m_new == -inf, 0, m_new)`, or skip tiles that cannot contain an unmasked key, as causal kernels do by iterating only over keys $j\le i$.
- **Finite "mask value" leaks uniform attention:** using $-10^{30}$ instead of $-\infty$ avoids the NaN, but a fully masked row then has all scores equal, $e^{0}=1$ everywhere, and averages $V$ over masked positions instead of returning zeros. Guarantee at least one valid key per row, or zero such rows explicitly.
- **Mixing normalized and unnormalized accumulators:** the formula above divides by $\ell^{\mathrm{new}}$ every tile, so $O^{\mathrm{old}}$ is already normalized and must be re-multiplied by $\ell^{\mathrm{old}}$. The FA-2 variant keeps an unnormalized $\tilde O$ (no $\ell$ factor) and divides once at the end. Applying one tile update with the other convention is off by a factor of $\ell$ and still looks plausible.
- **Rescale factor must use the old and new max of the same row:** a per-row $m$ means $a$ has shape `[rows, 1]`; broadcasting a scalar max across rows turns exact softmax into a blockwise approximation that passes small tests.
- **FP32 statistics, low-precision tiles:** $m$, $\ell$ and the output accumulator stay FP32 even for BF16 inputs; $p$ is usually rounded to BF16 just before the $PV$ matmul, so results differ from a pure-FP32 reference at the $10^{-2}$ level (see [Floating-Point Formats](../STYLE.md#floating-point-formats)).
- **Tile order changes bits, not meaning:** float addition is not associative, so different block sizes or key orders give slightly different outputs, and the example's `allclose` uses `atol=1e-6`, not `equal`. Fix block sizes when you need run-to-run reproducibility.
- **Base-2 trick:** kernels fold $\log_2 e$ into the scale and use `exp2` (a single hardware instruction), so $m$ lives in the base-2 domain; mixing a natural-log max with an `exp2` update is an easy transcription bug.
- **Online normalizer origin:** the running $(m,\ell)$ recurrence is the one-pass softmax of Milakov and Gimelshein; FlashAttention adds the fused $PV$ accumulation and HBM-aware tiling on top.

**See:** [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · [Log-Space Arithmetic and Log-Sum-Exp](../00_math/calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) · [Causal and Padding Masks](../03_transformers/attention.md#causal-and-padding-masks) · [Context, Ring, and Expert Parallelism](distributed_training.md#context-ring-and-expert-parallelism) · **Learn more:** [Online normalizer for softmax](https://arxiv.org/abs/1805.02867) · [FlashAttention (Dao et al.)](https://arxiv.org/abs/2205.14135)

---

### FlashAttention Forward and Recomputation Backward

**What:** The forward kernel fuses $QK^\top$, online softmax and $PV$ in SRAM and writes only $O$ and the row logsumexp $L=m+\log\ell$. Backward recomputes each score tile from $Q$, $K$ and $L$ rather than loading a stored $T\times T$ probability matrix, spending about 2.5x the forward matmul FLOPs to keep extra activation memory at $O(T)$ (only $L$) beyond $Q,K,V,O$.

**Why/When:** What makes attention training memory linear in $T$; it is also why FlashAttention backward is slower per FLOP than forward and why you must not checkpoint attention a second time.

**Key eq:**

$$L_i=m_i+\log\ell_i,\qquad P_{ij}=e^{S_{ij}-L_i},\qquad dP=dO\,V^\top,\qquad D_i=\sum_k dO_{ik}\,O_{ik}$$

$$dS_{ij}=P_{ij}\,(dP_{ij}-D_i),\qquad dV=P^\top dO,\qquad dQ=\tfrac{1}{\sqrt{d}}\,dS\,K,\qquad dK=\tfrac{1}{\sqrt{d}}\,dS^\top Q$$

**Example:**

```python
import torch
torch.manual_seed(0)
Q, K, V = (torch.randn(6, 4, dtype=torch.float64, requires_grad=True) for _ in range(3))
O = torch.softmax(Q @ K.T / 2, -1) @ V
O.sum().backward()  # autograd reference, scale is 1/sqrt(4) = 1/2
Sd = (Q @ K.T / 2).detach(); L = torch.logsumexp(Sd, -1, keepdim=True)  # forward saves L, not P
P = torch.exp(Sd - L)  # backward recomputes P from L
dO = torch.ones(6, 4, dtype=torch.float64); D = (dO * O.detach()).sum(-1, keepdim=True)
dS = P * (dO @ V.detach().T - D)
print(torch.allclose(dS @ K.detach() / 2, Q.grad), tuple(L.shape), tuple(P.shape))  # True (6, 1) (6, 6)
print(torch.allclose(P.T @ dO, V.grad), torch.allclose(dS.T @ Q.detach() / 2, K.grad))  # True True
```

**Gotchas & Edge Cases:**

- **What is saved:** $Q$, $K$, $V$, $O$ and $L$ ($L$ has shape `[T, 1]` per head, versus the `[T, T]` $P$ above), so activation memory per layer is $O(Td)$. Dropping $O$ or $L$ from the saved set forces a full forward replay.
- **Matmul count:** forward has 2 matmuls ($QK^\top$, $PV$), $4T^2d$ FLOPs; backward has 5 (recompute $S$, then $dV$, $dP$, $dQ$, $dK$), $10T^2d$ FLOPs, a 2.5x ratio versus 2x for standard attention that stored $P$. Halve both for causal masks.
- **The $D_i$ identity:** $\sum_j P_{ij}dP_{ij}=\sum_k dO_{ik}O_{ik}$ lets a tile compute the softmax-backward correction from $O$ and $dO$ alone, without a second pass over a full row of $P$. A kernel that omits $D$ gives plausible but wrong $dS$.
- **Scale must appear in $dQ$ and $dK$:** the forward divides $S$ by $\sqrt d$, so both gradients carry the same $1/\sqrt d$ (the `/ 2` in the example). A missing factor passes shape checks and fails gradient checks only.
- **`dQ` accumulation order:** with the outer loop over $K/V$ tiles, each tile adds a partial $dQ$ block in HBM using atomic adds, so the backward pass is non-deterministic bit-for-bit; `torch.use_deterministic_algorithms(True)` or a deterministic kernel flag costs speed (see [Determinism and Seeding](../STYLE.md#determinism-and-seeding)).
- **Dropout is replayed, not stored:** the attention-dropout mask is regenerated in backward from a saved RNG seed and offset; changing the seed or Philox offset between forward and backward silently decorrelates the mask from the one used for the loss.
- **Do not checkpoint the attention call again:** HG notes the backward already recomputes tiles from $Q$, $K$, $V$; wrapping the same call in `torch.utils.checkpoint` replays $Q$, $K$, $V$ projections for nothing. Prefer a selective policy that saves the fused-attention outputs.
- **Test in float64:** gradient checks like the one above only work on a reference path; a BF16 comparison needs tolerances near $10^{-2}$ and will not catch a 0.5x scale bug.

**See:** [Chain Rule and Computation Graphs](../00_math/calculus_autodiff.md#chain-rule-and-computation-graphs) · [Determinism and Seeding](../STYLE.md#determinism-and-seeding) · [MFU, Activation Checkpointing, and Fault Tolerance](distributed_training.md#mfu-activation-checkpointing-and-fault-tolerance) · [Tiling and Online Softmax](#tiling-and-online-softmax) · **Learn more:** [FlashAttention (Dao et al.)](https://arxiv.org/abs/2205.14135) · [torch.utils.checkpoint](https://docs.pytorch.org/docs/stable/utils/checkpoint.html)

---

### FlashAttention-2, 3, and 4 Evolution

**What:** FA-2 swaps the loops (outer over $Q$ blocks, inner over $K/V$), parallelizes across sequence length and defers normalization to the end, removing non-matmul FLOPs. FA-3 targets Hopper with asynchronous TMA loads, warp specialization and FP8. FA-4 targets Blackwell, where matmul outruns exponentials, so it pipelines MMA with softmax and rescales conditionally.

**Why/When:** Choosing a kernel for A100, H100 or B200 training and serving, and understanding why each GPU generation moves the bottleneck.

**Key eq:**

$$\text{FA-2: }\tilde O\leftarrow e^{m^{\mathrm{old}}-m^{\mathrm{new}}}\tilde O+e^{S-m^{\mathrm{new}}}V,\qquad O=\tilde O/\ell\ \ \text{once, at the end}$$

$$\text{FA-4 rescale only if }\ \max_j s_j-m\gt \log_2 256=8\ \ (\text{base-2 scores}),\qquad \text{FA-3 incoherent: }(QR)(KR)^\top=QK^\top\ \ \text{for orthogonal }R$$

**Example:**

```python
import torch
torch.manual_seed(0); T, B = 4096, 128
s = torch.randn(T) * 2; v = torch.randn(T, 4)  # one row of base-2 scores
m, l, o, n = torch.tensor(-1e30), torch.tensor(0.0), torch.zeros(4), 0
for t, vt in zip(s.split(B), v.split(B)):
    if t.max() - m > 8:  # FA-4 style: rescale only when the max grows by more than 2^8
        a = torch.exp2(m - t.max()); o, l, m, n = o * a, l * a, t.max(), n + 1
    p = torch.exp2(t - m); l, o = l + p.sum(), o + p @ vt
print(n, T // B, torch.allclose(o / l, torch.softmax(s * 0.6931471805599453, 0) @ v, atol=1e-5))  # 1 32 True
nt = T // B; print(nt * (nt + 1) // 2, nt * nt, round(nt * nt / (nt * (nt + 1) // 2), 3))  # 528 1024 1.939
```

**Gotchas & Edge Cases:**

- **FA-2 changes the bottleneck, not the math:** HG says A100 Tensor Core matmuls outrun scalar work by roughly 16x (312 vs 19.5 TFLOPS), so each rescale or divide in the inner loop is latency-critical; the unnormalized accumulator moves $1/\ell$ out of the loop. Parallelizing over query blocks also fills the GPU when batch times heads is small.
- **FA-2 backward still loops over $K/V$:** the loop flip applies to the forward pass; backward keeps $K/V$ outer and uses atomics for $dQ$, so forward speed-ups do not transfer one-for-one to training.
- **Causal skipping has a ceiling:** with 32 block rows, causal attention computes 528 of 1024 tiles, an ideal 1.94x; HG quotes about 1.7–1.8x measured because diagonal tiles still need element masks. Quote speed-ups per sequence length, head dimension and mask, not as one number.
- **FA-3 is Hopper-specific:** per HG it uses TMA (asynchronous bulk copies), warp specialization (producer warps load, consumer warps run MMA) and FP8 with blockwise quantization plus incoherent processing, reaching up to 75% of H100 peak in FP16 versus about 35% for FA-2. It does not run on A100; frameworks fall back to FA-2 there.
- **Incoherent processing needs the same $R$ on $Q$ and $K$:** $(QR)(KR)^\top=QK^\top$ holds only for one shared orthogonal $R$; rotating them independently changes the scores. The rotation spreads outliers so per-block FP8 scales do not saturate.
- **FA-4 is Blackwell-specific (HG pp. 95–96):** async MMA with 128×N tiles and accumulators in tensor memory, polynomial `exp` emulated on FMA units for a share of entries, conditional rescaling, and a 2-CTA backward mode; it is written in CuTe-DSL. Reported best case on B200 BF16 is 1613 TFLOP/s (71% of peak), 1.3x over cuDNN 9.13 and 2.7x over Triton. Treat exact instruction names as version-dependent.
- **Conditional rescale is exact but stale:** in the example, after initializing on the first tile (replacing the `-1e30` initial max), the max never grew by more than 8, so all 31 later rescales were skipped, yet the output still matches; a stale max keeps $2^{s-m}\le 256$, safe in FP32 accumulators. A threshold chosen for FP16 accumulators would overflow.
- **Head dimension limits differ by kernel:** HG notes FA-2 stops at 256, which is why large-head (e.g. 512) global-attention layers need other kernels; check the supported `head_dim`, dtype and GPU architecture of the installed build before assuming a fused path.
- **Benchmarks drift:** these percentages are paper or HG figures on specific GPUs and versions; re-measure on your hardware, and mind the dense versus 2:4-sparse peak when computing utilization.

**See:** [Tiling and Online Softmax](#tiling-and-online-softmax) · [Standard Attention HBM Bottleneck](#standard-attention-hbm-bottleneck) · [Causal and Padding Masks](../03_transformers/attention.md#causal-and-padding-masks) · [MFU, Activation Checkpointing, and Fault Tolerance](distributed_training.md#mfu-activation-checkpointing-and-fault-tolerance) · [Tensor Cores and Low-Precision MMA](gpu_fundamentals.md#tensor-cores-and-low-precision-mma) · **Learn more:** [FlashAttention-2](https://arxiv.org/abs/2307.08691) · [FlashAttention-3](https://arxiv.org/abs/2407.08608) · [FlashAttention-4](https://arxiv.org/abs/2603.05451)

---

### FlexAttention, Paged, and Sparse Kernels

**What:** FlexAttention lets you write a `score_mod` (edit scores) and `mask_mod` (keep or drop pairs) in PyTorch and compiles them into a fused FlashAttention-style kernel. A `BlockMask` records which 128×128 tiles are empty, full or partial, so empty tiles are skipped; paged kernels read KV through a block table.

**Why/When:** Sliding windows, document masks for packed sequences, ALiBi-style biases, soft-capping and paged KV caches without writing a new CUDA kernel.

**Key eq:**

$$S'_{ij}=f_{\mathrm{score}}(S_{ij},b,h,i,j),\qquad \mathrm{keep}_{ij}=f_{\mathrm{mask}}(b,h,i,j)\in\lbrace 0,1\rbrace$$

$$\mathrm{phys}(t)=\mathrm{table}\big[\lfloor t/B_{\mathrm{pg}}\rfloor\big]\cdot B_{\mathrm{pg}}+(t\bmod B_{\mathrm{pg}}),\qquad \text{tile }(I,J)\text{ is skipped iff }\mathrm{keep}_{ij}=0\ \forall\,(i,j)\in(I,J)$$

**Example:**

```python
import torch
T, B, W = 4096, 128, 1024
i, j = torch.arange(T)[:, None], torch.arange(T)[None, :]
mask = (j <= i) & (i - j < W)  # mask_mod: causal AND sliding window
blk = mask.view(T // B, B, T // B, B).permute(0, 2, 1, 3)  # [Qblk, Kblk, B, B]
nz, full = blk.any(-1).any(-1), blk.all(-1).all(-1)
print(nz.sum().item(), full.sum().item(), (T // B) ** 2)  # 252 196 1024
print(round(1 - nz.float().mean().item(), 4), round(mask.float().mean().item(), 4))  # 0.7539 0.2188
kv = torch.randn(T, 8); perm = torch.randperm(T // B, generator=torch.Generator().manual_seed(0))
pool, table = kv.view(T // B, B, 8)[perm], perm.argsort()  # shuffled physical pool, logical-to-physical table
print(torch.equal(pool[table].reshape(T, 8), kv))  # True
```

**Gotchas & Edge Cases:**

- **Block granularity limits sparsity:** the window-plus-causal mask has element density 0.2188 but block sparsity of only 0.7539 (252 of 1024 tiles non-empty), because 56 partial tiles run at full cost with per-element masking. Only the 196 full tiles skip the `mask_mod` check.
- **Eager `flex_attention` is not the fast path:** the fused kernel requires `torch.compile`; the docs describe the uncompiled path as materializing scores, which brings back the $O(T^2)$ memory from [Standard Attention HBM Bottleneck](#standard-attention-hbm-bottleneck). Wrap the call (and cache the compiled function) before benchmarking.
- **`BlockMask` is shape-specific:** it encodes $T_q$, $T_{kv}$ and batch/head broadcast; reuse it only for the same shapes, and build it with `create_block_mask`. Rebuilding it every step costs more than the attention for short sequences.
- **Mods must be traceable:** `score_mod` and `mask_mod` are compiled, so data-dependent Python `if` fails or recompiles; express conditions with `torch.where` and index captured tensors (biases, document ids) rather than Python lists.
- **Rows with no valid key:** behavior for fully masked rows is kernel-specific; do not rely on it. Keep at least one unmasked key per row, as with any kernel in [Tiling and Online Softmax](#tiling-and-online-softmax).
- **Paging costs only an index:** gathering through `table` returns the contiguous cache exactly (`True` above), so correctness is unaffected, but pages break coalesced loads when the page size $B_{\mathrm{pg}}$ is small; internal fragmentation is at most $B_{\mathrm{pg}}-1$ tokens per sequence. Scheduling and block allocation belong to [PagedAttention and Virtual KV Blocks](inference_serving.md#pagedattention-and-virtual-kv-blocks).
- **Sliding window versus sinks:** a pure window mask drops the first tokens that models often use as sinks; pair it with sink tokens as described in [Attention Sinks and Sliding Window](../03_transformers/attention.md#attention-sinks-and-sliding-window).
- **Packed-sequence masks need document ids:** concatenated examples must not attend across boundaries, so the mask is block-diagonal by document id, plus causal inside each; see [Sequence Packing and Attention Masking](../04_llm_training/sft.md#sequence-packing-and-attention-masking) for packing. Position ids must also restart per document.
- **Autograd through captured tensors:** a learned bias captured in `score_mod` must be supported by the backward kernel; test gradients against a dense reference before training on it.

**See:** [Attention Sinks and Sliding Window](../03_transformers/attention.md#attention-sinks-and-sliding-window) · [Causal and Padding Masks](../03_transformers/attention.md#causal-and-padding-masks) · [MQA and GQA](../03_transformers/attention.md#mqa-and-gqa) · [Tiling and Online Softmax](#tiling-and-online-softmax) · [PagedAttention and Virtual KV Blocks](inference_serving.md#pagedattention-and-virtual-kv-blocks) · [Sequence Packing and Attention Masking](../04_llm_training/sft.md#sequence-packing-and-attention-masking) · **Learn more:** [FlexAttention blog](https://pytorch.org/blog/flexattention/) · [flex_attention docs](https://docs.pytorch.org/docs/stable/nn.attention.flex_attention.html)
