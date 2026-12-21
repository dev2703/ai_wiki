# Distributed Training: Collectives, Sharding, and Parallelism
> Scope: NCCL collectives, DDP, ZeRO/FSDP, tensor/sequence/pipeline/context/expert parallelism, 3D–5D composition, MFU, activation checkpointing and fault tolerance · **Related:** [README.md](README.md) · [flashattention.md](flashattention.md) · [gpu_fundamentals.md](gpu_fundamentals.md) · [inference_serving.md](inference_serving.md) · **Source:** HG Part I–II + broader LLM systems

### Collective Communication Primitives

**What:** Collectives move tensors among $P$ ranks: AllReduce sums on every rank, ReduceScatter leaves each rank one reduced shard, AllGather concatenates shards, AllToAll transposes them, and Broadcast and Send/Recv cover one-to-many and point-to-point. A ring AllReduce is a ReduceScatter followed by an AllGather, sending $2\frac{P-1}{P}m$ bytes per rank.

**Why/When:** Every parallelism scheme is a choice of which collective runs on which group: AllReduce for DDP and TP, AllGather plus ReduceScatter for FSDP, AllToAll for expert parallelism, Send/Recv for pipelines.

**Key eq:**

$$\mathrm{AR}:\ 2\tfrac{P-1}{P}m\ \text{bytes},\ 2(P-1)\ \text{hops};\qquad \mathrm{AG},\ \mathrm{RS}:\ \tfrac{P-1}{P}m\ \text{bytes},\ (P-1)\ \text{hops};\qquad \mathrm{AR}=\mathrm{RS}+\mathrm{AG}$$

$$t_{\mathrm{ring}}\approx 2(P-1)\,\alpha_{\mathrm{lat}}+2\,\frac{P-1}{P}\,\frac{m}{\beta_{\mathrm{bw}}},\qquad m=\text{full tensor bytes (the gathered size for AG, the input size for RS)}$$

**Example:**

```python
import numpy as np
P, n = 4, 8; x = np.arange(P * n, dtype=np.float64).reshape(P, n); c = x.reshape(P, P, n // P).copy(); sent = 0
for s in range(P - 1):  # reduce-scatter: rank r adds its chunk (r-s) into rank r+1
    for r in range(P): c[(r + 1) % P, (r - s) % P] += c[r, (r - s) % P]; sent += n // P
for s in range(P - 1):  # all-gather: rank r forwards the finished chunk (r+1-s)
    for r in range(P): c[(r + 1) % P, (r + 1 - s) % P] = c[r, (r + 1 - s) % P]; sent += n // P
print(np.allclose(c.reshape(P, n), x.sum(0)), 2 * (P - 1), sent * 8 / P)  # True 6 96.0
# bytes per rank for m = 64: ring AllReduce, AllGather or ReduceScatter, and a gather-to-one-master scheme
print(2 * (P - 1) / P * n * 8, (P - 1) / P * n * 8, 2 * (P - 1) * n * 8)  # 96.0 48.0 384
```

**Gotchas & Edge Cases:**

- **Bandwidth-optimal, latency-poor:** a ring sends $2\frac{P-1}{P}m\to 2m$ bytes per rank regardless of $P$ (96 bytes for $m=64$, $P=4$ above) but needs $2(P-1)$ sequential hops, so tiny buffers over many ranks are latency-bound. NCCL switches to tree algorithms for small messages; do not reason about 4 KB tensors with the ring formula.
- **Naive reduce-to-one is $P$ times worse:** funneling through a master moves $2(P-1)m=384$ bytes through one link versus 96 per rank for the ring ($P=4$ times more). That is exactly why legacy `DataParallel` stalls on GPU 0.
- **$m$ means the full tensor:** for AllGather it is the gathered output, for ReduceScatter the input before scattering; plugging the per-rank shard size into $\frac{P-1}{P}m$ undercounts by $P$.
- **`algbw` versus `busbw`:** `nccl-tests` reports algorithm bandwidth $m/t$ and bus bandwidth, which for AllReduce is $2\frac{P-1}{P}\cdot m/t$ so that it compares to link speed. Quoting `algbw` against a 900 GB/s NVLink spec understates utilization by almost 2x.
- **Every rank must call the same collective in the same order with matching shapes and dtypes:** a rank that skips one (data-dependent branch, empty batch, exception) hangs the others until the watchdog timeout. Set the `timeout` of `init_process_group` deliberately instead of relying on defaults.
- **Reduction order changes the bits:** ring chunks are summed in different orders on different ranks and different $P$, so BF16 sums are not reproducible across world sizes. Reduce gradients in FP32 (`reduce_dtype`) when comparing runs; see [Gradient Clipping and Mixed Precision](../02_deep_learning/optimizers.md#gradient-clipping-and-mixed-precision).
- **AllToAll is the expensive one:** each rank sends $\frac{P-1}{P}m$ but to every peer at once, so it stresses bisection bandwidth and cross-node links; it underlies MoE dispatch and Ulysses-style sequence parallelism (see [Context, Ring, and Expert Parallelism](#context-ring-and-expert-parallelism)).
- **Group placement beats algorithm choice:** the same AllReduce is intra-node NVLink or inter-node InfiniBand depending on which ranks form the group; see [GPU Interconnects and Topology](gpu_fundamentals.md#gpu-interconnects-and-topology) for link speeds and [3D-to-5D Parallelism Composition](#3d-to-5d-parallelism-composition) for mapping.
- **Async collectives need explicit waits:** `async_op=True` returns a handle; reading the buffer before `.wait()` (or consuming it on another CUDA stream) reads partial data without an error.

**See:** [Tensors, Broadcasting, and Einsum](../00_math/linear_algebra.md#tensors-broadcasting-and-einsum) · [Data Parallelism and DDP](#data-parallelism-and-ddp) · [ZeRO and FSDP Sharding](#zero-and-fsdp-sharding) · [GPU Interconnects and Topology](gpu_fundamentals.md#gpu-interconnects-and-topology) · **Learn more:** [NCCL user guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html) · [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)

---

### Data Parallelism and DDP

**What:** DDP replicates the whole model on every rank, feeds each a different micro-batch, and averages gradients with a bucketed AllReduce overlapped with the backward pass. Every rank applies the identical update, so replicas stay in sync. Memory per GPU does not shrink with more GPUs; throughput and global batch grow.

**Why/When:** The default when the model plus optimizer state fits on one GPU; also the outer axis of every larger scheme (FSDP, HSDP, 3D parallelism).

**Key eq:**

$$\bar\nabla=\frac{1}{P}\sum_{r=1}^{P}\nabla_r,\qquad B_{\mathrm{global}}=B_{\mathrm{micro}}\cdot k_{\mathrm{accum}}\cdot P$$

$$\text{ring bytes per rank per step}=2\,\frac{P-1}{P}\cdot 2\Psi\ \ (\text{BF16 gradients},\ \Psi=\text{parameters})$$

**Example:**

```python
import math, torch
torch.manual_seed(0); w = torch.randn(3, requires_grad=True); x, y = torch.randn(8, 3), torch.randn(8)
def g(a, b):  # mean-loss gradient on samples a..b
    w.grad = None; ((x[a:b] @ w - y[a:b]) ** 2).mean().backward(); return w.grad.clone()
full = g(0, 8); ok = lambda z: torch.allclose(full, z, atol=1e-6)
print(ok(sum(g(k, k + 2) for k in range(0, 8, 2)) / 4))  # True
print(ok((g(0, 6) + g(6, 8)) / 2), ok((6 * g(0, 6) + 2 * g(6, 8)) / 8))  # False True
grad_bytes = 7e9 * 2  # 7B-parameter model, BF16 gradients
print(math.ceil(grad_bytes / (25 * 2**20)), round(2 * 7 / 8 * grad_bytes / 1e9, 1))  # 535 24.5
```

**Gotchas & Edge Cases:**

- **Mean of means is wrong for unequal shards:** four equal shards of two samples reproduce the full gradient (`True`), but a 6-sample and a 2-sample shard averaged with weight $1/2$ each does not (`False`); weighting by sample count does (`True`). With variable-length sequences, normalize the loss by the global token count (AllReduce the count), not per-rank.
- **Buckets set the overlap:** DDP groups gradients into buckets (default 25 MiB, i.e., `25 * 2**20` bytes) and launches an AllReduce as each fills during backward; a 7B BF16 model is 14 GB of gradients, about 535 buckets, 24.5 GB per rank on the ring for $P=8$. Too-small buckets add latency per collective, too-large ones delay the first launch.
- **Gradient accumulation needs `no_sync()`:** without it every micro-step AllReduces; inside `with model.no_sync():` gradients accumulate locally and the last micro-step syncs. Divide the loss by $k_{\mathrm{accum}}$ and see [Batch Size, LR Scaling, and Gradient Accumulation](../02_deep_learning/training_dynamics.md#batch-size-lr-scaling-and-gradient-accumulation).
- **Same init, different data:** DDP broadcasts rank-0 parameters and buffers at construction, but you must still seed dropout and augmentation differently per rank, and call `DistributedSampler.set_epoch(epoch)` or every epoch reuses one shuffle.
- **Unused parameters hang or cost time:** a parameter that receives no gradient on some step (conditional branch, frozen expert) leaves its bucket waiting; `find_unused_parameters=True` fixes correctness at a traversal cost per step, and `static_graph=True` is cheaper if the used set never changes.
- **BatchNorm statistics are per-rank:** with small per-GPU batches use `SyncBatchNorm` or a batch-independent norm; transformers use LayerNorm/RMSNorm and avoid the issue.
- **Checkpoints and the `module.` prefix:** the wrapped model's keys start with `module.`; save `model.module.state_dict()` from one rank, and make sure other ranks do not read it before the write finishes (add a barrier).
- **Scaling saturates:** HG reports near-linear scaling to about 64 GPUs, after which AllReduce time and the critical batch size limit returns; every replica still stores $16\Psi$ bytes (see [ZeRO and FSDP Sharding](#zero-and-fsdp-sharding)).
- **Use DDP, never `DataParallel`:** the legacy wrapper is single-process, routes through GPU 0 and cannot span nodes.

**See:** [Collective Communication Primitives](#collective-communication-primitives) · [ZeRO and FSDP Sharding](#zero-and-fsdp-sharding) · [Batch Size, LR Scaling, and Gradient Accumulation](../02_deep_learning/training_dynamics.md#batch-size-lr-scaling-and-gradient-accumulation) · [Adam](../02_deep_learning/optimizers.md#adam) · **Learn more:** [PyTorch DDP notes](https://docs.pytorch.org/docs/stable/notes/ddp.html) · [NCCL user guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html)

---

### ZeRO and FSDP Sharding

**What:** Mixed-precision AdamW needs 16 bytes per parameter: 2 for BF16 weights, 2 for gradients and 12 for FP32 master weights plus two moments. ZeRO-1 shards optimizer state across $N$ ranks, ZeRO-2 adds gradients, and ZeRO-3 (PyTorch FSDP Full-Shard) shards parameters too, gathering each layer just in time.

**Why/When:** Training models whose $16\Psi$ bytes of state do not fit on one GPU; FSDP is the default above roughly 13B parameters in HG's decision flow.

**Key eq:**

$$\mathrm{mem}_{\mathrm{DDP}}=16\Psi,\quad \mathrm{mem}_{\mathrm{Z1}}=4\Psi+\frac{12\Psi}{N},\quad \mathrm{mem}_{\mathrm{Z2}}=2\Psi+\frac{14\Psi}{N},\quad \mathrm{mem}_{\mathrm{Z3}}=\frac{16\Psi}{N}$$

$$\mathrm{comm}_{\mathrm{DDP}}=2\Psi\ \ (\mathrm{AR}),\qquad \mathrm{comm}_{\mathrm{Z3}}=3\Psi\ \ (2\,\mathrm{AG}+\mathrm{RS}),\qquad \Psi=\text{parameter count}$$

**Example:**

```python
psi, N = 70e9, 8; w, g, o = 2 * psi, 2 * psi, 12 * psi  # bytes: BF16 weights, BF16 grads, FP32 master+m+v
gb = lambda b: round(b / 1e9, 1)
print(gb(w + g + o), gb(w + g + o / N), gb(w + (g + o) / N), gb((w + g + o) / N))  # 1120.0 385.0 262.5 140.0
ddp = 2 * (N - 1) / N * g; z3 = 3 * (N - 1) / N * g  # ring bytes per rank per step
print(gb(ddp), gb(z3), z3 / ddp)  # 245.0 367.5 1.5
print(gb(16 * psi / 16), gb(16 * psi / 64))  # 70.0 17.5
```

**Gotchas & Edge Cases:**

- **The 16-byte budget:** 2+2+12 per parameter is $16\Psi$, so 70B parameters need 1120 GB per replica; ZeRO-1 gives 385.0 GB, ZeRO-2 262.5 GB (HG rounds to 263) and ZeRO-3 140.0 GB at $N=8$. These are model states only; activations, fragmentation and collective buffers come on top.
- **ZeRO-3 at $N=8$ still does not fit an 80 GB GPU:** 140 GB per rank needs 16 GPUs (70.0 GB) or 64 GPUs (17.5 GB) for headroom, or CPU offload of the 12-byte optimizer part over PCIe (about 32 GB/s per direction on PCIe 4.0 x16, per HG).
- **Communication is 1.5x, not free:** ZeRO-1/2 keep the DDP volume (ReduceScatter gradients plus AllGather parameters equals one AllReduce), but ZeRO-3 adds a second parameter AllGather in backward: $3\Psi$ versus $2\Psi$ elements, 367.5 versus 245.0 GB per rank at BF16 (multiply elements by 2 bytes; mixing elements and bytes is the usual unit slip). Prefetching and overlap are mandatory.
- **Wrap policy sets peak memory:** wrap each transformer block (`transformer_auto_wrap_policy`); one giant wrap unshards the entire model at once, while tiny wraps launch many small collectives. `limit_all_gathers=True` bounds in-flight AllGathers, and `forward_prefetch` / `backward_prefetch` trade memory for overlap.
- **`no_sync()` under FSDP changes the trade:** skipping the ReduceScatter on accumulation steps keeps unsharded gradients in memory ($2\Psi$ again); accumulating with ReduceScatter every micro-step keeps memory low but pays communication $k_{\mathrm{accum}}$ times.
- **Mixed-precision policy matters:** `param_dtype=bfloat16` with `reduce_dtype=float32` is safer than reducing in BF16; sharded gradient clipping must use the FSDP-aware `clip_grad_norm_` because each rank holds only part of the norm.
- **Hybrid sharding (HSDP):** shard inside a node and replicate across nodes so AllGather and ReduceScatter use NVLink and only one AllReduce crosses InfiniBand; costs memory ($16\Psi/N_{\mathrm{node}}$) for far less inter-node traffic.
- **ZeRO-3 does not shrink activations:** it shards states, not activations, so long sequences still need checkpointing, TP/SP or CP. The newer per-parameter-sharding `fully_shard` API changes wrapping and state-dict details; read the docs for your version.
- **Optimizer state layout:** AdamW states are elementwise and shard cleanly ([AdamW and Decoupled Weight Decay](../02_deep_learning/optimizers.md#adamw-and-decoupled-weight-decay)); optimizers that operate on whole matrices, such as [Muon](../02_deep_learning/optimizers.md#muon), need the full matrix and so need extra gathers.

**See:** [AdamW and Decoupled Weight Decay](../02_deep_learning/optimizers.md#adamw-and-decoupled-weight-decay) · [Gradient Clipping and Mixed Precision](../02_deep_learning/optimizers.md#gradient-clipping-and-mixed-precision) · [Data Parallelism and DDP](#data-parallelism-and-ddp) · [3D-to-5D Parallelism Composition](#3d-to-5d-parallelism-composition) · [Next-Token Pretraining and Data Pipelines](../04_llm_training/pretraining_scaling.md#next-token-pretraining-and-data-pipelines) · **Learn more:** [PyTorch FSDP](https://docs.pytorch.org/docs/stable/distributed/fsdp.html) · [DeepSpeed ZeRO tutorial](https://www.deepspeed.ai/tutorials/zero/) · [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)

---

### Tensor Parallelism and Sequence Parallelism

**What:** Tensor parallelism splits each weight matrix across $t$ GPUs. Megatron pairs a column-parallel first linear with a row-parallel second one, so the nonlinearity runs on local shards and one AllReduce sums partial outputs. Sequence parallelism shards LayerNorm and dropout activations along the sequence, replacing that AllReduce with ReduceScatter plus AllGather.

**Why/When:** Fitting layers too wide for one GPU and cutting per-GPU activation memory; confined to an NVLink domain because it communicates twice per layer in the forward pass.

**Key eq:**

$$Y=\sum_{k=1}^{t}\mathrm{act}\big(XW_1^{(k)}\big)\,W_2^{(k)},\qquad W_1\ \text{split by columns},\ \ W_2\ \text{split by rows},\ \ \sum_k=\mathrm{AllReduce}$$

$$\Delta\mathrm{act}_{\mathrm{SP}}=10\Big(1-\frac1t\Big)\,B_{\mathrm{mb}}\,T\,d\,n_{\mathrm{layers}}\ \text{bytes},\qquad B_{\mathrm{mb}}=\text{batch},\ T=\text{sequence length},\ d=\text{width}$$

**Example:**

```python
import torch
torch.manual_seed(0); X, W1, W2 = torch.randn(4, 8), torch.randn(8, 16), torch.randn(16, 8)
ref = torch.relu(X @ W1) @ W2
parts = [torch.relu(X @ W1[:, k * 8:(k + 1) * 8]) @ W2[k * 8:(k + 1) * 8] for k in range(2)]  # column then row, no comm between
print(torch.allclose(sum(parts), ref, atol=1e-5))  # True
rs = [sum(parts)[2 * r:2 * r + 2] for r in range(2)]  # ReduceScatter: rank r keeps its sequence slice
print(torch.allclose(torch.cat(rs), ref, atol=1e-5), tuple(rs[0].shape))  # True (2, 8)
b, s, d, L, t = 4, 2048, 8192, 80, 8
print(round(10 * (1 - 1 / t) * b * s * d * L / 1e9, 1))  # 47.0
```

**Gotchas & Edge Cases:**

- **Column then row, in that order:** the nonlinearity acts elementwise on the column-parallel output, so it commutes with the split (`True` above). Splitting $W_1$ by rows would need the partial sums reduced before the activation, because $\mathrm{act}(a+b)\neq\mathrm{act}(a)+\mathrm{act}(b)$.
- **Two AllReduces per layer forward:** one after attention output projection, one after the MLP; backward adds two conjugate ones. For an 80-layer model that is 160 forward and 320 total collectives per step, which HG estimates at about 4 ms each over InfiniBand (640 ms for the forward pass) versus under 0.5 ms on NVLink.
- **Keep TP inside the node:** TP degree at most the GPUs per NVLink domain (typically 8); HG puts TP=8 overhead near 12–18% and cross-node TP at 30–50%. On PCIe-only servers TP above 2 is rarely worth it.
- **Heads must divide by $t$, and GQA caps it:** 64 heads allow $t\in\lbrace 1,2,4,8,16,32,64\rbrace$, but with 8 KV heads any $t\gt 8$ replicates KV heads and wastes memory; see [MQA and GQA](../03_transformers/attention.md#mqa-and-gqa).
- **SP is the same bytes, less memory:** AllReduce equals ReduceScatter plus AllGather, so sequence parallelism adds no volume; the example's ReduceScatter slices reassemble to the reference. Savings are 47.0 GB per GPU for the HG setting (70B shape, $t=8$, $B_{\mathrm{mb}}=4$, $T=2048$), using the 10-bytes-per-element LayerNorm/dropout count from Korthikanti et al.
- **Replicated parameters need their own gradient sync:** under SP, LayerNorm weights are replicated but see only a sequence slice, so their gradients are partial sums and must be AllReduced across the TP group; forgetting this makes TP ranks drift apart silently.
- **RNG discipline:** dropout in replicated regions needs identical masks across TP ranks, in sharded regions different ones; a shared seed everywhere correlates masks and a distinct seed everywhere breaks equivalence with the non-parallel model.
- **Shard the vocabulary too:** a 128K-vocabulary embedding and output head are split across TP ranks, and a vocab-parallel cross-entropy avoids gathering the `[tokens, V]` logits.
- **Do not confuse SP with context parallelism:** Megatron "sequence parallel" shards only non-matmul activations inside the TP group; sharding attention itself over the sequence is [Context, Ring, and Expert Parallelism](#context-ring-and-expert-parallelism).

**See:** [Matrix Multiplication and Transpose](../00_math/linear_algebra.md#matrix-multiplication-and-transpose) · [Feed-Forward Networks and SwiGLU](../03_transformers/transformer_block.md#feed-forward-networks-and-swiglu) · [Layer Normalization](../02_deep_learning/regularization_norm.md#layer-normalization) · [Collective Communication Primitives](#collective-communication-primitives) · [GPU Interconnects and Topology](gpu_fundamentals.md#gpu-interconnects-and-topology) · **Learn more:** [Megatron-LM](https://arxiv.org/abs/1909.08053) · [Reducing Activation Recomputation (SP)](https://arxiv.org/abs/2205.05198) · [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)

---

### Pipeline Parallelism and Bubble Schedules

**What:** Pipeline parallelism assigns consecutive layers to $p$ stages and streams $M_{\mathrm{mb}}$ micro-batches through them, sending activations point-to-point. Stages idle while the pipeline fills and drains, a bubble of $(p-1)/(M_{\mathrm{mb}}+p-1)$ of the step for GPipe and 1F1B. Interleaved virtual stages and zero-bubble schedules shrink it.

**Why/When:** Models too deep to fit with TP and FSDP, usually across nodes where only point-to-point links are needed; HG calls it the last resort because of schedule complexity.

**Key eq:**

$$\mathrm{bubble}=\frac{p-1}{M_{\mathrm{mb}}+p-1},\qquad \text{interleaved }(v\text{ chunks per GPU}):\ \frac{p-1}{v\,M_{\mathrm{mb}}+p-1},\qquad \text{relative to ideal compute: }\frac{p-1}{M_{\mathrm{mb}}}$$

$$\text{p2p bytes per transfer}=2\,b_{\mathrm{micro}}\,T\,d\ \ (\text{BF16})$$

**Example:**

```python
P, M = 4, 8
def bubble(P, M, v=1): return (P - 1) / (v * M + P - 1)
grid = [['.'] * (M + P - 1) for _ in range(P)]  # forward half of GPipe: stage s runs microbatch m at slot s+m
for s in range(P):
    for m in range(M): grid[s][s + m] = 'F'
idle = sum(row.count('.') for row in grid)
print(round(idle / (P * (M + P - 1)), 4), round(bubble(P, M), 4), round((P - 1) / M, 4))  # 0.2727 0.2727 0.375
print(round(bubble(P, M, 2), 4), round(bubble(P, M, 4), 4))  # 0.1579 0.0857
print(min(m for m in range(1, 999) if bubble(4, m) < 0.1), 10 * (4 - 1))  # 28 30
```

**Gotchas & Edge Cases:**

- **Two bubble conventions:** $(p-1)/(M_{\mathrm{mb}}+p-1)=0.2727$ is a fraction of total step time; Megatron's $(p-1)/M_{\mathrm{mb}}=0.375$ is overhead relative to ideal compute. State which one a quoted "bubble" uses before comparing.
- **1F1B does not shrink the bubble:** it has the same $(p-1)/(M_{\mathrm{mb}}+p-1)$ as GPipe but bounds stored activations to about $p$ micro-batches instead of $M_{\mathrm{mb}}$; this memory saving, not speed, is why production stacks use it.
- **How many micro-batches:** exact below 10% at $p=4$ needs $M_{\mathrm{mb}}=28$; HG's $M_{\mathrm{mb}}\ge 10(p-1)=30$ is exact for Megatron's $(p-1)/M_{\mathrm{mb}}\lt 0.1$ convention. More micro-batches mean smaller per-micro-batch matmuls and a larger global batch, which may exceed the critical batch size.
- **Interleaving buys bubble with communication:** $v=2$ and $v=4$ cut the bubble to 0.1579 and 0.0857 but multiply point-to-point transfers by $v$ and need $M_{\mathrm{mb}}$ divisible by $p$ in common implementations.
- **Zero-bubble schedules split backward:** separating activation-gradient work ($B$) from weight-gradient work ($W$) lets $W$ fill idle slots; per HG, ZB-H1 is about one third of the 1F1B bubble at similar memory and ZB-H2 approaches zero at about $(2p-1)$ activation copies.
- **Activation transfer is small:** $2\cdot 4\cdot 2048\cdot 8192=134217728$ bytes (134.2 MB, i.e. 128 MiB) per boundary takes about 2.68 ms at 50 GB/s, usually hidden under stage compute; the cost is the pipeline fill, not the link.
- **Stage balance:** embeddings are cheap, the LM-head and loss stage is heavier; give the first and last stages fewer transformer layers, otherwise the slowest stage sets the clock for all.
- **Tied embeddings break locality:** the input embedding sits on stage 0 and the tied output head on the last stage, so their gradients need an AllReduce between the two end stages.
- **Deadlock risk:** mismatched `send`/`recv` order between stages hangs silently; schedulers must emit paired operations, and asymmetrical early exits (skipped micro-batches) break pairing.

**See:** [Collective Communication Primitives](#collective-communication-primitives) · [3D-to-5D Parallelism Composition](#3d-to-5d-parallelism-composition) · [MFU, Activation Checkpointing, and Fault Tolerance](#mfu-activation-checkpointing-and-fault-tolerance) · [Batch Size, LR Scaling, and Gradient Accumulation](../02_deep_learning/training_dynamics.md#batch-size-lr-scaling-and-gradient-accumulation) · **Learn more:** [torch.distributed.pipelining](https://docs.pytorch.org/docs/stable/distributed.pipelining.html) · [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)

---

### Context, Ring, and Expert Parallelism

**What:** Context parallelism shards the sequence across ranks for attention itself. Ring attention keeps each rank's queries local and rotates KV chunks around a ring, merging partial results with online softmax. Expert parallelism places different MoE experts on different ranks and routes tokens with an AllToAll before and after the expert MLPs.

**Why/When:** Context parallelism for sequences whose activations or attention do not fit on one GPU; expert parallelism for MoE models whose experts exceed one GPU.

**Key eq:**

$$L=\log\sum_j e^{L_j},\qquad O=\sum_j e^{L_j-L}\,O_j\qquad (O_j,\ L_j=\text{normalized output and logsumexp over KV chunk }j)$$

$$\text{ring KV bytes per rank}=(P-1)\cdot 2\,\frac{T}{P}\,d\,b,\qquad \text{EP AllToAll per MoE layer}\approx T_{\mathrm{loc}}\,k\,d\,b\,\frac{P_{\mathrm{ep}}-1}{P_{\mathrm{ep}}}$$

**Example:**

```python
import torch
torch.manual_seed(0); P, T, d = 4, 16, 8; q, k, v = (torch.randn(T, d) for _ in range(3)); n = T // P
ref = torch.softmax(q @ k.T / d ** 0.5, -1) @ v; out = []
for r in range(P):  # rank r holds query chunk r; KV chunks arrive around the ring
    m, l, o = torch.full((n, 1), -float("inf")), torch.zeros(n, 1), torch.zeros(n, d)
    for step in range(P):
        j = (r - step) % P; kj, vj = k[j * n:(j + 1) * n], v[j * n:(j + 1) * n]; s = q[r * n:(r + 1) * n] @ kj.T / d ** 0.5
        m2 = torch.maximum(m, s.amax(-1, keepdim=True)); a = torch.exp(m - m2); p = torch.exp(s - m2)
        l, o, m = l * a + p.sum(-1, keepdim=True), o * a + p @ vj, m2
    out.append(o / l)
print(torch.allclose(torch.cat(out), ref, atol=1e-5), 2 * n * d * 4 * (P - 1))  # True 768
print([sum(c + 1 for c in (2 * r, 2 * r + 1)) for r in range(P)], [sum(c + 1 for c in (r, 2 * P - 1 - r)) for r in range(P)])  # [3, 7, 11, 15] [9, 9, 9, 9]
```

**Gotchas & Edge Cases:**

- **Exactness comes from merging with logsumexp:** the ring result matches full attention (`True`) only because each chunk returns its running $(m,\ell)$ or $L_j$; a kernel that returns just a normalized $O_j$ without $L_j$ cannot be merged. See [Tiling and Online Softmax](flashattention.md#tiling-and-online-softmax).
- **Causal masks unbalance a contiguous split:** with $P=4$ the work per rank (in half-chunk units) is 3, 7, 11, 15, so the last rank is 5x the first; splitting into $2P$ chunks and giving rank $r$ chunks $r$ and $2P-1-r$ equalizes it to 9 each (the zig-zag layout used for causal CP).
- **Overlap needs enough compute per chunk:** each step computes $\propto (T/P)^2 d$ while transferring $\propto (T/P)\,d$ bytes, so ring CP hides communication only when $T/P$ is large enough for the link; at short chunks the ring is latency-bound.
- **RoPE positions are global:** each rank must use position ids of its chunk (offset by $rT/P$), not $0..T/P-1$, and document or sliding-window masks must be sliced consistently; see [Rotary Position Embedding](../03_transformers/embeddings_positional.md#rotary-position-embedding).
- **Ulysses versus ring:** Ulysses-style CP uses AllToAll to switch from sequence-sharded to head-sharded layout, so its degree is capped by the number of (KV) heads; ring has no head limit but needs $P-1$ sequential steps. Hybrids combine them.
- **GQA shrinks ring traffic:** the ring moves KV, so fewer KV heads cut bytes proportionally; see [MQA and GQA](../03_transformers/attention.md#mqa-and-gqa).
- **Expert parallelism = two AllToAlls per MoE layer in forward and two in backward:** dispatch tokens to expert ranks, then combine; the fraction $\frac{P_{\mathrm{ep}}-1}{P_{\mathrm{ep}}}$ crosses ranks under uniform routing, and skewed routing makes the slowest expert rank the straggler. Capacity limits and token dropping are covered in [Capacity Factor and Token Dropping](../03_transformers/moe.md#capacity-factor-and-token-dropping).
- **Experts have their own data-parallel group:** expert parameters are not replicated across the whole DP group, so their gradients average only over the smaller expert-data-parallel group; using the full DP group over-scales them.
- **Load balance drives system efficiency:** routing collapse leaves some expert ranks idle while others overflow; see [Load Balancing and Routing Collapse](../03_transformers/moe.md#load-balancing-and-routing-collapse).

**See:** [Sparse Mixture of Experts](../03_transformers/moe.md#sparse-mixture-of-experts) · [Top-K and Noisy Top-K Routing](../03_transformers/moe.md#top-k-and-noisy-top-k-routing) · [Fine-Grained and Shared Experts](../03_transformers/moe.md#fine-grained-and-shared-experts) · [Causal and Padding Masks](../03_transformers/attention.md#causal-and-padding-masks) · [FlashAttention Forward and Recomputation Backward](flashattention.md#flashattention-forward-and-recomputation-backward) · **Learn more:** [Ring Attention](https://arxiv.org/abs/2310.01889) · [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)

---

### 3D-to-5D Parallelism Composition

**What:** Large runs multiply parallel axes: tensor ($t$), context ($c$), pipeline ($p$) and data ($P_{\mathrm{dp}}$) degrees, with expert parallelism carved from them for MoE. Their product equals the world size, and axes are mapped so the most communication-hungry one (TP) occupies the fastest links and the least (DP, PP) crosses nodes.

**Why/When:** Planning any run beyond a single node, as in HG's TP + CP + PP + FSDP recipe for Llama 3 405B at 38–43% MFU.

**Key eq:**

$$P_{\mathrm{world}}=t\cdot c\cdot p\cdot P_{\mathrm{dp}},\qquad \mathrm{rank}=\mathrm{pp}\,(t\,c\,P_{\mathrm{dp}})+\mathrm{dp}\,(t\,c)+\mathrm{cp}\,t+\mathrm{tp}$$

$$\mathrm{mem}_{\mathrm{states}}\approx\frac{4\Psi+12\Psi/P_{\mathrm{dp}}}{t\cdot p}\ \ \text{bytes (ZeRO-1 over DP)},\qquad B_{\mathrm{global}}=B_{\mathrm{micro}}\cdot k_{\mathrm{accum}}\cdot P_{\mathrm{dp}}$$

**Example:**

```python
tp, cp, dp, pp = 8, 2, 2, 2; world = tp * cp * dp * pp  # tp varies fastest so TP groups stay inside an 8-GPU node
def coords(r): return dict(tp=r % tp, cp=r // tp % cp, dp=r // (tp * cp) % dp, pp=r // (tp * cp * dp))
r = 13; c = coords(r); grp = lambda ax, st, n: [r + (i - c[ax]) * st for i in range(n)]
print(world, c)  # 64 {'tp': 5, 'cp': 1, 'dp': 0, 'pp': 0}
print(grp('tp', 1, tp), {x // 8 for x in grp('tp', 1, tp)})  # [8, 9, 10, 11, 12, 13, 14, 15] {1}
print(grp('cp', tp, cp), grp('dp', tp * cp, dp), grp('pp', tp * cp * dp, pp))  # [5, 13] [13, 29] [13, 45]
```

**Gotchas & Edge Cases:**

- **The product is the constraint:** $t\cdot c\cdot p\cdot P_{\mathrm{dp}}=64$ above; changing one degree forces another. Only $P_{\mathrm{dp}}$ adds to the global batch, so counting the world size as the data-parallel degree overstates $B_{\mathrm{global}}$ by $t\,c\,p$.
- **Rank order is a convention:** this example orders tp, cp, dp, pp from fastest to slowest (rank 13 has TP group 8–15 on node 1, and its PP peer 45 is on another node). Frameworks differ (Megatron's default is tp-cp-ep-dp-pp); a mismatch between launcher and checkpoint layout breaks resharding. Use `init_device_mesh` rather than hand-computed ranks.
- **HG's decision flow:** DDP if the model fits on one GPU, FSDP if it fits on a node with sharding, TP intra-node plus FSDP inter-node next, and PP only as the last resort. Skipping steps adds complexity and bubbles for nothing.
- **State memory under 3D:** for $\Psi=70\times 10^9$, $t=8$, $p=2$, $P_{\mathrm{dp}}=2$ the formula gives 43.75 GB of model states per GPU before activations; ZeRO-3 over DP lowers it further but re-gathers parameters for every micro-batch under PP, so pipeline recipes commonly pair PP with ZeRO-1/2.
- **Ballpark overheads (HG):** DP/DDP 5–10%, FSDP 10–20%, TP 12–18% within a node, PP 15–30%; they compound, which is why MFU falls as parallelism grows.
- **Placement is a performance bug source:** random node assignment on a 512-GPU cluster can cost 2–3x through congestion (HG); request contiguous blocks or rail-aligned placement so the DP and PP groups sit on short paths.
- **5D means more groups, not more speed:** adding CP or EP creates extra communicators and AllToAll traffic; enable each axis only when a memory or sequence-length wall forces it, and profile after each addition.
- **SP rides on TP, CP does not:** sequence parallelism reuses the TP group at no extra volume; context parallelism is an independent axis with its own ring or AllToAll; see [Tensor Parallelism and Sequence Parallelism](#tensor-parallelism-and-sequence-parallelism).
- **Cross-datacenter alternative:** DiLoCo replaces per-step gradient sync with periodic outer updates; HG reports about two orders of magnitude less bandwidth than elastic data parallelism for a 12B model across four regions. It trades exact synchronous SGD semantics for tolerance of slow links.

**See:** [Data Parallelism and DDP](#data-parallelism-and-ddp) · [ZeRO and FSDP Sharding](#zero-and-fsdp-sharding) · [Pipeline Parallelism and Bubble Schedules](#pipeline-parallelism-and-bubble-schedules) · [Context, Ring, and Expert Parallelism](#context-ring-and-expert-parallelism) · [GPU Interconnects and Topology](gpu_fundamentals.md#gpu-interconnects-and-topology) · [Four-Model Memory Footprint and Placement](../07_rl_for_llms/rl_training_systems.md#four-model-memory-footprint-and-placement) · **Learn more:** [Megatron 3D / interleaved PP](https://arxiv.org/abs/2104.04473) · [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)

---

### MFU, Activation Checkpointing, and Fault Tolerance

**What:** Model FLOPs Utilization divides useful training FLOPs, about $6N$ per token for $N$ parameters, by hardware peak. Hardware FLOPs Utilization also counts recomputation, giving $8N$ with full activation checkpointing. Checkpointing trades one extra forward pass for activation memory; periodic sharded checkpoints bound the work lost to inevitable failures.

**Why/When:** Judging whether a cluster is efficient (HG targets MFU above 40%, below 30% needs profiling), picking checkpoint policies, and sizing save intervals for multi-day runs.

**Key eq:**

$$\mathrm{MFU}=\frac{6N\,R_{\mathrm{tok}}}{F_{\mathrm{peak}}},\qquad \mathrm{HFU}=\frac{8N\,R_{\mathrm{tok}}}{F_{\mathrm{peak}}}\ \ (\text{full recompute}),\qquad R_{\mathrm{tok}}=\text{tokens per second}$$

$$\tau_{\mathrm{ckpt}}^{\ast}\approx\sqrt{2\,\delta\,\mathrm{MTBF}},\qquad \mathrm{MTBF}_{\mathrm{cluster}}\approx\frac{\mathrm{MTBF}_{\mathrm{GPU}}}{N_{\mathrm{gpu}}}\qquad (\delta=\text{checkpoint write time})$$

**Example:**

```python
import math
N, tok_s, peak = 70e9, 1.9e6, 2000 * 990e12  # parameters, tokens/s, 2000 GPUs at 990 TFLOPS dense BF16
mfu, hfu = tok_s * 6 * N / peak, tok_s * 8 * N / peak
print(round(mfu, 4), round(hfu, 4))  # 0.403 0.5374
mtbf, save = 10000 / 512, 30  # hours per 512 GPUs at 10,000 h each; seconds per checkpoint write
tau = math.sqrt(2 * save * mtbf * 3600)
print(round(mtbf, 2), round(tau / 60, 1), round(save / tau, 4))  # 19.53 34.2 0.0146
```

**Gotchas & Edge Cases:**

- **MFU versus HFU:** the same run reports 0.403 MFU or 0.5374 HFU, a factor $8/6=1.33$, once full recomputation is counted. Always say which; MFU is the cross-run comparable one because it ignores how memory was saved.
- **$6N$ is an approximation:** it omits the attention term $12\,n_{\mathrm{layers}}\,d\,T$ per token that HG adds, and causal masking halves the useful attention FLOPs; see [Parameter and FLOP Accounting](../03_transformers/transformer_block.md#parameter-and-flop-accounting). Use the same accounting when comparing papers.
- **Peak must be dense:** 990 TFLOPS is H100 SXM dense BF16; datasheet figures that include 2:4 sparsity are 2x higher and halve the apparent MFU. HG's reference points: MPT-7B 64% on A100, Llama 3 405B 38–43% on 8K–16K H100, PaLM-540B 46%.
- **Full checkpointing costs about one forward pass:** HG quotes roughly 33% extra compute for roughly 60% less activation memory. Selective checkpointing recomputes only cheap-to-recompute, memory-heavy pieces (attention internals); fused attention already recomputes its own tiles, so avoid wrapping it again (see [FlashAttention Forward and Recomputation Backward](flashattention.md#flashattention-forward-and-recomputation-backward)).
- **`use_reentrant` and RNG:** prefer `torch.utils.checkpoint` with `use_reentrant=False`; recomputation must replay the same dropout masks, so `preserve_rng_state` should stay on, and any non-deterministic op in the segment changes recomputed activations.
- **Cluster MTBF shrinks with size:** 10,000 / 512 is 19.53 hours between failures; HG cites Meta A100 jobs on 1,024 GPUs failing about every 8 hours, so measured rates (software and network included) can be worse than the hardware estimate.
- **Young–Daly interval:** with a 30 s write and MTBF 19.53 h, $\tau_{\mathrm{ckpt}}^{\ast}=34.2$ minutes and the save overhead is $\delta/\tau_{\mathrm{ckpt}}=0.0146$ (1.46%); the expected loss per failure is about $\tau_{\mathrm{ckpt}}/2$. A faster (async) write moves $\tau_{\mathrm{ckpt}}^{\ast}$ down and the overhead down with it.
- **Use sharded, resharding-capable checkpoints:** `torch.distributed.checkpoint` writes per-rank shards in parallel and can load into a different world size or parallelism layout; a full `state_dict` gathered on rank 0 becomes a memory and time bottleneck at scale. Save optimizer state, scheduler, RNG, step and the data-loader position, or resumption repeats or skips data.
- **Detection and elasticity:** NCCL watchdog timeouts, GPU health checks, hot spares and elastic restarts shorten recovery; stragglers (one slow GPU or link) lower MFU without any error, so log per-rank step times and communication time.
- **Goodput is not MFU:** MFU ignores downtime; HG reports a decoupled DiLoCo run holding about 88% goodput under heavy simulated failures versus 58% for elastic data parallelism, at the price of different update semantics.

**See:** [Parameter and FLOP Accounting](../03_transformers/transformer_block.md#parameter-and-flop-accounting) · [Gradient Clipping and Mixed Precision](../02_deep_learning/optimizers.md#gradient-clipping-and-mixed-precision) · [FlashAttention Forward and Recomputation Backward](flashattention.md#flashattention-forward-and-recomputation-backward) · [Pipeline Parallelism and Bubble Schedules](#pipeline-parallelism-and-bubble-schedules) · [Pretraining Instabilities and Loss Spikes](../04_llm_training/pretraining_scaling.md#pretraining-instabilities-and-loss-spikes) · **Learn more:** [torch.utils.checkpoint](https://docs.pytorch.org/docs/stable/utils/checkpoint.html) · [torch.distributed.checkpoint](https://docs.pytorch.org/docs/stable/distributed/checkpoint.html) · [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)
