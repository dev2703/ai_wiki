# GPU Fundamentals
> Scope: GPU SM execution model, HBM/SRAM memory hierarchy, roofline arithmetic intensity, Tensor Cores and low-precision MMA, and NVLink/InfiniBand interconnects · **Related:** [inference_serving.md](inference_serving.md) · [flashattention.md](flashattention.md) · [distributed_training.md](distributed_training.md) · [03_transformers/transformer_block.md](../03_transformers/transformer_block.md) · **Source:** HG Part I + broader LLM systems

### GPU Architecture and Execution Model

**What:** Throughput-oriented parallel processors built from Streaming Multiprocessors (SMs) executing thousands of lightweight threads in 32-thread **warps** under Single Instruction, Multiple Threads (SIMT). Unlike latency-optimized CPUs with deep out-of-order pipelines and large caches, GPUs hide memory latency by rapidly switching between many resident warps sharing each SM's register file, shared memory, CUDA cores, and Tensor Cores.

**Why/When:** Explains why dense transformer matmuls and attention saturate GPUs while branch-heavy Python loops, tiny batch sizes, and uncoalesced irregular gathers stall execution.

**Key eq:** Active warps per SM $W_{\mathrm{active}}$ bounded by max warps $W_{\mathrm{max/SM}}$, 32-bit registers $R_{\mathrm{SM}}$ (`65,536` on A100; $r_{\mathrm{thr}}$ per thread), and shared memory $S_{\mathrm{SM}}$ ($S_{\mathrm{block}}$ and $w_{\mathrm{block}}$ warps per block):

$$
\text{Occupancy} = \frac{W_{\mathrm{active}}}{W_{\mathrm{max/SM}}}, \qquad W_{\mathrm{active}} \le \min\bigl(W_{\mathrm{max/SM}},\, \lfloor R_{\mathrm{SM}} / (32 r_{\mathrm{thr}}) \rfloor,\, \lfloor S_{\mathrm{SM}} / S_{\mathrm{block}} \rfloor \cdot w_{\mathrm{block}}\bigr)
$$

**Example:**

```python
sm_a100, tc_per_sm, max_thr, max_regs = 108, 4, 2048, 65536
warp, block = 32, 256
for r in (32, 64, 128):
    thr = min(max_thr, (max_regs // (r * warp)) * warp)
    warps = thr // warp
    print(f"regs={r}: thr={thr}, warps={warps}, occ={round(warps / (max_thr // warp), 4)}")
print(f"A100 TCs={sm_a100 * tc_per_sm}, blocks/SM={max_thr // block}")  # TCs=432, blocks/SM=8
print(f"H100 133 blocks -> 2 waves, last wave={round(1 / 132, 4)}")  # last wave=0.0076
# regs=32: thr=2048, warps=64, occ=1.0 | regs=64: 1024, 32, 0.5 | regs=128: 512, 16, 0.25
```

**Gotchas & Edge Cases:**

- **SIMT warp divergence serializes branches:** When threads within one 32-thread warp take different `if/else` paths, the hardware executes both branches sequentially with predication masks, halving throughput. Keep control flow uniform across warps (for example, mask outputs instead of branching per token).
- **Register spilling collapses throughput:** Using more registers per thread than fit in the SM register file spills excess values to thread-local memory backed by L1/L2/HBM, adding hundreds of cycles of latency. Reduce live variables or cap register count only after verifying spill bytes stay at zero in profiler output.
- **Maximum occupancy is not always fastest:** Tiled GEMMs and FlashAttention intentionally run at moderate occupancy (`25–50%`) to give each thread block larger register tiles and more shared memory, maximizing data reuse. Chase achieved FLOPs/s or bandwidth, not raw occupancy.
- **Wave quantization wastes an entire SM wave:** A grid of `133` equal-work thread blocks on a `132`-SM H100 (at 1 resident block/SM) runs two waves where the second wave utilizes only `1/132 = 0.76%` of the chip, nearly doubling kernel time. Size tiles or use persistent kernels/Split-K to fill SMs evenly.
- **Block size not a multiple of 32 wastes lanes:** Launching `40` threads per block allocates two full warps (`64` lanes) and leaves `24` lanes permanently masked off. Always choose block sizes that are multiples of `32` (typically `128`, `256`, or `512`).
- **Kernel launch latency dominates tiny kernels:** Each CUDA launch incurs microseconds of CPU/driver overhead; launching hundreds of small unfused ops in eager PyTorch leaves SMs idle between kernels. Fuse ops with `torch.compile`/Triton or capture static decode loops in CUDA graphs.
- **Thread-block clusters and asynchronous execution:** Newer architectures (Hopper H100, `132` SMs; Blackwell B200, `148` SMs per HG Table 2.3) add hardware cluster synchronization, TMA engines, and warp-specialized producer/consumer roles. Naive ports tuned for Ampere A100 (`108` SMs) often underutilize newer SMs.

**See:** [GPU Memory Hierarchy and Bandwidth](#gpu-memory-hierarchy-and-bandwidth) · [Tensor Cores and Low-Precision MMA](#tensor-cores-and-low-precision-mma) · [Matrix Multiplication and Transpose](../00_math/linear_algebra.md#matrix-multiplication-and-transpose) · [Tiling and Online Softmax](flashattention.md#tiling-and-online-softmax) · **Learn more:** [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html)

---

### GPU Memory Hierarchy and Bandwidth

**What:** Tiered storage trading capacity for latency and bandwidth, spanning 1-cycle per-thread registers, explicitly managed on-chip SRAM (shared memory), shared L2 cache, stacked on-package HBM (VRAM), host CPU DRAM over PCIe, and NVMe SSDs. Moving data up the hierarchy costs order-of-magnitude bandwidth drops at each step, making data movement—not arithmetic—the primary bottleneck for most LLM kernels.

**Why/When:** Governs FlashAttention tiling in SRAM, KV cache residency in HBM, optimizer/parameter offloading to CPU DRAM, and why weight quantization accelerates memory-bound decoding.

**Key eq:** Effective transfer time with A100 80GB tiers (HG p.136): registers ~`256 KB/SM` (`>100 TB/s`, `1` cycle), shared SRAM `164 KB/SM` (~`19 TB/s`, ~`20` cycles), L2 `40 MB` (~`5 TB/s`, ~`200` cycles), HBM2e `80 GB` (`2.0 TB/s` peak, ~`400 ns`), CPU DRAM via PCIe Gen4 (~`25–32 GB/s`/dir, ~`10` µs), NVMe (~`7 GB/s`, ~`100` µs):

$$
t_{\mathrm{mem}} = \frac{\text{Bytes}}{B_{\mathrm{eff}}} + t_{\mathrm{lat}}, \qquad B_{\mathrm{eff}} = \rho_{\mathrm{BW}} \cdot B_{\mathrm{peak}} \quad (\rho_{\mathrm{BW}} \approx 0.70\text{–}0.85 \text{ sustained})
$$

**Example:**

```python
model_gb = 70e9 * 2 / 1e9  # 140.0 GB (70B BF16 decimal GB)
bws = {
    "HBM3_peak": 3350.0, "HBM3_80pct": 3350.0 * 0.80,
    "HBM2e_peak": 2000.0, "HBM2e_80pct": 2000.0 * 0.80,
    "PCIe5_unidir": 64.0, "PCIe4_unidir": 32.0, "NVMe_seq": 7.0,
}
print({k: round(model_gb / v * 1e3, 2) for k, v in bws.items()})
# {'HBM3_peak': 41.79, 'HBM3_80pct': 52.24, 'HBM2e_peak': 70.0,
#  'HBM2e_80pct': 87.5, 'PCIe5_unidir': 2187.5,
#  'PCIe4_unidir': 4375.0, 'NVMe_seq': 20000.0}
```

**Gotchas & Edge Cases:**

- **Peak pin bandwidth is not sustained STREAM bandwidth:** Datasheets quote theoretical pin bandwidth (`2.0 TB/s` A100 HBM2e, `3.35 TB/s` H100 HBM3, `4.8 TB/s` H200, `8.0 TB/s` B200 per HG Table 2.2), whereas real STREAM Triad and well-tuned kernels typically sustain `~70–85%` due to refresh, ECC, and turn-around overhead. Always budget against measured sustained bandwidth.
- **Shared-memory bank conflicts serialize SRAM accesses:** Shared memory splits into `32` 4-byte banks; when threads in a warp access distinct addresses mapping to the same bank (such as column strides of `32` floats), accesses serialize up to `32x`. Pad row strides by `+1` or apply XOR swizzling to remove conflicts.
- **Uncoalesced HBM loads multiply memory traffic:** Global memory serves `32`-byte sectors / `128`-byte cache lines. Strided or scattered loads force the SM to fetch full sectors while discarding unused bytes, cutting effective bandwidth by `4–32x`. Ensure consecutive threads read consecutive addresses.
- **L2 cache capacity caps weight reuse:** A100's `40 MB` L2 (`50 MB` on H100, `126 MB` on B200 per HG Table 2.3) holds hot small tensors, not a full 70B layer (`~1 GB`). Without L2-aware tile ordering (swizzling thread block IDs), streaming passes thrash L2 and force repeated HBM reads.
- **Unified L1/SRAM partition contention:** On A100 (`192 KB` combined, max `164 KB` shared) and H100 (`256 KB` combined), carving out maximum shared memory shrinks L1 data cache capacity, hurting kernels that rely on automatic L1 caching for irregular reads.
- **PCIe offloading hits a ~60× bandwidth cliff:** PCIe Gen4 x16 provides ~`32 GB/s` per direction (`64 GB/s` bidirectional; Gen5 doubles this), which is ~`60x` slower than A100 HBM2e (`2 TB/s`). Offloading weights/KV to CPU DRAM works only when transfer time hides behind long compute steps.
- **Pageable host memory breaks async DMA:** Calling `.to("cuda", non_blocking=True)` from regular pageable NumPy/PyTorch CPU tensors silently copies through a driver staging buffer synchronously. Pin CPU buffers with `pin_memory()` for true async PCIe DMA overlap.

**See:** [GPU Architecture and Execution Model](#gpu-architecture-and-execution-model) · [Arithmetic Intensity and Roofline Model](#arithmetic-intensity-and-roofline-model) · [KV Cache Mechanics and Memory Sizing](inference_serving.md#kv-cache-mechanics-and-memory-sizing) · [Standard Attention HBM Bottleneck](flashattention.md#standard-attention-hbm-bottleneck) · **Learn more:** [High Bandwidth Memory (Wikipedia)](https://en.wikipedia.org/wiki/High_Bandwidth_Memory) · [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html)

---

### Arithmetic Intensity and Roofline Model

**What:** Visual and analytical performance bound modeling attainable throughput as the minimum of peak compute $P_{\mathrm{peak}}$ and peak bandwidth $B_{\mathrm{peak}}$ times a kernel's **arithmetic intensity** $I = \mathrm{FLOPs}/\mathrm{Bytes}$. Kernels below the ridge point $I_{\mathrm{ridge}} = P_{\mathrm{peak}}/B_{\mathrm{peak}}$ are **memory-bandwidth-bound**; kernels above it are **compute-bound**.

**Why/When:** Diagnoses whether a transformer layer is limited by HBM bandwidth (decode, softmax, LayerNorm, unfused attention) or Tensor Core FLOPs (large-batch prefill, FFN GEMMs, FlashAttention).

**Key eq:** BF16 dense peaks (HG Table 2.2) give A100-80GB $I_{\mathrm{ridge}} = 312/2.0 = 156$ FLOP/B and H100 SXM $I_{\mathrm{ridge}} = 990/3.35 \approx 295.5$ FLOP/B:

$$
I = \frac{\mathrm{FLOPs}}{\mathrm{Bytes}_{\mathrm{HBM}}}, \qquad P_{\mathrm{att}} = \min\bigl(P_{\mathrm{peak}},\, I \cdot B_{\mathrm{peak}}\bigr), \qquad I_{\mathrm{ridge}} = \frac{P_{\mathrm{peak}}}{B_{\mathrm{peak}}}
$$

**Example:**

```python
print("ridge A100/H100:", round(312.0 / 2.0, 2), round(990.0 / 3.35, 2))
n, d, b = 4096, 128, 2  # single head BF16 (HG p.137-138)
flops = 4 * n * n * d
ai_std = flops / ((4 * n * d + 4 * n * n) * b)
ai_flash = flops / ((4 * n * d) * b)
print("attn AI std/ideal_flash:", round(ai_std, 2), round(ai_flash, 2))
K, N = 4096, 4096
print("GEMM AI by B:", {B: round(2 * B * K * N / ((B * K + K * N + B * N) * b), 2) for B in (1, 16, 128, 512)})
# ridge A100/H100: 156.0 295.52
# attn AI std/ideal_flash: 62.06 2048.0
# GEMM AI by B: {1: 1.0, 16: 15.88, 128: 120.47, 512: 409.6}
```

**Gotchas & Edge Cases:**

- **Mixing 2:4 sparse TFLOPs with dense workloads doubles the ridge point:** Using a sparse headline spec (`~1980 TF` instead of `990 TF` dense BF16 on H100) falsely doubles $I_{\mathrm{ridge}}$ to `~591` FLOP/B and makes healthy compute-bound kernels look half-utilized. Match dense/sparse and precision exactly.
- **Effective ridge point rises when memory bandwidth is below pin peak:** If sustained bandwidth is `80%` of datasheet peak while achievable compute is `90%`, the practical ridge shifts from `156` to `~176` FLOP/B on A100. Plot empirical ceilings alongside theoretical ones.
- **Logical bytes ignore cache hits and write-back traffic:** Counting only input/output tensor sizes misses L2 reuse (overstating HBM bytes) and misses spilled registers, atomic read-modify-writes, or intermediate tensors materialized by eager PyTorch. Measure actual DRAM traffic with hardware counters (Nsight Compute).
- **SI (`TB/s`) vs binary (`TiB/s`) unit mismatch (~10% error):** `1 TiB = 1.0995 TB`. Dividing FLOPs ($10^{12}$) by bytes in GiB ($2^{30}$) skews arithmetic intensity and roofline placement by ~`7–10%`. Use SI consistently for rates (`TB/s`, `TFLOP/s`).
- **Elementwise and norm kernels are always memory-bound:** Ops like RMSNorm, SiLU, residual adds, and softmax do `~1–5` FLOPs per element read/written ($I \lt 1$ FLOP/B in FP16/BF16). Faster Tensor Cores yield zero speedup; only kernel fusion cuts HBM round-trips.
- **Large-matrix GEMMs still turn memory-bound at tiny batch sizes:** For BF16 weights, $I_{\mathrm{GEMM}} \approx B$ FLOP/B as $B \ll K, N$ (above: `B=1 -> 1.0`, `B=16 -> 15.88`, `B=512 -> 409.6`). Only batching past $I_{\mathrm{ridge}}$ saturates Tensor Cores.
- **Fusion raises arithmetic intensity without reducing FLOPs:** Unfused attention (`n=4096, d=128`, BF16) reads/writes the $n \times n$ matrix four times, yielding `62.06` FLOP/B (bound on A100). Tiled FlashAttention keeps tiles in SRAM, leaving ideal HBM traffic at $4nd \cdot 2$ bytes and raising AI toward `2048` FLOP/B (real traffic $\Theta(n^2 d^2 / M)$ due to block reloads, still far above the ridge).

**See:** [GPU Memory Hierarchy and Bandwidth](#gpu-memory-hierarchy-and-bandwidth) · [Prefill vs Decode Compute Characteristics](inference_serving.md#prefill-vs-decode-compute-characteristics) · [Standard Attention HBM Bottleneck](flashattention.md#standard-attention-hbm-bottleneck) · [Parameter and FLOP Accounting](../03_transformers/transformer_block.md#parameter-and-flop-accounting) · **Learn more:** [Roofline Model (Modal)](https://modal.com/gpu-glossary/perf/roofline-model) · [Roofline Model (Wikipedia)](https://en.wikipedia.org/wiki/Roofline_model)

---

### Tensor Cores and Low-Precision MMA

**What:** Dedicated matrix-multiply-accumulate (MMA) hardware units performing fused tile products $D = AB + C$ per cycle on low-precision inputs (FP16, BF16, TF32, FP8, INT8, FP4 on Blackwell) with higher-precision accumulation, delivering roughly an order of magnitude more FLOP/s than scalar FP32 CUDA cores.

**Why/When:** Supplies virtually all dense compute in transformer pretraining, fine-tuning, and prefill GEMMs/attention, while requiring aligned tensor shapes and careful scaling/accumulation precision.

**Key eq:** Volta executes `4x4x4` MMA (`64` FMAs/cycle); A100 3rd-gen runs `256` FP16/BF16 FMAs/cycle (`4` TCs/SM = `432` across `108` SMs); H100 adds `WGMMA` warpgroup tiles (e.g. `64x256x16`) with TMA (HG p.135, p.139):

$$
D_{m \times n} = A_{m \times k} B_{k \times n} + C_{m \times n}, \qquad \mathrm{FLOPs} = 2mnk, \qquad P_{\mathrm{2:4\,sparse}} = 2 \cdot P_{\mathrm{dense}}
$$

**Example:**

```python
import torch
torch.manual_seed(0)
a, w = torch.randn(4096), torch.randn(4096)
ref = (a.double() @ w.double()).item()
e_fp32 = abs((a @ w).item() - ref)
e_bf16_acc = abs((a.bfloat16().float() @ w.bfloat16().float()).item() - ref)
e_bf16_mat = abs((a.bfloat16() @ w.bfloat16()).float().item() - ref)
pad_frac = (50304 - 50257) / 50304
print(round(e_fp32, 6), round(e_bf16_acc, 4), round(e_bf16_mat, 4))
print("pad:", round(pad_frac, 4), "H100 dense/sparse TF:", (990, 1980))
# 9e-06 0.1173 0.1247
# pad: 0.0009 H100 dense/sparse TF: (990, 1980)
```

**Gotchas & Edge Cases:**

- **2:4 structured sparsity inflates datasheet TFLOPs by 2×:** NVIDIA specs frequently headline `2:4` sparse throughput (at most 2 nonzero values per 4 consecutive weights), e.g., ~`1980 TF` vs `990 TF` dense BF16 on H100 SXM. Unless weights are pruned and stored in sparse metadata format, always use the **dense** figure for MFU and roofline math.
- **Unaligned dimensions silently fall off fast MMA paths:** Tensor Cores achieve peak efficiency when matmul dimensions (`M, N, K`) are multiples of `8` (FP16/BF16) or `16` (FP8/INT8), and often `64/128` for best tile packing. Padding GPT-2's `vocab_size=50257` to `50304` adds only `0.09%` entries while unlocking aligned GEMMs.
- **Low-precision accumulation drifts on long inner dimensions:** Standard BF16/FP16 MMA accumulates into FP32 to avoid rounding collapse across large `K`. Selecting FP16 accumulation or Hopper FP8 reduced-precision internal accumulation saves area/power but can degrade accuracy on outlier-heavy activations or long sums.
- **TF32 silently truncates FP32 matmuls:** When `torch.backends.cuda.matmul.allow_tf32 = True` (newer API: `fp32_precision = "tf32"`), FP32 inputs are rounded to 10-bit mantissa (FP16 precision, FP32 range) inside Tensor Cores. Great for speed in training, surprising when comparing unit tests against `float64` or CPU reference math.
- **FP8 lacks headroom without explicit scaling:** FP8 E4M3 caps out at `448` with no `inf` representation (E5M2 reaches `57344` with only 2 mantissa bits). Without per-tensor, per-token, or blockwise scale factors, activations either saturate or flush to zero.
- **Small-batch decode wastes Tensor Core hardware:** Matrix-vector products (`M=1`) leave nearly all MMA tile rows idle and are strictly HBM-bandwidth-bound. Tensor Cores only pay off once batch size or prefill length fills the MMA tile and pushes AI past $I_{\mathrm{ridge}}$.
- **BF16 has coarse mantissa despite FP32 exponent range:** With only `7` mantissa bits (`eps = 2^-7 = 0.0078125`), tiny optimizer updates like `lr * grad = 1e-7` vanish into unit-magnitude BF16 weights. Keep FP32 master weights and optimizer states even when running BF16 Tensor Core matmuls.
- **Async WGMMA/TMA requires warp-group scheduling:** On Hopper, peak FP8/BF16 Tensor Core speed requires 4-warp (`128`-thread) warpgroup instructions (`WGMMA`) overlapped with asynchronous TMA loads and explicit shared-memory barriers; scalar `ldmatrix` loops cap well below peak.

**See:** [GPU Architecture and Execution Model](#gpu-architecture-and-execution-model) · [Arithmetic Intensity and Roofline Model](#arithmetic-intensity-and-roofline-model) · [Gradient Clipping and Mixed Precision](../02_deep_learning/optimizers.md#gradient-clipping-and-mixed-precision) · [FlashAttention-2, 3, and 4 Evolution](flashattention.md#flashattention-2-3-and-4-evolution) · **Learn more:** [Tensor Core (Modal)](https://modal.com/gpu-glossary/device-hardware/tensor-core) · [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html)

---

### GPU Interconnects and Topology

**What:** Multi-tier communication fabrics linking GPUs within a server (PCIe host bus, NVLink point-to-point links, and full-bisection NVSwitch) and across servers (InfiniBand with GPUDirect RDMA in fat-tree and rail-optimized topologies). Interconnect bandwidth and latency directly determine which parallelism strategy (TP, PP, DP, EP) scales efficiently.

**Why/When:** Sizes intra-node tensor parallelism (NVLink required), inter-node data/pipeline parallelism (InfiniBand), CPU offload pipelines (PCIe), and KV cache transfer in disaggregated serving.

**Key eq:** NVLink quotes **total bidirectional** BW/chip (NVLink 3 A100: `600 GB/s`, NVLink 4 H100: `900 GB/s`, NVLink 5 B200: `1800 GB/s`); IB NDR `400 Gb/s` = `50 GB/s` **unidirectional**/port (HG pp.140–141):

$$
B_{\mathrm{bidi}} = 2 \cdot B_{\mathrm{unidir}}, \qquad V_{\mathrm{ring}} = 2 \frac{N - 1}{N} M, \qquad N_{\mathrm{nodes,fat\text{-}tree}} = \frac{k^3}{4}
$$

**Example:**

```python
grad_gb = 70e9 * 2 / 1e9  # 140.0 GB BF16 gradients (HG p.141)
N = 64  # 8 nodes x 8 GPUs
vol_ring_gb = 2 * (N - 1) / N * grad_gb
bw_node_ndr = 8 * 50.0  # 8 x 400Gb/s = 400 GB/s unidir/node
t_ndr = vol_ring_gb / bw_node_ndr
ring_eff_8 = 8 / (2 * (8 - 1))
print(f"vol={round(vol_ring_gb, 2)}GB, NDR={round(t_ndr, 4)}s, ring8={round(ring_eff_8, 4)}")
print(f"fat_tree={64**3 // 4}, NV4/PCIe4={round(900 / 64, 2)}x, NV4_unidir={900 // 2}")
# vol=275.62GB, NDR=0.6891s, ring8=0.5714
# fat_tree=65536, NV4/PCIe4=14.06x, NV4_unidir=450
```

**Gotchas & Edge Cases:**

- **Unidirectional vs bidirectional specs differ by 2×:** NVLink 4 on H100 is `900 GB/s` **total bidirectional** (`450 GB/s` each direction across `18` links at `50 GB/s` bidi each), whereas InfiniBand NDR `400 Gb/s` is `50 GB/s` **unidirectional** per port (`100 GB/s` bidirectional). Never divide a one-way transfer size by a bidirectional figure—that silently halves estimated transfer time.
- **Bits (`Gb/s`) vs bytes (`GB/s`) differ by 8×:** Network vendors market `400 Gb/s` NDR or `200 Gb/s` HDR in gigabits, while tensors are sized in bytes (`400 / 8 = 50 GB/s` raw, slightly less after framing/protocol overhead). Verify units before computing collective time.
- **PCIe fallback destroys tensor parallelism:** PCIe Gen4 x16 (`32 GB/s` unidir, `64 GB/s` bidi) is `14.06x` slower than NVLink 4 (`900 GB/s` bidi). Running per-layer TP AllReduces across PCIe (or over Ethernet/IB) stalls every transformer block on communication. Restrict TP to NVLink domains (`TP <= 8` on a DGX H100).
- **Ring AllReduce bus factor vs in-network reduction:** The $2(P-1)/P$ factor is the bandwidth-optimal lower bound for peer-to-peer ring AllReduce ($8/14 = 0.5714 \times B_{\mathrm{link}}$ algbw at $P=8$) and still applies on NVSwitch alone. Only in-network reduction (NVLS/SHARP) beats it, sending each byte roughly once.
- **Non-rail-optimized topology creates rack bottlenecks:** Rail-optimized clusters wire GPU `i` of every node to the same leaf switch so AllReduce drives all `8` NICs simultaneously (`400 GB/s`/node on NDR). Random cross-rail placement funnels traffic through oversubscribed spine links, causing congestion and tail latency spikes.
- **Small-message collectives are latency-bound, not bandwidth-bound:** InfiniBand NDR latency is ~`1–2` µs (vs tens of µs for TCP/IP). Synchronizing tiny scalars or per-layer TP activations at batch size `1` hits link round-trip latency and switch hops long before saturating `50 GB/s`.
- **Missing GPUDirect RDMA doubles PCIe traffic:** Without GPUDirect RDMA (`HBM -> NIC -> network -> NIC -> HBM`), inter-node transfers bounce through CPU DRAM, consuming host memory bandwidth and adding PCIe copies and CPU scheduling jitter.
- **NUMA / PCIe switch affinity skews multi-GPU hosts:** Placing a GPU and its assigned IB NIC on different CPU sockets forces transfers across the slower inter-socket link (UPI/xGMI). Pin NIC-to-GPU affinity and CPU worker threads to matching NUMA nodes (check with `nvidia-smi topo -m`).

**See:** [GPU Memory Hierarchy and Bandwidth](#gpu-memory-hierarchy-and-bandwidth) · [Disaggregated Serving and Latency SLAs](inference_serving.md#disaggregated-serving-and-latency-slas) · [Collective Communication Primitives](distributed_training.md#collective-communication-primitives) · [Tensor Parallelism and Sequence Parallelism](distributed_training.md#tensor-parallelism-and-sequence-parallelism) · **Learn more:** [NVLink (Wikipedia)](https://en.wikipedia.org/wiki/NVLink) · [InfiniBand (Wikipedia)](https://en.wikipedia.org/wiki/InfiniBand)
