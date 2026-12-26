# LLM Systems: GPU, Kernels, Serving & Distributed Training (`05_llm_systems/`)

> Scope: GPU microarchitecture & roofline math, FlashAttention-1/2/3/4 & FlexAttention, KV cache & vLLM-style serving, speculative decoding, and collective/3D–5D distributed training. · **Prereqs:** [00_math/README.md](../00_math/README.md) · [02_deep_learning/README.md](../02_deep_learning/README.md) · [03_transformers/README.md](../03_transformers/README.md) · [04_llm_training/README.md](../04_llm_training/README.md) · **Style Guide:** [STYLE.md](../STYLE.md) · **Source:** HG Part I–II + broader LLM systems

## How These Topics Connect

```mermaid
flowchart LR
    GPU["gpu_fundamentals.md<br/>SM, HBM/SRAM, Roofline, NVLink"]
    FA["flashattention.md<br/>Tiling, Online Softmax, FA-1..4"]
    SRV["inference_serving.md<br/>KV Cache, PagedAttn, Prefill/Decode"]
    SPEC["speculative_decoding.md<br/>Rejection Sample, Medusa, EAGLE"]
    DIST["distributed_training.md<br/>NCCL, ZeRO/FSDP, TP/PP/CP/EP"]

    GPU -->|"SRAM vs HBM gap"| FA
    GPU -->|"Bandwidth & Tensor Cores"| SRV
    GPU -->|"NVLink vs IB topology"| DIST
    FA -->|"Fused paged / varlen attn"| SRV
    SRV -->|"Memory-bound decode"| SPEC
    FA -->|"Activation memory"| DIST
    SPEC -.->|"MTP / draft heads"| SRV
```

## Module Index & Locked Anchors

### [gpu_fundamentals.md](gpu_fundamentals.md)
[GPU Architecture and Execution Model](gpu_fundamentals.md#gpu-architecture-and-execution-model) · [GPU Memory Hierarchy and Bandwidth](gpu_fundamentals.md#gpu-memory-hierarchy-and-bandwidth) · [Arithmetic Intensity and Roofline Model](gpu_fundamentals.md#arithmetic-intensity-and-roofline-model) · [Tensor Cores and Low-Precision MMA](gpu_fundamentals.md#tensor-cores-and-low-precision-mma) · [GPU Interconnects and Topology](gpu_fundamentals.md#gpu-interconnects-and-topology)

### [flashattention.md](flashattention.md)
[Standard Attention HBM Bottleneck](flashattention.md#standard-attention-hbm-bottleneck) · [Tiling and Online Softmax](flashattention.md#tiling-and-online-softmax) · [FlashAttention Forward and Recomputation Backward](flashattention.md#flashattention-forward-and-recomputation-backward) · [FlashAttention-2, 3, and 4 Evolution](flashattention.md#flashattention-2-3-and-4-evolution) · [FlexAttention, Paged, and Sparse Kernels](flashattention.md#flexattention-paged-and-sparse-kernels)

### [inference_serving.md](inference_serving.md)
[KV Cache Mechanics and Memory Sizing](inference_serving.md#kv-cache-mechanics-and-memory-sizing) · [Prefill vs Decode Compute Characteristics](inference_serving.md#prefill-vs-decode-compute-characteristics) · [PagedAttention and Virtual KV Blocks](inference_serving.md#pagedattention-and-virtual-kv-blocks) · [Continuous Batching and Chunked Prefill](inference_serving.md#continuous-batching-and-chunked-prefill) · [Prefix Caching and RadixAttention](inference_serving.md#prefix-caching-and-radixattention) · [Disaggregated Serving and Latency SLAs](inference_serving.md#disaggregated-serving-and-latency-slas)

### [speculative_decoding.md](speculative_decoding.md)
[Lossless Speculative Decoding and Rejection Sampling](speculative_decoding.md#lossless-speculative-decoding-and-rejection-sampling) · [Acceptance Rate and Speedup Analysis](speculative_decoding.md#acceptance-rate-and-speedup-analysis) · [Draft Models, Medusa, EAGLE, and MTP](speculative_decoding.md#draft-models-medusa-eagle-and-mtp) · [N-Gram, Prompt Lookup, and Tree Verification](speculative_decoding.md#n-gram-prompt-lookup-and-tree-verification) · [Speculative Decoding in Production Serving](speculative_decoding.md#speculative-decoding-in-production-serving)

### [distributed_training.md](distributed_training.md)
[Collective Communication Primitives](distributed_training.md#collective-communication-primitives) · [Data Parallelism and DDP](distributed_training.md#data-parallelism-and-ddp) · [ZeRO and FSDP Sharding](distributed_training.md#zero-and-fsdp-sharding) · [Tensor Parallelism and Sequence Parallelism](distributed_training.md#tensor-parallelism-and-sequence-parallelism) · [Pipeline Parallelism and Bubble Schedules](distributed_training.md#pipeline-parallelism-and-bubble-schedules) · [Context, Ring, and Expert Parallelism](distributed_training.md#context-ring-and-expert-parallelism) · [3D-to-5D Parallelism Composition](distributed_training.md#3d-to-5d-parallelism-composition) · [MFU, Activation Checkpointing, and Fault Tolerance](distributed_training.md#mfu-activation-checkpointing-and-fault-tolerance)

---

## Cross-Cutting LLM Systems & Scaling Gotchas

- **Decode is memory-bandwidth bound, prefill is compute bound:** Single-token decode reads all weights + KV cache once per token (arithmetic intensity ~`1–2` FLOP/byte at `B=1`), so peak Tensor Core TFLOPs barely help until batch size climbs above the GPU's ridge point!
- **Peak datasheet specs $\neq$ achievable throughput:** Advertised TFLOPs often quote **2:4 structured sparsity** (2x dense!) and HBM numbers quote peak pin bandwidth rather than sustained `~70–85%` STREAM bandwidth. Verify dense vs sparse before computing roofline or MFU.
- **KV-cache bytes/token omits the factor of 2 or `n_kv`:** Per-token KV cache across all layers is $2 \cdot L \cdot n_{\mathrm{kv}} \cdot d_h \cdot b$ bytes (`K` **and** `V`), using `n_kv` (not `n_heads`) under GQA and `d_c + d_rope` (not `2 * n_kv * d_h`) under MLA.
- **FlashAttention saves HBM, NOT FLOPs:** Exact tiled online softmax eliminates $O(T^2)$ HBM materialization and round-trips, yet still performs $O(T^2 d)$ arithmetic — in fact backward recomputes `S` and `P` to avoid storing them!
- **Unfused softmax/attention masks silently kill FlashAttention:** Passing FP32 inputs, a float `attn_mask`, or an unsupported `head_dim > 256` disqualifies the flash backend. Memory-efficient keeps $O(T)$ workspace (a dense mask itself is ${O(T^2)}$). Only the math backend — also forced by `nn.MultiheadAttention(need_weights=True)` — materializes $S$.
- **Ring all-reduce bandwidth ≠ latency:** Ring all-reduce sends $2\frac{P-1}{P} M$ bytes per rank (bandwidth-optimal for huge tensors) with $2(P-1)$ latency hops; tiny gradient buckets or sync points across slow inter-node links are dominated by latency and stragglers.
- **ZeRO-3 / FSDP sharding adds `1.5x` comm volume vs DDP:** DDP communicates $2\Psi$ bytes/step (AllReduce); ZeRO-3 / FSDP Full-Shard communicates $3\Psi$ (AllGather forward + AllGather backward + ReduceScatter backward) — overlapping prefetch with compute is mandatory to avoid stalling.
- **MFU vs HFU confusion:** Model FLOPs Utilization (`6ND`) excludes activation checkpoint recomputation; Hardware FLOPs Utilization (`8ND`) includes it. Mixing the two makes recompute-heavy runs appear artificially faster!
- **Speculative decoding breaks exactness if you drop the residual fix:** Accepting when $u \le p/q$ alone is NOT lossless; on rejection you must resample from $\mathrm{norm}(\max(0, p - q))$ (and ensure draft and target share the exact tokenizer, chat template, and numerical precision/batch behavior).

**Learn more:** [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html) · [Roofline Model (Modal)](https://modal.com/gpu-glossary/perf/roofline-model) · [FlashAttention](https://arxiv.org/abs/2205.14135) · [vLLM PagedAttention](https://docs.vllm.ai/en/latest/design/paged_attention/) · [vLLM Speculative Decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/) · [Ultra-Scale Playbook (HF)](https://huggingface.co/spaces/nanotron/ultrascale-playbook) · [PyTorch FSDP](https://docs.pytorch.org/docs/stable/distributed/fsdp.html)
