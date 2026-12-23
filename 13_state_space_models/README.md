# State Space Models & Linear RNNs (`13_state_space_models/`)

> Scope: continuous-time SSMs, ZOH & bilinear discretization, recurrent/conv duality, HiPPO & S4/S4D, Mamba & Mamba-2 (SSD), parallel associative scan, recall limits, linear attention/DeltaNet/Gated DeltaNet/RWKV/RetNet, and Transformer-SSM hybrids. · **Prereqs:** [00_math/README.md](../00_math/README.md) · [02_deep_learning/README.md](../02_deep_learning/README.md) · [03_transformers/README.md](../03_transformers/README.md) · **Style Guide:** [STYLE.md](../STYLE.md)

## How These Topics Connect

```mermaid
flowchart LR
    SSM["ssm_foundations.md<br/>ODE, ZOH/Bilinear, HiPPO, S4"]
    MB["mamba.md<br/>Selection, Scan, SSD, Recall"]
    HYB["linear_rnns_hybrids.md<br/>Linear Attn, DeltaNet, Hybrids"]
    RNN["02_deep_learning/<br/>RNN, LSTM, GRU"]
    TR["03_transformers/<br/>Full Attn, GQA, MLA"]

    RNN -->|"Recurrence & gating"| SSM
    SSM -->|"Input-dependent B, C, dt"| MB
    SSM -->|"Kernelized recurrence"| HYB
    MB -->|"SSD matrix view"| HYB
    TR -->|"Interleaved full attn"| HYB
```

## Module Index & Locked Anchors

### [ssm_foundations.md](ssm_foundations.md)
[Continuous-Time Linear State Space Models](ssm_foundations.md#continuous-time-linear-state-space-models) · [Discretization with Zero-Order Hold and Bilinear Transform](ssm_foundations.md#discretization-with-zero-order-hold-and-bilinear-transform) · [Recurrent vs Convolutional Duality](ssm_foundations.md#recurrent-vs-convolutional-duality) · [HiPPO Matrix and Long-Range Memory Initialization](ssm_foundations.md#hippo-matrix-and-long-range-memory-initialization) · [Structured State Spaces with S4 and S4D](ssm_foundations.md#structured-state-spaces-with-s4-and-s4d)

### [mamba.md](mamba.md)
[Input-Dependent Selection in Mamba](mamba.md#input-dependent-selection-in-mamba) · [Hardware-Aware Parallel Associative Scan](mamba.md#hardware-aware-parallel-associative-scan) · [Mamba Block Architecture and Constant-Memory Inference](mamba.md#mamba-block-architecture-and-constant-memory-inference) · [Mamba-2 and State Space Duality](mamba.md#mamba-2-and-state-space-duality) · [State Capacity, Recall Limits, and Associative Memory](mamba.md#state-capacity-recall-limits-and-associative-memory) · [Mamba Training Stability, Initialization, and Discretization Tricks](mamba.md#mamba-training-stability-initialization-and-discretization-tricks)

### [linear_rnns_hybrids.md](linear_rnns_hybrids.md)
[Linear Attention and Kernel Feature Maps](linear_rnns_hybrids.md#linear-attention-and-kernel-feature-maps) · [Gated Linear Attention, DeltaNet, and Gated DeltaNet](linear_rnns_hybrids.md#gated-linear-attention-deltanet-and-gated-deltanet) · [RWKV, RetNet, and Modern Parallelizable RNNs](linear_rnns_hybrids.md#rwkv-retnet-and-modern-parallelizable-rnns) · [Hybrid Transformer-SSM Architectures](linear_rnns_hybrids.md#hybrid-transformer-ssm-architectures) · [Choosing Between Full Attention, SSMs, and Hybrids](linear_rnns_hybrids.md#choosing-between-full-attention-ssms-and-hybrids)

---

## Cross-Cutting SSM & Linear RNN Gotchas

- **Zero-Order Hold vs bilinear discretization are not interchangeable:** Confusing $\bar A = \exp(\Delta A)$ with the Tustin form $(I - \tfrac{\Delta}{2}A)^{-1}(I + \tfrac{\Delta}{2}A)$ changes phase/stability at large step sizes $\Delta$ and requires matching $\bar B$.
- **Making parameters input-dependent destroys the FFT convolution shortcut:** Once $(\Delta_t, B_t, C_t)$ vary with token $x_t$, the system is no longer time-invariant — Mamba replaces FFT conv with a parallel associative scan and selective SRAM fusion.
- **Low-precision discretization corrupts the state:** BF16 rounds slow decays to exactly 1.0, and $e^{A_{\log}}$ overflows in FP16 above 11.09; keep $A_{\log}$, the discretization, and the scan in FP32.
- **Constant-size state caps exact verbatim recall:** Compressing $T$ tokens into a fixed state $h_t \in \mathbb{R}^{ED \times N}$ gives $O(1)$ decode memory yet fundamentally lags full attention on needle-in-a-haystack copying and multi-query associative recall.
- **Unbounded additive linear attention saturates memory:** Naive $S_t = S_{t-1} + v_t k_t^\top$ never erases obsolete associations; modern linear RNNs add decay (fixed per head in RetNet, input-dependent in GLA and Mamba) or the delta-rule error update (DeltaNet), or both (Gated DeltaNet).
- **State decay sign mistakes turn forgetting into explosion:** A real diagonal state coefficient $\bar a_t = \exp(\Delta_t A)$ must stay in $(0, 1)$ (i.e., $A \lt 0$); a flipped sign produces exponential NaNs within dozens of tokens.
- **Prefix-caching and variable-length padding behave differently from Transformers:** Recurrent states cannot be sliced arbitrarily like a KV cache without snapshotting checkpoints, and variable-length batches should right-pad and read outputs at the last real token, or explicitly carry both the SSM state and the Conv1D window through pad positions.
- **Pure SSMs rarely match hybrids on retrieval-heavy tasks:** Interleaving a small fraction of full-attention layers (e.g., ~1 in 8 in Jamba-style stacks) recovers exact recall while preserving most of the linear-time throughput and memory savings.

**Learn more:** [HiPPO (arXiv:2008.07669)](https://arxiv.org/abs/2008.07669) · [S4 (arXiv:2111.00396)](https://arxiv.org/abs/2111.00396) · [Mamba (arXiv:2312.00752)](https://arxiv.org/abs/2312.00752) · [Mamba-2 / SSD (arXiv:2405.21060)](https://arxiv.org/abs/2405.21060) · [Linear Transformers (arXiv:2006.16236)](https://arxiv.org/abs/2006.16236) · [DeltaNet (arXiv:2406.06484)](https://arxiv.org/abs/2406.06484) · [Gated DeltaNet (arXiv:2412.06464)](https://arxiv.org/abs/2412.06464) · [Jamba (arXiv:2403.19887)](https://arxiv.org/abs/2403.19887)
