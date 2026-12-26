# Memory, Compute, and Parallelism Formulas Cheatsheet
> Scope: parameter, FLOP and MFU counts, training memory under ZeRO and FSDP, KV cache and roofline sizing, collective volumes, 3D-to-5D layouts and checkpoint intervals · **Related:** [README.md](README.md) · [decoding_table.md](decoding_table.md) · [equations.md](equations.md) · [failure_modes_fixes.md](failure_modes_fixes.md) · [decision_trees.md](decision_trees.md) · [notation_glossary.md](notation_glossary.md) · **Source:** compiled from the canonical cards linked under See, with frontier rows as of 2026-12

### Transformer Parameter, FLOP, and MFU Accounting

**What:** The config fixes the parameter count $N$, and $N$ gives weight bytes, training FLOPs of about $6N$ per token, run time and MFU. Attention adds $12LdT$ FLOPs per token, which grows with the context $T$ and not with $N$. MFU counts only these model FLOPs, while HFU also counts recomputation.

**Why/When:** Sizing a run before paying for GPUs, checking a published parameter count, or finding out why two papers report different MFU on the same hardware.

**Quick Reference:** Width $d$, layers $L$, query heads $H$, KV heads $H_{\mathrm{kv}}$, head size $d_h$, FFN width $d_{\mathrm{ff}}$, vocabulary $V$. Llama-3-70B has $L = 80$, $d = 8192$, $H = 64$, $H_{\mathrm{kv}} = 8$, $d_h = 128$, $d_{\mathrm{ff}} = 28672$ and $V = 128256$:

| Part | Parameters | Llama-3-70B | Watch for |
| --- | --- | --- | --- |
| Q and O projections | $2 d H d_h$, usually $2d^2$ | 134.2M per block | GQA does not shrink them |
| K and V projections | $2 d H_{\mathrm{kv}} d_h$ | 16.8M per block | MHA has $H_{\mathrm{kv}} = H$, MQA has 1 |
| SwiGLU FFN | $3 d d_{\mathrm{ff}}$ | 704.6M per block | Gate, up and down matrices, 82% of the block |
| Two-matrix FFN (GELU, ReLU) | $2 d d_{\mathrm{ff}}$ | Not used | $8d^2$ at $d_{\mathrm{ff}} = 4d$, as SwiGLU at $8d/3$ |
| MoE FFN | $3 d d_{\mathrm{exp}}$ and a router row of $d$ per expert | Not used | FLOPs count active experts, memory counts all |
| RMSNorm | $2d$ per block, $d$ at the end | 16,384 per block | LayerNorm with bias has twice as many |
| One block | $2d^2 + 2 d H_{\mathrm{kv}} d_h + 3 d d_{\mathrm{ff}} + 2d$ | 855.7M | Assumes linear layers without bias |
| Embedding and output head | $2Vd$, or $Vd$ if tied | 2,101.3M | The input lookup costs no FLOPs |
| Whole model | $L$ blocks, $2Vd$ and $d$ | 70.55B | 141.1 GB in BF16 |

**FLOPs per token:** The same model at $T = 8192$, where $N$ leaves out the input embedding (69.5B):

| Count | Formula | GFLOPs per token | Used for |
| --- | --- | --- | --- |
| Forward pass, dense layers | $2N$ | 139.0 | Prefill and decode |
| Training, dense layers | $6N$ | 417.0 | Quick estimate and most MFU figures |
| Attention over the full square | $12LdT$ | 64.4, or 15% on top | PaLM convention |
| Attention, causal half only | $6LdT$ | 32.2 | Kaplan et al., kernels that skip the upper triangle |
| Training with full recomputation | $8N$ | 556.0 | HFU |
| Output head | $6Vd$ | 6.3, already inside $6N$ | Checking that a count includes it |
| MoE training | $6 N_{\mathrm{act}}$ | Depends on the active share | DeepSeek-V3 (vendor report, 2024, as of 2026-12) activates 5.5% |

**Run sizing:** Throughput $R$ in tokens per second, cluster peak $F$, training tokens $D$. HG marks figures from the wiki's source book:

| Quantity | Formula | Example |
| --- | --- | --- |
| MFU | $6NR / F$ | 0.403 for 70B at 1.9M tokens/s on 2,000 H100s |
| HFU with full recomputation | $8NR / F$ | 0.5374 for the same run |
| Run time | $6ND / (F \cdot \mathrm{MFU})$ | 11.2 days for 15T tokens on 16,384 H100s at 40% MFU |
| Compute-optimal data (Chinchilla) | $D \approx 20N$ | 1.41T tokens for 70.55B parameters |
| Context where attention equals the dense layers | $N / (2Ld)$ | 53,027 tokens, or twice that if the kernel skips half |
| Dense BF16 peak per GPU | Datasheet, without sparsity | 312 TFLOPS on A100, 990 on H100 |
| Reported MFU (HG) | Above 40% is good, below 30% needs profiling | MPT-7B 64%, PaLM-540B 46%, Llama 3 405B 38–43% |

**Key eq:** Parameters per block, the whole model, and training FLOPs per token. Then MFU, HFU and the context $T^\ast$ where attention costs as much as the dense layers:

$$
P_{\mathrm{block}} = 2d^2 + 2 d H_{\mathrm{kv}} d_h + 3 d d_{\mathrm{ff}} + 2d, \qquad N_{\mathrm{total}} = L P_{\mathrm{block}} + 2Vd + d, \qquad \frac{\mathrm{FLOPs}}{\mathrm{token}} \approx 6N + 12LdT
$$

$$
\mathrm{MFU} = \frac{6 N R}{F_{\mathrm{peak}}}, \qquad \mathrm{HFU} = \frac{8 N R}{F_{\mathrm{peak}}}, \qquad t_{\mathrm{run}} = \frac{6 N D}{F_{\mathrm{peak}} \ \mathrm{MFU}}, \qquad T^\ast = \frac{N}{2Ld}
$$

**Example:**

```python
L, d, d_ff, H, n_kv, d_h, V = 80, 8192, 28672, 64, 8, 128, 128256          # Llama-3-70B
attn, ffn = 2 * d * H * d_h + 2 * d * n_kv * d_h, 3 * d * d_ff             # Q and O, K and V; then gate, up, down
N_total = L * (attn + ffn + 2 * d) + 2 * V * d + d                         # blocks with two norms, embedding and head, final norm
print(N_total, round(ffn / (attn + ffn), 3))                               # 70553706496 0.824
N = N_total - V * d                                                        # the input lookup costs no FLOPs
print([round(k * N / 1e9, 1) for k in (2, 6, 8)])                          # [139.0, 417.0, 556.0]
print([round(12 * L * d * T / (6 * N), 2) for T in (4096, 8192, 32768, 131072)], round(N / (2 * L * d)))    # [0.08, 0.15, 0.62, 2.47] 53027
R, F = 1.9e6, 2000 * 990e12                                                # tokens per second; 2,000 H100s at their dense BF16 peak
print([round(k * 70e9 * R / F, 4) for k in (6, 8)])                        # [0.403, 0.5374]
days = 6 * N * 15e12 / (16384 * 990e12 * 0.40) / 86400                     # 15T tokens on 16,384 H100s at 40% MFU
print(round(days, 1))                                                      # 11.2
```

**Gotchas & Edge Cases:**

- **FFN width copied from a GELU model:** SwiGLU has three matrices, so $d_{\mathrm{ff}} = 4d$ costs $12d^2$ instead of $8d^2$. About $8d/3$ gives equal size, but read the config, because Llama-3-70B uses $3.5d$ ([Feed-Forward Networks and SwiGLU](../03_transformers/transformer_block.md#feed-forward-networks-and-swiglu)).
- **The $6N$ rule misses long context:** in the PaLM convention attention adds 8% at 4K tokens, 15% at 8K, and 2.47 times the dense cost at 128K. Causal kernels do about half of that, so name the convention with every MFU.
- **MFU and HFU differ by a third:** one run reads 0.403 or 0.5374 under full recomputation. Compare papers on MFU, since HFU rewards repeated work, and report downtime separately because neither number shows it ([MFU, Activation Checkpointing, and Fault Tolerance](../05_llm_systems/distributed_training.md#mfu-activation-checkpointing-and-fault-tolerance)).
- **Sparse peaks halve the result:** the 1,980 TFLOPS in H100 datasheets assumes 2:4 sparsity. Measured against it, the same run shows 0.2015 ([Tensor Cores and Low-Precision MMA](../05_llm_systems/gpu_fundamentals.md#tensor-cores-and-low-precision-mma)).
- **An MoE has two parameter counts:** FLOPs follow the active weights, memory follows all of them. Kimi K3 (vendor report, July 2026) activates 3.7% of its 2.78T parameters per token, as of 2026-12 ([Ultra-Sparse Fine-Grained MoE and Auxiliary-Loss-Free Routing](../17_frontier/architectures_efficiency.md#ultra-sparse-fine-grained-moe-and-auxiliary-loss-free-routing)).
- **Vocabulary tables dominate small models:** at $V = 128000$ and $d = 2048$ each table holds 262M parameters. Tying the head to the embedding therefore changes a 1B model by about a quarter, and changes a 70B model by 1.5%.
- **Lower precision raises the peak more than the speed:** on paper FP4 runs 4 times faster than BF16 on GB200. In an MXFP4 study on native hardware (preprint, v4, August 2026), a training step was only 20% faster than in FP8, so MFU against an FP4 peak looks poor ([FP8, FP4, and Sub-4-Bit Native Training and Inference](../17_frontier/architectures_efficiency.md#fp8-fp4-and-sub-4-bit-native-training-and-inference), as of 2026-12).
- **Compute-optimal is not cheapest to serve:** 20 tokens per parameter ignores inference. For a model that will serve 10 trillion tokens, the wiki's calculator replaces 30B parameters by 13.61B trained on 2.84 times the data ([Next-Generation Optimizers, Scaling Laws, and Disaggregated Inference Systems](../17_frontier/architectures_efficiency.md#next-generation-optimizers-scaling-laws-and-disaggregated-inference-systems), as of 2026-12).

**See:** [Parameter and FLOP Accounting](../03_transformers/transformer_block.md#parameter-and-flop-accounting) · [MQA and GQA](../03_transformers/attention.md#mqa-and-gqa) · [Sparse Mixture of Experts](../03_transformers/moe.md#sparse-mixture-of-experts) · [Neural Scaling Laws and Chinchilla](../04_llm_training/pretraining_scaling.md#neural-scaling-laws-and-chinchilla) · [Arithmetic Intensity and Roofline Model](../05_llm_systems/gpu_fundamentals.md#arithmetic-intensity-and-roofline-model) · [Optimization, Normalization, and Sequence Backbone Equations](equations.md#optimization-normalization-and-sequence-backbone-equations) · **Learn more:** [PaLM (App. B, MFU)](https://arxiv.org/abs/2204.02311) · [Chinchilla](https://arxiv.org/abs/2203.15556) · [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) · [Kimi K3](https://arxiv.org/abs/2607.24653) · [MXFP4 on native FP4 hardware](https://arxiv.org/abs/2605.09825)

---

### Training Memory Breakdown, ZeRO, and FSDP Sharding

**What:** Training memory is model states plus activations plus buffers. Mixed-precision AdamW keeps 16 bytes per parameter: 2 for BF16 weights, 2 for gradients, and 12 for FP32 master weights and two moments. ZeRO-1, 2 and 3 split more and more of these states over $P$ ranks, and FSDP is PyTorch's version of ZeRO-3.

**Why/When:** Deciding how many GPUs a model needs, which ZeRO stage to use, and whether LoRA, recomputation or a shorter sequence fixes an out-of-memory error.

**Quick Reference:** Parameters $\Psi$ (called $N$ in the first card) on $P$ ranks. Values are for 70B, count states only, and use GB of $10^9$ bytes:

| Strategy | Bytes per GPU | $P = 8$ | $P = 64$ | Sent per rank and step, $P = 8$ | Splits |
| --- | --- | --- | --- | --- | --- |
| DDP | $16\Psi$ | 1,120.0 GB | 1,120.0 GB | $2\Psi$ elements, 245.0 GB | Nothing |
| ZeRO-1 | $4\Psi + 12\Psi/P$ | 385.0 GB | 293.1 GB | $2\Psi$ elements, 245.0 GB | Optimizer states |
| ZeRO-2 | $2\Psi + 14\Psi/P$ | 262.5 GB | 155.3 GB | $2\Psi$ elements, 245.0 GB | Also gradients |
| ZeRO-3, FSDP | $16\Psi/P$ | 140.0 GB | 17.5 GB | $3\Psi$ elements, 367.5 GB | Also weights |
| HSDP on nodes of 8 | $16\Psi/8$ | 140.0 GB | 140.0 GB | As FSDP in the node, one AllReduce across nodes | Everything, inside each node |

**Bytes per parameter:** What each setup stores for one parameter, before any sharding:

| Setup | Bytes per parameter | 70B | Remark |
| --- | --- | --- | --- |
| Full training | $2 + 2 + 12 = 16$ | 1,120 GB | FP32 master, $m$ and $v$ |
| Gradients kept in FP32 | $2 + 4 + 12 = 18$ | 1,260 GB | Upper end of the 16–18 range |
| AdamW without master weights | $2 + 2 + 8 = 12$ | 840 GB | Small updates round away in BF16 |
| Checkpoint for resuming | 12 | 840 GB | Master, $m$ and $v$ |
| Frozen model in BF16 | 2 | 140 GB | Reference model, reward model, serving |
| LoRA, $r = 16$ on all 7 matrices | 2, plus 16 per adapter parameter | 143.3 GB | 207M trainable, 0.3% of the model |
| QLoRA with the same adapters | 0.516 (4.127 bits), plus 16 per adapter parameter | 39.4 GB | NF4 with double quantization, 36.1 GB for the base |

**RLHF setups:** Total states with 70B for every model, then with 70–160 GB for activations and KV cache, as estimated in HG, the wiki's source book:

| Setup | Trainable | Frozen | States | With activations and KV |
| --- | --- | --- | --- | --- |
| DPO | Policy | Reference | 1,260 GB | No rollouts, so no KV cache |
| GRPO with a reward model | Policy | Reference, reward model | 1,400 GB | 1,470–1,560 GB |
| PPO | Policy, critic | Reference, reward model | 2,520 GB | 2,590–2,680 GB |
| PPO, frozen models in INT8 | Policy, critic | Reference, reward model | 2,380 GB | 2,450–2,540 GB |
| GRPO with LoRA, $r = 16$ | Adapters | Base (also the reference), reward model | 283.3 GB | 353–443 GB |

**Activations:** The 70B shape with $B = 4$, $T = 2048$ and TP degree $t = 8$, after Korthikanti et al. (GELU FFN of width $4d$, attention maps stored):

| Setup | Bytes per layer, in units of $BTd$ | All 80 layers |
| --- | --- | --- |
| One GPU, nothing recomputed | $34 + 5HT/d$ | 612.0 GB |
| TP | $10 + (24 + 5HT/d)/t$ | 123.5 GB |
| TP with SP | $(34 + 5HT/d)/t$ | 76.5 GB |
| TP with SP, attention recomputed | $34/t$ | 22.8 GB |
| TP with SP, everything recomputed | $2/t$ | 1.3 GB |

**Key eq:** States per GPU, the activation bytes that SP saves over plain TP, and the RLHF total with $b_{\mathrm{frozen}}$ bytes per frozen parameter:

$$
M_{\mathrm{Z1}} = 4\Psi + \frac{12\Psi}{P}, \qquad M_{\mathrm{Z2}} = 2\Psi + \frac{14\Psi}{P}, \qquad M_{\mathrm{Z3}} = \frac{16\Psi}{P}, \qquad \Delta M_{\mathrm{SP}} = 10 \left(1 - \frac{1}{t}\right) B T d L
$$

$$
M_{\mathrm{RLHF}} = 16 \Psi n_{\mathrm{train}} + b_{\mathrm{frozen}} \Psi n_{\mathrm{frozen}} + M_{\mathrm{act}} + M_{\mathrm{KV}}
$$

**Example:**

```python
psi = 70e9; gb = lambda b: round(b / 1e9, 1)                               # parameters; bytes to GB
Z = {"DDP": lambda P: 16, "Z1": lambda P: 4 + 12 / P, "Z2": lambda P: 2 + 14 / P, "Z3": lambda P: 16 / P}    # bytes per parameter
print({k: [gb(f(P) * psi) for P in (8, 64)] for k, f in Z.items()})
# {'DDP': [1120.0, 1120.0], 'Z1': [385.0, 293.1], 'Z2': [262.5, 155.3], 'Z3': [140.0, 17.5]}
print([next((P for P in range(1, 999) if f(P) * psi <= 60e9), None) for f in Z.values()])      # [None, None, None, 19]
rlhf = lambda train, frozen, b=2: gb((16 * train + b * frozen) * psi)      # states only, b bytes per frozen parameter
print(rlhf(1, 2), rlhf(2, 2), rlhf(2, 2, 1))                               # 1400.0 2520.0 2380.0
lora = 16 * 80 * sum((16384, 9216, 9216, 16384, 36864, 36864, 36864))      # rank x layers x (inputs + outputs) of 7 matrices
print(gb(2 * psi + 16 * lora), gb(4.127 / 8 * psi + 16 * lora))            # 143.3 39.4
B, T, d, H, L, t = 4, 2048, 8192, 64, 80, 8; q = 5 * H * T / d             # q is the stored attention map
print([gb(B * T * d * L * f) for f in (34 + q, 10 + (24 + q) / t, (34 + q) / t, 34 / t, 2 / t)])     # [612.0, 123.5, 76.5, 22.8, 1.3]
```

**Gotchas & Edge Cases:**

- **States are only part of the bill:** in the table above, activations on one GPU add 612.0 GB to 1,120 GB of states, and no ZeRO stage splits them. Shrink them with TP and SP, recomputation or shorter sequences ([Tensor Parallelism and Sequence Parallelism](../05_llm_systems/distributed_training.md#tensor-parallelism-and-sequence-parallelism)).
- **ZeRO-1 and ZeRO-2 have a floor:** they never drop below $4\Psi$ and $2\Psi$, which is 280 GB and 140 GB here on any number of GPUs. Only ZeRO-3 gets under 60 GB per GPU, from 19 ranks on ([ZeRO and FSDP Sharding](../05_llm_systems/distributed_training.md#zero-and-fsdp-sharding)).
- **Elements are not bytes:** $3\Psi$ against $2\Psi$ counts elements. In BF16 on 8 ranks that is 367.5 GB against 245.0 GB per step, so ZeRO-3 needs prefetching and fast links.
- **FlashAttention already removes the attention term:** $5HT/d$ counts stored attention maps, and a fused kernel rebuilds them in the backward pass. Checkpointing the same call again saves almost nothing and repeats the Q, K and V projections ([FlashAttention Forward and Recomputation Backward](../05_llm_systems/flashattention.md#flashattention-forward-and-recomputation-backward)).
- **LoRA does not shrink activations:** gradients still flow through the frozen layers, so long sequences need checkpointing as before ([LoRA Formulation and Scaling](../04_llm_training/peft.md#lora-formulation-and-scaling)).
- **The free reference model has a condition:** switching the adapters off gives the RLHF reference without a second copy. This fails once the base has been updated, or if you merge the SFT adapters and keep training the result ([Four-Model Memory Footprint and Placement](../07_rl_for_llms/rl_training_systems.md#four-model-memory-footprint-and-placement)).
- **Skipping gradient sync under FSDP brings memory back:** inside `no_sync()`, every rank keeps the full gradients between accumulation steps, which is 140 GB for 70B in BF16.
- **Muon does not shard like AdamW:** AdamW updates each element alone, while Muon needs whole matrices, so sharded training pays extra gathers for it ([Muon](../02_deep_learning/optimizers.md#muon)).
- **GB and GiB differ by 7%:** 140 GB of weights are 130.4 GiB, and `nvidia-smi` reports MiB. Leave room for collective buffers and fragmentation as well.

**See:** [Data Parallelism and DDP](../05_llm_systems/distributed_training.md#data-parallelism-and-ddp) · [MFU, Activation Checkpointing, and Fault Tolerance](../05_llm_systems/distributed_training.md#mfu-activation-checkpointing-and-fault-tolerance) · [QLoRA and Quantized Fine-Tuning](../04_llm_training/peft.md#qlora-and-quantized-fine-tuning) · [Gradient Clipping and Mixed Precision](../02_deep_learning/optimizers.md#gradient-clipping-and-mixed-precision) · [Numerical, Gradient, and Pretraining Instabilities](failure_modes_fixes.md#numerical-gradient-and-pretraining-instabilities) · **Learn more:** [PyTorch FSDP](https://docs.pytorch.org/docs/stable/distributed/fsdp.html) · [DeepSpeed ZeRO tutorial](https://www.deepspeed.ai/tutorials/zero/) · [Reducing Activation Recomputation (SP)](https://arxiv.org/abs/2205.05198) · [QLoRA](https://arxiv.org/abs/2305.14314) · [OpenRLHF](https://arxiv.org/abs/2405.11143)

---

### KV Cache Sizing, Roofline Intensity, and Serving Throughput

**What:** The KV cache stores keys and values for every past token, so it grows with layers, KV heads, context and batch. Each decode step reads the weights and the whole cache, which makes memory bandwidth set the time per token. The roofline's ridge point shows when compute takes over.

**Why/When:** Choosing batch size, context limit and GPU count for serving or RL rollouts, and predicting latency before a load test.

**Quick Reference:** Layers $L$, KV heads $n_{\mathrm{kv}}$, head size $d_h$, $b$ bytes per value, $T$ tokens, $B$ sequences. The 70B shape is $L = 80$, $n_{\mathrm{kv}} = 8$ and $d_h = 128$ in BF16:

| Cache | Bytes | Bytes per token | Example |
| --- | --- | --- | --- |
| MHA, 70B shape with $n_{\mathrm{kv}} = 64$ | $2 L n_{\mathrm{kv}} d_h b T B$ | 2,621,440 | 343.6 GB for 32 sequences of 4,096 |
| GQA, $n_{\mathrm{kv}} = 8$ | $2 L n_{\mathrm{kv}} d_h b T B$ | 327,680 | 42.95 GB for the same |
| MQA, $n_{\mathrm{kv}} = 1$ | $2 L d_h b T B$ | 40,960 | 5.37 GB for the same |
| MLA, $L = 61$, $d_c = 512$, $d_{\mathrm{rope}} = 64$ | $L (d_c + d_{\mathrm{rope}}) b T B$, no factor 2 | 70,272 | 9.21 GB for the same |
| Full and windowed layers mixed | $2 n_{\mathrm{kv}} d_h b B (L_{\mathrm{full}} T + L_{\mathrm{swa}} \min(T, W))$ | Falls as $T$ grows | 0.2129 of full attention at 131,072 tokens, with 6 of 32 layers full and $W = 4096$ |
| GQA under TP of degree $t$ | Total divided by $\min(t, n_{\mathrm{kv}})$ | 40,960 per GPU at $t = 8$ | 5.37 GB per GPU |
| Paged blocks of $s$ tokens | $\lceil T/s \rceil$ blocks per sequence | At most $s - 1$ tokens wasted | 4.9 MB at $s = 16$ |

**Speed formulas:** Cache size $M$, compute $F$, bandwidth $\mathrm{BW}$. Values are for 70B in BF16 on 8 H100s at 50% of peak compute and 80% of peak bandwidth, with 2,048 tokens per sequence:

| Quantity | Formula | Example |
| --- | --- | --- |
| Ridge point | $F_{\mathrm{peak}} / \mathrm{BW}$ | 156 FLOP/B on A100, 295.5 on H100 |
| Decode intensity | $2NB / (2N + M)$ | 1.0, 14.86, 79.33 and 148.22 FLOP/B at batch 1, 16, 128 and 512 |
| Time to first token (TTFT), no queue | $2 N T_{\mathrm{in}} / F$ | 36.2 ms for 1,024 tokens, 144.8 ms for 4,096 |
| Inter-token latency (ITL) | $(2N + M) / \mathrm{BW}$ while memory-bound | 6.56, 7.03, 10.54 and 22.56 ms at the same batches |
| Decode throughput | $B / \mathrm{ITL}$ | 152, 2,276, 12,148 and 22,699 tokens/s |
| Throughput limit for large batches | Smaller of $B \ \mathrm{BW} / M$ and $F / (2N)$ | 28,286 tokens/s, set by compute; bandwidth alone would allow 31,948 |
| Largest batch | Free memory divided by the cache of one sequence | 649, 324 and 40 sequences of 2K, 4K and 32K in 90% of 640 GB |
| KV transfer | $M$ divided by the one-way link rate | 4K tokens are 1.34 GB: 2.98 ms on NVLink 4, 26.84 ms on one InfiniBand NDR port, 107.37 ms on 100 Gb Ethernet |
| Goodput | Requests per second that meet both the TTFT and the TPOT target | DistServe (OSDI 2024, as of 2026-12): up to 7.4 times more requests |

**Levers:** Which term each optimization changes:

| Lever | Changes | Helps most | Helps little |
| --- | --- | --- | --- |
| INT4 weights | Weight bytes, from $2N$ to $N/2$ | Decode at batch 1, 3.94x | Decode at batch 512, 1.28x; prefill |
| GQA, MLA, FP8 cache | $M$ | Large batches and long context | Batch 1 |
| Paged blocks | Reserved but unused cache, 60–80% with contiguous allocation | Sequences per GPU | Time per step at a fixed batch |
| Chunked prefill | How long one prefill blocks decoding, 289.6 ms for 8K tokens | Slowest 1% of ITL | TTFT of that long prompt |
| Separate prefill and decode pools | Interference between the phases | Strict TTFT and ITL targets at scale | Offline jobs, a few GPUs |
| Prefix caching | Prompt tokens left to compute | Agents, shared system prompts | First-time prompts |
| Speculative decoding | Tokens per target pass | Small batches | Batches near the ridge point |

**Key eq:** Cache bytes for separate K and V heads, for MLA, and for a mix of full and windowed layers. Then the latency model with effective compute and bandwidth:

$$
M_{\mathrm{KV}} = 2 L n_{\mathrm{kv}} d_h b T B, \qquad M_{\mathrm{MLA}} = L (d_c + d_{\mathrm{rope}}) b T B, \qquad M_{\mathrm{mix}} = 2 n_{\mathrm{kv}} d_h b B \left( L_{\mathrm{full}} T + L_{\mathrm{swa}} \min(T, W) \right)
$$

$$
\mathrm{TTFT} \approx \frac{2 N T_{\mathrm{in}}}{F_{\mathrm{eff}}}, \qquad \mathrm{ITL} \approx \frac{2N + M_{\mathrm{KV}}}{\mathrm{BW}_{\mathrm{eff}}}, \qquad I_{\mathrm{decode}} = \frac{2 N B}{2 N + M_{\mathrm{KV}}}, \qquad I_{\mathrm{ridge}} = \frac{F_{\mathrm{peak}}}{\mathrm{BW}_{\mathrm{peak}}}
$$

**Example:**

```python
kv = lambda L, n_kv, d_h, b=2: 2 * L * n_kv * d_h * b                      # bytes per token: K and V in every layer
gqa, mha, mla = kv(80, 8, 128), kv(80, 64, 128), 61 * (512 + 64) * 2       # MLA: one latent and one RoPE key, no factor 2
print(gqa, mha, mla, [round(k * 32 * 4096 / 1e9, 2) for k in (gqa, mha, mla)])     # 327680 2621440 70272 [42.95, 343.6, 9.21]
swa = lambda T, full=6, L=32, W=4096: round((full * T + (L - full) * min(T, W)) / (L * T), 4)      # mixed cache over full cache
print([swa(T) for T in (4096, 32768, 131072)])                             # [1.0, 0.2891, 0.2129]
N, F, BW, T = 70e9, 8 * 990e12 * 0.5, 8 * 3.35e12 * 0.8, 2048              # 8 H100s at 50% of peak compute, 80% of peak bandwidth
def decode(B):                                                             # FLOP per byte, ITL in ms, tokens per second
    read = 2 * N + gqa * T * B; return round(2 * N * B / read, 2), round(1e3 * read / BW, 2), round(B * BW / read)
print({B: decode(B) for B in (1, 16, 128, 512)})
# {1: (1.0, 6.56, 152), 16: (14.86, 7.03, 2276), 128: (79.33, 10.54, 12148), 512: (148.22, 22.56, 22699)}
print(round(990 / 3.35, 1), round(2e3 * N * 1024 / F, 1), int((0.9 * 640e9 - 2 * N) // (gqa * 4096)))      # 295.5 36.2 324
print(round(BW / (gqa * T)), round(F / (2 * N)), decode(649)[2])           # 31948 28286 24177
```

**Gotchas & Edge Cases:**

- **Two different things are called 2N:** a token costs $2N$ FLOPs, and BF16 weights take $2N$ bytes. With FP8 weights the bytes fall to $N$ and the FLOPs stay, so intensity doubles at small batch.
- **MLA rows are not a like-for-like comparison:** 70,272 bytes is for 61 layers and 327,680 for 80. Per layer, MLA stores 576 values and this GQA 2,048, which is 3.6 times more ([Multi-Head Latent Attention](../03_transformers/attention.md#multi-head-latent-attention)).
- **Large batches still wait for memory:** at batch 512 the cache is 2.45 times the weights, and intensity reaches only half of the ridge point. This node then runs out of HBM at 649 sequences and 24,177 tokens/s. A smaller cache helps until compute stops it at 28,286.
- **TP stops shrinking the cache at the KV head count:** with 8 KV heads, 16 ranks store every head twice. An MLA latent is not split by head at all, so each rank keeps a full copy ([MQA and GQA](../03_transformers/attention.md#mqa-and-gqa)).
- **Windowed layers save nothing on short prompts:** the mixed cache equals the full one at 4,096 tokens and is 0.2891 of it at 32K. It never falls below the share of full layers, 0.1875 here ([Long-Context Architecture Tweaks](../03_transformers/transformer_block.md#long-context-architecture-tweaks)).
- **The cache grows after a request is admitted:** 649 sequences fit at 2K tokens but only 40 at 32K, so long reasoning traces overflow a batch that fitted at the start. Current vLLM then evicts sequences and recomputes them later.
- **Block size sets the waste per sequence:** the last block is half empty on average, which costs 2.46 MB with 16 tokens per block and 10.3 MB with 64. Defaults differ between versions, so read `--block-size` ([PagedAttention and Virtual KV Blocks](../05_llm_systems/inference_serving.md#pagedattention-and-virtual-kv-blocks)).
- **Averages hide stalls:** TPOT is a mean over the whole reply, so one long pause disappears in it. Set targets on the 99th percentile of TTFT and ITL, and include queueing, which the TTFT formula leaves out ([Disaggregated Serving and Latency SLAs](../05_llm_systems/inference_serving.md#disaggregated-serving-and-latency-slas)).
- **Agents wait for storage, not compute:** in DualPath's traces (preprint, February 2026) a round adds 429 tokens to a context of 32,700, so 98.7% is cached and loading it sets the pace. Also using the storage links of the decode nodes raised online throughput 1.96 times on average ([Next-Generation Optimizers, Scaling Laws, and Disaggregated Inference Systems](../17_frontier/architectures_efficiency.md#next-generation-optimizers-scaling-laws-and-disaggregated-inference-systems), as of 2026-12).

**See:** [KV Cache Mechanics and Memory Sizing](../05_llm_systems/inference_serving.md#kv-cache-mechanics-and-memory-sizing) · [Prefill vs Decode Compute Characteristics](../05_llm_systems/inference_serving.md#prefill-vs-decode-compute-characteristics) · [Continuous Batching and Chunked Prefill](../05_llm_systems/inference_serving.md#continuous-batching-and-chunked-prefill) · [Arithmetic Intensity and Roofline Model](../05_llm_systems/gpu_fundamentals.md#arithmetic-intensity-and-roofline-model) · [Rollout Generation Bottleneck and Stragglers](../07_rl_for_llms/rl_training_systems.md#rollout-generation-bottleneck-and-stragglers) · [Speculative, Tree, and Parallel Non-Autoregressive Decoding](decoding_table.md#speculative-tree-and-parallel-non-autoregressive-decoding) · **Learn more:** [vLLM and PagedAttention](https://arxiv.org/abs/2309.06180) · [DistServe](https://arxiv.org/abs/2401.09670) · [DualPath](https://arxiv.org/abs/2602.21548) · [Roofline model (Modal)](https://modal.com/gpu-glossary/perf/roofline-model) · [HF KV cache](https://huggingface.co/docs/transformers/en/kv_cache)

---

### Collective Communication Volume and Parallelism Tradeoffs

**What:** A collective moves a tensor of $m$ bytes among $P$ ranks, and every parallelism scheme is a choice of collective, group and tensor. A ring AllReduce sends $2\frac{P-1}{P}m$ bytes per rank, almost independent of $P$, but needs $2(P-1)$ hops. Volume sets the time for large tensors, and hops set it for small ones.

**Why/When:** Deciding which of TP, PP, data, context and expert parallelism goes on NVLink or InfiniBand, and estimating communication time before a run.

**Quick Reference:** What one rank sends. The AllReduce, AllGather and ReduceScatter rows assume a ring:

| Operation | Meaning of $m$ | Bytes per rank | Hops | $P = 8$ | Used by |
| --- | --- | --- | --- | --- | --- |
| AllReduce | Full tensor | $2\frac{P-1}{P}m$ | $2(P-1)$ | $1.75m$ | DDP gradients, TP outputs |
| ReduceScatter | Full input on each rank | $\frac{P-1}{P}m$ | $P - 1$ | $0.875m$ | FSDP gradients, SP |
| AllGather | Full gathered output | $\frac{P-1}{P}m$ | $P - 1$ | $0.875m$ | FSDP weights, SP |
| AllToAll | Everything one rank holds, its own share included | $\frac{P-1}{P}m$ | One round to all peers | $0.875m$ | MoE dispatch, Ulysses |
| Broadcast, pipelined ring | Full tensor | $m$, except the last rank | $P - 1$ | $m$ | RL weight sync, DDP start |
| Broadcast, binomial tree | Full tensor | $m \log_2 P$ at the root | $\log_2 P$ | $3m$ | Small tensors |
| Send and receive | The message | $m$ | 1 | $m$ | Pipeline stages, KV transfer |
| Reduce to one rank, then send back | Full tensor | $2(P-1)m$ over that rank's link | 2 | $14m$ | Old `DataParallel` |

**Parallelism schemes:** The 70B shape ($d = 8192$, $L = 80$) in BF16 ($b = 2$), with $B = 4$ and $T = 2048$ unless noted. TP has degree $t$, and an MoE rank sends $T_{\mathrm{loc}}$ tokens to $k$ experts each. Overheads are estimates from HG, the wiki's source book:

| Scheme | Traffic per rank | Example | Overhead or limit | Place it on |
| --- | --- | --- | --- | --- |
| DDP | One AllReduce of $2\Psi$ bytes per step | 245.0 GB at $P = 8$ | 5–10% | Across nodes |
| ZeRO-3, FSDP | Two AllGathers and one ReduceScatter of $2\Psi$ bytes per step | 367.5 GB at $P = 8$ | 10–20% | One node, with HSDP across nodes |
| TP | $4L$ AllReduces of $2BTd$ bytes per step | 320 of them, 75.2 GB at $t = 8$ | 12–18% in a node, 30–50% across | NVLink only |
| SP | The bytes of TP, as ReduceScatter plus AllGather | Saves 47.0 GB of activations | No extra traffic | The TP group |
| PP | $2BTd$ bytes to the next stage per micro-batch, and back | 134 MB, 2.68 ms at 50 GB/s | 15–30%, driven by the bubble | Across nodes |
| CP, ring | $2 (P-1) \frac{T}{P} n_{\mathrm{kv}} d_h b$ per layer and sequence, forward | 32.2 GB for one sequence over all layers at $T = 131072$, $P = 4$ | Hidden only if chunks are long | NVLink, then nearby nodes |
| CP, Ulysses | $(2 + 2g) \frac{P-1}{P} \frac{T}{P} d b$ per layer and sequence, forward, with $g = n_{\mathrm{kv}} / H$ | 72.5 GB for the same case | Degree limited by the KV heads | NVLink, then nearby nodes |
| EP | Four AllToAlls per MoE layer and step, each $\frac{P-1}{P} T_{\mathrm{loc}} k d b$ | 0.94 GB each at $T_{\mathrm{loc}} = 8192$, $k = 8$, $P = 8$ | Busiest expert rank sets the pace | NVLink, then nearby nodes |

**Link speeds:** Time for one TP AllReduce of 134 MB over 8 ranks, counting bandwidth only:

| Link | One way | Often quoted as | One AllReduce | 320 per step |
| --- | --- | --- | --- | --- |
| NVLink 5 (B200) | 900 GB/s | 1,800 GB/s, both ways | 0.26 ms | 84 ms |
| NVLink 4 (H100) | 450 GB/s | 900 GB/s, both ways | 0.52 ms | 167 ms |
| NVLink 3 (A100) | 300 GB/s | 600 GB/s, both ways | 0.78 ms | 251 ms |
| InfiniBand NDR, one port | 50 GB/s | 400 Gb/s | 4.70 ms | 1,503 ms |
| PCIe 4.0 x16 | 32 GB/s | 64 GB/s, both ways | 7.34 ms | 2,349 ms |
| 100 Gb Ethernet | 12.5 GB/s | 100 Gb/s | 18.79 ms | 6,013 ms |

**Key eq:** Ring AllReduce time with latency $\alpha$ and bandwidth $\beta$, where latency dominates below $m^\ast$. Then the idle share of $p$ pipeline stages with $M_{\mathrm{mb}}$ micro-batches and $v$ chunks per GPU, and the bytes of ring CP relative to Ulysses for $g$ KV heads per query head:

$$
t_{\mathrm{ring}} \approx 2(P-1) \alpha + 2 \frac{P-1}{P} \frac{m}{\beta}, \qquad m^\ast = P \alpha \beta, \qquad \mathrm{bubble} = \frac{p-1}{v M_{\mathrm{mb}} + p - 1}, \qquad \frac{\mathrm{ring}}{\mathrm{Ulysses}} = \frac{P g}{1 + g}
$$

**Example:**

```python
psi, L, d, b = 70e9, 80, 8192, 2; act = b * 4 * 2048 * d; gb = lambda x: round(x / 1e9, 1)      # act: one activation tensor, 134 MB
one = lambda m, P: (P - 1) / P * m; ar = lambda m, P: 2 * one(m, P)        # AllGather, ReduceScatter or AllToAll; AllReduce
print(gb(ar(b * psi, 8)), gb(3 * one(b * psi, 8)), gb(4 * L * ar(act, 8)))     # 245.0 367.5 75.2
t = lambda m, P, lat, bw: round(1e3 * (2 * (P - 1) * lat + ar(m, P) / bw), 4)      # ring AllReduce in ms, for NVLink 4 and then InfiniBand NDR
print([[t(m, 8, lat, bw) for m in (4096, act)] for lat, bw in ((1e-6, 450e9), (2e-6, 50e9))])
# [[0.014, 0.536], [0.0281, 4.7256]]
part = 131072 / 4 * d * b * L                                              # context parallelism on 4 ranks: one rank's K, all layers
ring, uly = lambda g: 3 * 2 * g * part, lambda g: (2 + 2 * g) * one(part, 4)       # g = KV heads per query head
print([(gb(ring(g)), gb(uly(g))) for g in (1, 1 / 8)], round(one(8192 * 8 * d * b, 8) / 1e9, 2))   # [(257.7, 128.8), (32.2, 72.5)] 0.94
print([round(3 / (v * 8 + 3), 4) for v in (1, 2, 4)], 3 / 8)               # [0.2727, 0.1579, 0.0857] 0.375
```

**Gotchas & Edge Cases:**

- **The size $m$ is the whole tensor:** for AllGather it is the gathered output, and for ReduceScatter the input. Using one rank's shard undercounts by a factor of $P$ ([Collective Communication Primitives](../05_llm_systems/distributed_training.md#collective-communication-primitives)).
- **Small messages wait for hops:** a 4 KB AllReduce over 8 NVLink ranks takes about 0.014 ms at an assumed 1 µs per hop, nearly all of it latency. Bandwidth takes over above $m^\ast$, which is 3.6 MB here and 6.4 MB for 64 InfiniBand ranks at 2 µs. Decoding a small batch under TP is therefore slowed by hops, not by bytes.
- **TP traffic is nine times slower across nodes:** the same 320 AllReduces take 167 ms per step on NVLink 4 and 1,503 ms on one InfiniBand port. Keep $t$ inside one NVLink domain and no larger than the number of KV heads ([Tensor Parallelism and Sequence Parallelism](../05_llm_systems/distributed_training.md#tensor-parallelism-and-sequence-parallelism)).
- **SP needs its own gradient sum:** each rank's norm weights see only a slice of the sequence. Without an AllReduce of those gradients over the TP group, the ranks drift apart without an error.
- **Ring or Ulysses depends on the KV heads:** for one sequence of 131,072 tokens on 4 ranks, the ring sends 257.7 GB against 128.8 with MHA, but 32.2 against 72.5 when GQA keeps 8 of 64 heads. With that GQA the ring sends less below 9 ranks ([Context, Ring, and Expert Parallelism](../05_llm_systems/distributed_training.md#context-ring-and-expert-parallelism)).
- **The pipeline bubble has two definitions:** 4 stages and 8 micro-batches idle for 0.2727 of the step, or 0.375 relative to useful compute, as Megatron counts it. Four chunks per GPU cut the first to 0.0857 but send activations four times as often ([Pipeline Parallelism and Bubble Schedules](../05_llm_systems/distributed_training.md#pipeline-parallelism-and-bubble-schedules)).
- **A perfect ring looks 43% idle:** over 8 ranks the payload moves at only 57% of link speed, because each byte is sent almost twice. In `nccl-tests`, compare `busbw` and not `algbw` with the datasheet.
- **Uneven experts break the EP formula:** the factor $\frac{P-1}{P}$ assumes that tokens spread evenly. Kimi K3 (vendor report, July 2026) copies busy experts so that every rank processes the same number of tokens ([Ultra-Sparse Fine-Grained MoE and Auxiliary-Loss-Free Routing](../17_frontier/architectures_efficiency.md#ultra-sparse-fine-grained-moe-and-auxiliary-loss-free-routing), as of 2026-12).
- **One missing rank stops all the others:** every rank must call the same collectives in the same order with the same shapes. An empty batch or a data-dependent branch on one rank appears as a timeout on the rest.

**See:** [ZeRO and FSDP Sharding](../05_llm_systems/distributed_training.md#zero-and-fsdp-sharding) · [GPU Interconnects and Topology](../05_llm_systems/gpu_fundamentals.md#gpu-interconnects-and-topology) · [Capacity Factor and Token Dropping](../03_transformers/moe.md#capacity-factor-and-token-dropping) · [Tensors, Broadcasting, and Einsum](../00_math/linear_algebra.md#tensors-broadcasting-and-einsum) · [PyTorch, NumPy, and Systems API Traps](notation_glossary.md#pytorch-numpy-and-systems-api-traps) · **Learn more:** [NCCL user guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html) · [Megatron-LM](https://arxiv.org/abs/1909.08053) · [Reducing Activation Recomputation (SP)](https://arxiv.org/abs/2205.05198) · [Ring Attention](https://arxiv.org/abs/2310.01889) · [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)

---

### 3D-to-5D Parallelism Topology and Fault-Tolerance Sizing

**What:** Large runs multiply tensor ($t$), context ($c$), pipeline ($p$) and data ($P_{\mathrm{dp}}$) degrees, and the product is the world size. Expert parallelism divides these groups further for MoE models. More GPUs also fail more often, so the same count decides how often to checkpoint.

**Why/When:** Laying out any run beyond one node, and setting checkpoint and weight-sync intervals for pretraining or RL.

**Quick Reference:** What each axis splits and what it leaves alone:

| Axis | Splits | States per GPU | Activations per GPU | Global batch | Links |
| --- | --- | --- | --- | --- | --- |
| TP with SP, $t$ | Width | Divided by $t$ | Divided by $t$ | Unchanged | NVLink |
| CP, $c$ | Sequence | Unchanged | Divided by $c$ | Unchanged | NVLink, then nearby nodes |
| PP, $p$ | Depth | Divided by $p$ | Fewer layers, but about $p$ micro-batches in flight (1F1B) | Unchanged | InfiniBand |
| DP, $P_{\mathrm{dp}}$ | Batch | ZeRO-1 divides 12 of the 16 bytes, FSDP all 16 | Unchanged | Multiplied by $P_{\mathrm{dp}}$ | InfiniBand |
| EP, inside the groups above | Experts | Only expert weights shrink | Depends on routing | Unchanged | NVLink, then nearby nodes |

**Sizing formulas:** Examples use 70B parameters and the layout $t = 8$, $c = 2$, $p = 4$, $P_{\mathrm{dp}} = 16$ unless noted:

| Quantity | Formula | Example |
| --- | --- | --- |
| World size | $t c p P_{\mathrm{dp}}$ | 1,024 GPUs |
| Rank, with TP varying fastest | $\mathrm{pp} (t c P_{\mathrm{dp}}) + \mathrm{dp} (t c) + \mathrm{cp} \ t + \mathrm{tp}$ | Rank 341 is tp 5, cp 0, dp 5, pp 1 |
| States per GPU, ZeRO-1 over DP | $(4\Psi + 12\Psi / P_{\mathrm{dp}}) / (t p)$ | 10.39 GB, or 43.75 GB at $t = 8$, $p = 2$, $P_{\mathrm{dp}} = 2$ |
| Global batch | $B_{\mathrm{micro}} k_{\mathrm{accum}} P_{\mathrm{dp}}$ | 512 sequences at $B_{\mathrm{micro}} = 4$, $k_{\mathrm{accum}} = 8$ |
| Cluster MTBF | MTBF of one GPU divided by $N_{\mathrm{gpu}}$ | 10,000 h on 512 GPUs gives 19.53 h |
| Checkpoint interval (Young–Daly) | $\sqrt{2 \delta \mu}$ for write time $\delta$, cluster MTBF $\mu$ | 34.2 min for a 30 s write at 19.53 h |
| Time spent saving | $\delta / \tau$ | 1.46% for the same case |
| Checkpoint size | $12\Psi$ bytes | 840 GB, so a 30 s write needs 28 GB/s |
| RL weight sync | $S / \mathrm{BW}$ | 140 GB: 2.8 s at 50 GB/s, 0.35 s at 400 GB/s; 1.4 s in INT8 at 50 GB/s |
| Sync every $K$ optimizer steps | $S / K$ bytes per step, mean staleness $(K-1)/2$ | 2.8 GB and 24.5 steps at $K = 50$ |

**Failure planning:** Assumes one failure per GPU every 10,000 hours and a 10-minute restart, at the Young–Daly interval:

| GPUs | Cluster MTBF | Interval, 30 s write | Goodput, 30 s write | Interval, 300 s write | Goodput, 300 s write |
| --- | --- | --- | --- | --- | --- |
| 512 | 19.53 h | 34.2 min | 0.963 | 108.3 min | 0.903 |
| 1,024 | 9.77 h | 24.2 min | 0.943 | 76.5 min | 0.860 |
| 4,096 | 2.44 h | 12.1 min | 0.859 | 38.3 min | 0.710 |
| 16,384 | 0.61 h | 6.1 min | 0.642 | 19.1 min | 0.426 |

**Key eq:** World size, states per GPU, cluster MTBF $\mu$ and weight-sync time. Then the checkpoint interval $\tau$ for write time $\delta$, and training goodput, the share of time that adds progress, for restart time $R$ and random failures (Daly's model). It is unrelated to the request goodput of serving:

$$
P_{\mathrm{world}} = t c p P_{\mathrm{dp}}, \qquad M_{\mathrm{states}} \approx \frac{4\Psi + 12\Psi / P_{\mathrm{dp}}}{t p}, \qquad \mu = \frac{\mathrm{MTBF}_{\mathrm{GPU}}}{N_{\mathrm{gpu}}}, \qquad T_{\mathrm{sync}} \approx \frac{S}{\mathrm{BW}}
$$

$$
\tau^\ast \approx \sqrt{2 \delta \mu}, \qquad \mathrm{goodput} = \frac{\tau}{\mu \ e^{R/\mu} \left( e^{(\tau + \delta)/\mu} - 1 \right)}
$$

**Example:**

```python
from math import exp, sqrt
t, c, p, dp, psi = 8, 2, 4, 16, 70e9                                       # TP, CP, PP and DP degrees; parameters
print(t * c * p * dp, round((4 * psi + 12 * psi / dp) / (t * p) / 1e9, 2))     # 1024 10.39
r = 341; print(dict(tp=r % t, cp=r // t % c, dp=r // (t * c) % dp, pp=r // (t * c * dp)))      # {'tp': 5, 'cp': 0, 'dp': 5, 'pp': 1}
def plan(gpus, save, restart=600, gpu_mtbf=10_000 * 3600):                 # seconds
    mu = gpu_mtbf / gpus; tau = sqrt(2 * save * mu)                        # cluster MTBF, Young-Daly interval
    goodput = tau / (mu * exp(restart / mu) * (exp((tau + save) / mu) - 1))
    return round(mu / 3600, 2), round(tau / 60, 1), round(goodput, 3)      # hours, minutes, share of time
print(plan(512, 30), plan(512, 300))                                       # (19.53, 34.2, 0.963) (19.53, 108.3, 0.903)
print(plan(16384, 30), plan(16384, 300))                                   # (0.61, 6.1, 0.642) (0.61, 19.1, 0.426)
print(2 * psi / 50e9, 2 * psi / 400e9, [(k, 140 / k, (k - 1) / 2) for k in (1, 50)])     # 2.8 0.35 [(1, 140.0, 0.0), (50, 2.8, 24.5)]
```

**Gotchas & Edge Cases:**

- **World size is not the batch multiplier:** only $P_{\mathrm{dp}}$ scales the global batch. Counting all 1,024 GPUs as data parallel overstates it 64 times and misplaces the learning rate ([Batch Size, LR Scaling, and Gradient Accumulation](../02_deep_learning/training_dynamics.md#batch-size-lr-scaling-and-gradient-accumulation)).
- **CP does not shrink model states:** every CP rank holds its full share of the weights. Going from $c = 1$ to $c = 2$ on 1,024 GPUs halves $P_{\mathrm{dp}}$ and raises states from 9.57 to 10.39 GB per GPU.
- **EP is not a fifth factor:** it divides groups that already exist, so the product stays $t c p P_{\mathrm{dp}}$. Expert gradients average over the smaller expert group, and dividing by the full data-parallel size scales them wrongly.
- **Rank order must match the wiring:** if TP does not vary fastest, a TP group spans nodes. Megatron's default order is tp-cp-ep-dp-pp, and a mismatch between launcher and checkpoint breaks resharding. Let `init_device_mesh` compute the ranks ([3D-to-5D Parallelism Composition](../05_llm_systems/distributed_training.md#3d-to-5d-parallelism-composition)).
- **ZeRO-3 and pipelines work against each other:** ZeRO-3 gathers the weights again for every micro-batch, and pipelines need many micro-batches. Recipes with PP therefore usually take ZeRO-1 or ZeRO-2.
- **Hardware MTBF is the optimistic case:** 10,000 hours per GPU predicts a failure every 9.77 hours on 1,024 GPUs, while HG cites about every 8 hours for Meta's A100 jobs of that size. Measure your own rate, with software and network included.
- **Slow checkpoints hurt large clusters most:** writing in 300 s instead of 30 s lowers goodput from 0.963 to 0.903 on 512 GPUs, and from 0.642 to 0.426 on 16,384. Write shards in parallel and in the background ([MFU, Activation Checkpointing, and Fault Tolerance](../05_llm_systems/distributed_training.md#mfu-activation-checkpointing-and-fault-tolerance)).
- **An RL checkpoint is more than the actor:** plan 840 GB for every trainable 70B model, then add the KL coefficient, rollout buffer, random states, data position and weight version ([Hybrid RL Engines and Fault-Tolerant Checkpointing](../07_rl_for_llms/rl_training_systems.md#hybrid-rl-engines-and-fault-tolerant-checkpointing)).
- **New weights make other state stale:** after a sync, reset the prefix cache and finish or version the requests in flight. vLLM's level-2 sleep (as of 2026-12) also discards the speculative drafter unless it is preserved by name ([Weight Synchronization and Sleep-Mode Offloading](../07_rl_for_llms/rl_training_systems.md#weight-synchronization-and-sleep-mode-offloading)).

**See:** [Context, Ring, and Expert Parallelism](../05_llm_systems/distributed_training.md#context-ring-and-expert-parallelism) · [Pipeline Parallelism and Bubble Schedules](../05_llm_systems/distributed_training.md#pipeline-parallelism-and-bubble-schedules) · [Async RL, Off-Policy Staleness, and DualKV](../07_rl_for_llms/rl_training_systems.md#async-rl-off-policy-staleness-and-dualkv) · [Pretraining Instabilities and Loss Spikes](../04_llm_training/pretraining_scaling.md#pretraining-instabilities-and-loss-spikes) · [Numerical, Gradient, and Pretraining Instabilities](failure_modes_fixes.md#numerical-gradient-and-pretraining-instabilities) · **Learn more:** [Megatron 3D and interleaved PP](https://arxiv.org/abs/2104.04473) · [torch.distributed.checkpoint](https://docs.pytorch.org/docs/stable/distributed/checkpoint.html) · [HybridFlow](https://arxiv.org/abs/2409.19256) · [vLLM sleep mode](https://docs.vllm.ai/en/latest/features/sleep_mode/) · [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)
