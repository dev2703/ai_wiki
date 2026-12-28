# RL Training Systems for LLMs
> Scope: memory budgets, placement, rollout bottlenecks, weight sync, async training, hybrid engines and recovery · **Related:** [rlhf_pipeline.md](rlhf_pipeline.md) · [policy_optimization.md](policy_optimization.md) · [distributed_training.md](../05_llm_systems/distributed_training.md) · **Source:** HG Ch. 12 + systems papers

### Four-Model Memory Footprint and Placement

**What:** PPO-style RLHF must hold actor, reference, critic and reward model, plus optimizer state for whatever trains, activations and generation KV cache. At 70B scale this is terabytes, so placement, sharding and dropping or quantizing models decide feasibility before compute speed does.

**Why/When:** Sizing a cluster for the [Four-Model RLHF Pipeline](rlhf_pipeline.md#four-model-rlhf-pipeline), and choosing between PPO, GRPO and LoRA-based setups.

**Key eq:** $\Psi$ parameters per model; a trainable model needs 16 bytes each (BF16 weights and gradients, FP32 master and Adam moments):

$$
M \approx 16 \Psi \cdot n_{\mathrm{train}} + b_{\mathrm{frozen}} \Psi \cdot n_{\mathrm{frozen}} + M_{\mathrm{act}} + M_{\mathrm{KV}}
$$

**Example:**

```python
import math
P = 70e9                                   # parameters per model
actor = (2 + 2 + 12) * P                   # weights, grads, FP32 master + m + v
ref = rm = 2 * P                           # frozen BF16
lo, hi = actor + ref + rm + 50e9 + 20e9, actor + ref + rm + 100e9 + 60e9
gb = lambda b: round(b / 1e9)
print(gb(actor), gb(lo), gb(hi))                     # 1120 1470 1560
print(math.ceil(lo / 80e9), math.ceil(hi / 80e9))    # 19 20
print(gb(lo / 64), gb(hi / 64))                      # 23 24
print(gb(lo + actor), gb(hi + actor))                # 2590 2680
```

**Gotchas & Edge Cases:**

- **The 70B headline omits a separate critic:** HG's 1470–1560 GB counts actor state, reference, reward model, activations (50–100 GB) and KV (20–60 GB). A second trainable 70B critic adds 1120 GB, giving 2590–2680 GB.
- **GPU-count floors are not deployable:** 19–20 80 GB GPUs assumes perfect packing and no collective buffers or fragmentation. HG's 64-GPU layout averages about 23–24 GB per GPU, leaving headroom.
- **GB versus GiB:** 140 GB of BF16 weights is about 130.4 GiB, and `nvidia-smi` reports MiB. Mixing units silently eats the safety margin.
- **Sharding is not uniform:** FSDP or ZeRO-3 shards training state, while each generation engine holds its own weight copy split only by its TP degree. Budget rollout replicas separately.
- **Allocators fight when colocated:** the inference engine preallocates a fraction of the GPU for KV blocks and the trainer keeps a cached pool. Cap the engine's share and release caches between phases, or the second phase runs out of memory.
- **LoRA removes the reference copy:** disable adapters and the base weights are the reference. This fails if the base itself was updated or the SFT anchor is a merged checkpoint you then keep training.
- **INT8 reference or reward model is not free:** it saves 70 GB each at 70B but shifts log-probs and reward scores, biasing KL and ranking. Validate against BF16 on held-out pairs.
- **Critic-free is the biggest saving:** GRPO and RLOO drop the critic and its optimizer state at the cost of multiple rollouts per prompt, which moves the bill to generation and KV.

**See:** [KV Cache Mechanics and Memory Sizing](../05_llm_systems/inference_serving.md#kv-cache-mechanics-and-memory-sizing) · [ZeRO and FSDP Sharding](../05_llm_systems/distributed_training.md#zero-and-fsdp-sharding) · [QLoRA and Quantized Fine-Tuning](../04_llm_training/peft.md#qlora-and-quantized-fine-tuning) · [Value and Reward Heads](../03_transformers/prediction_heads.md#value-and-reward-heads) · **Learn more:** [OpenRLHF (arXiv:2405.11143)](https://arxiv.org/abs/2405.11143) · [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)

---

### Colocated vs Disaggregated RL Architectures

**What:** **Colocated** stacks alternate generation, scoring and training on the same GPUs. **Disaggregated** stacks give rollout and training separate pools, linked by weight synchronization and a sample buffer, so phases overlap and scale independently at the price of idle capacity, staleness or transfer.

**Why/When:** The first placement decision in veRL, OpenRLHF, DeepSpeed-Chat or any custom Ray-based RL stack.

**Key eq:** $W$ is work in GPU-seconds, $N$ GPUs, $n$ of them for generation:

$$
T_{\mathrm{colo}} \approx \frac{W_{\mathrm{gen}} + W_{\mathrm{train}}}{N} + T_{\mathrm{switch}}, \qquad T_{\mathrm{dis}} \approx \max\left(\frac{W_{\mathrm{gen}}}{n}, \frac{W_{\mathrm{train}}}{N - n}\right) + T_{\mathrm{sync}}
$$

**Example:**

```python
N, Wg, Wt, switch = 64, 40 * 64, 22 * 64, 4.0                  # GPU-seconds; switch overhead
colo = lambda wg, sw=switch: (wg + Wt) / N + sw
dis = lambda n, wg: max(wg / n, Wt / (N - n))
best = min(range(1, N), key=lambda n: dis(n, Wg))
print("no_switch:", colo(Wg, 0.0), "vs", round(dis(best, Wg), 2))  # no_switch: 62.0 vs 62.44
print(f"4s_switch: colo={colo(Wg):.1f} best({best}/{N-best})={dis(best, Wg):.2f} 32/32={dis(32, Wg):.1f}")
# 4s_switch: colo=66.0 best(41/23)=62.44 32/32=80.0
print(f"2x_CoT:    colo={colo(2*Wg):.1f} fixed({best}/{N-best})={dis(best, 2*Wg):.2f}")
# 2x_CoT:    colo=106.0 fixed(41/23)=124.88
```

**Gotchas & Edge Cases:**

- **Overlap is not free speed:** splitting a fixed cluster shrinks each phase's GPU count. With linear scaling and zero switch cost, colocation is never slower; disaggregation wins on switching cost, poor scaling or phase-specific hardware.
- **Quoted speedups assume fixed phase times:** HG cites 30–40% from overlapping generation with the previous training step (monolithic 50–75 s versus 35–50 s). Recheck with your GPU split.
- **The best split drifts:** response length grows during reasoning RL, so generation work rises mid-run. A fixed pool ratio that was balanced at step 0 starves the trainer later.
- **Overlap implies staleness:** generating step $N+1$ while training step $N$ means rollouts come from weights at least one update old. Log the generating version with each sample.
- **Different engines, different numbers:** vLLM or SGLang rollouts (often other TP degree or INT8/FP8) and the training engine disagree on log-probs. Monitor ratio drift at zero staleness.
- **Weights must be re-laid out:** FSDP or Megatron shards rarely match the inference engine's fused QKV, TP split or names. A silently unmatched tensor leaves stale or random weights.
- **Backpressure is required:** a fast rollout pool fills the buffer with ever older samples; a slow one idles the trainer. Bound the queue and drop or down-weight old versions.
- **Hybrid modes exist:** DeepSpeed-Chat switches the same GPUs between inference and training layouts, veRL can colocate actor and rollout workers, and OpenRLHF schedules separate model groups with Ray.

**See:** [3D-to-5D Parallelism Composition](../05_llm_systems/distributed_training.md#3d-to-5d-parallelism-composition) · [Disaggregated Serving and Latency SLAs](../05_llm_systems/inference_serving.md#disaggregated-serving-and-latency-slas) · [Prefill vs Decode Compute Characteristics](../05_llm_systems/inference_serving.md#prefill-vs-decode-compute-characteristics) · [Weight Synchronization and Sleep-Mode Offloading](#weight-synchronization-and-sleep-mode-offloading) · **Learn more:** [HybridFlow (arXiv:2409.19256)](https://arxiv.org/abs/2409.19256) · [OpenRLHF (arXiv:2405.11143)](https://arxiv.org/abs/2405.11143)

---

### Rollout Generation Bottleneck and Stragglers

**What:** Online RL usually spends most of each step generating. Decoding is memory-bandwidth bound at small batch, and a synchronous trainer waits for the longest response in the batch, so one very long chain of thought leaves most slots and GPUs idle.

**Why/When:** PPO, GRPO and DAPO training, especially long-CoT reasoning and multi-turn agentic rollouts.

**Key eq:** Per decode step at batch $B$, $\Psi$ BF16 parameters (weight reads only), then synchronous slot utilization for lengths $L_i$:

$$
I = \frac{2 \Psi B \ \mathrm{FLOP}}{2 \Psi \ \mathrm{byte}} = B, \qquad U_{\mathrm{sync}} = \frac{\sum_{i=1}^{B} L_i}{B \cdot \max_i L_i}
$$

**Example:**

```python
import numpy as np
P, bw, peak = 70e9, 2e12, 312e12       # A100: 2 TB/s HBM, 312 TFLOPS dense BF16
tok_s = bw / (2 * P)                   # batch 1: reread 140 GB per token
print(peak / bw, round(tok_s, 1), round(512 / tok_s, 1))  # 156.0 14.3 35.8
L = np.array([500] * 127 + [16000])    # 127 short rollouts, 1 straggler
print(int(L.sum()), int(L.max() * len(L)), round(float(L.mean() / L.max()), 4))  # 79500 2048000 0.0388
```

**Gotchas & Edge Cases:**

- **The single-GPU figure is only a bound:** 140 GB of weights does not fit on one 80 GB A100, so real setups use TP, which adds bandwidth and communication.
- **Batching raises intensity, not without limit:** weight reads amortize over $B$, but KV reads grow with batch and context. Below the 156 FLOP/byte crossover, more FLOPs do not help.
- **Continuous batching does not remove the step barrier:** it refills slots, yet a synchronous update still waits for the last required sample. Use partial or interruptible rollouts, or asynchronous training.
- **First-to-finish biases toward short answers:** aborting stragglers once enough samples arrive drops hard prompts and long reasoning. Resume them later instead of discarding them.
- **Length caps are a policy intervention:** `max_tokens` truncation yields zero reward for unfinished answers and pushes the model shorter. Track the truncation fraction by difficulty.
- **Static data-parallel splits amplify stragglers:** equal prompt counts per replica leave some replicas long finished. Dispatch dynamically from a shared queue.
- **KV pressure causes preemption:** many long rollouts exhaust KV blocks, forcing recomputation or swapping that looks like a mystery slowdown. Budget concurrency by expected tokens.
- **Faster sampling changes log-probs:** INT8/FP8 weights and speculative decoding speed rollouts, but the recorded probabilities must be those of the target sampler. Recompute in the trainer to measure drift.
- **Share the prompt:** for $G$ rollouts per prompt, parallel sampling with prefix caching computes the prompt once; independent requests with caching off pay prefill $G$ times.

**See:** [Continuous Batching and Chunked Prefill](../05_llm_systems/inference_serving.md#continuous-batching-and-chunked-prefill) · [Prefix Caching and RadixAttention](../05_llm_systems/inference_serving.md#prefix-caching-and-radixattention) · [Arithmetic Intensity and Roofline Model](../05_llm_systems/gpu_fundamentals.md#arithmetic-intensity-and-roofline-model) · [Speculative Decoding in Production Serving](../05_llm_systems/speculative_decoding.md#speculative-decoding-in-production-serving) · [Async RL, Off-Policy Staleness, and DualKV](#async-rl-off-policy-staleness-and-dualkv) · **Learn more:** [AReaL (arXiv:2505.24298)](https://arxiv.org/abs/2505.24298)

---

### Weight Synchronization and Sleep-Mode Offloading

**What:** Updated actor weights must reach rollout engines, by NCCL broadcast or in-place reload. Colocated stacks also use vLLM **sleep mode** to free GPU memory for training: level 1 moves weights to CPU RAM, level 2 discards them; both discard the KV cache.

**Why/When:** Every generate-train cycle in online RL; sync cadence trades bandwidth against policy staleness.

**Key eq:** $S$ bytes of weights, link bandwidth $\mathrm{BW}$, sync every $K$ optimizer steps:

$$
T_{\mathrm{sync}} \approx \frac{S}{\mathrm{BW}}, \qquad S_{\mathrm{step}} = \frac{S}{K}, \qquad \mathrm{mean\ staleness} = \frac{K - 1}{2} \ \mathrm{steps}
$$

**Example:**

```python
S, bw = 2 * 70e9, 50e9          # 70B BF16 bytes; 400 Gb/s InfiniBand = 50 GB/s
print(S / bw, S / 2 / bw)       # 2.8 1.4   seconds: BF16, INT8 payload
for k in (1, 50):               # sync interval in optimizer steps
    print(k, S / k / 1e9, sum(range(k)) / k)   # GB per step, mean staleness
# 1 140.0 0.0
# 50 2.8 24.5
```

**Gotchas & Edge Cases:**

- **Level 1 needs host RAM:** all engine weights are backed up on the CPU, so eight TP ranks on one node together need the full model free in host memory, on top of trainer offload.
- **Level 2 wakes with undefined parameters:** (vLLM, as of 2026-12) wake weights with `wake_up(tags=["weights"])`, load them (`collective_rpc("reload_weights")` or your own transfer), then `wake_up(tags=["kv_cache"])`. Generating earlier returns garbage.
- **Cached KV belongs to old weights:** prefix-cache and external KV entries are keyed by tokens, not weight version. Keep the default reset on sleep, and reset explicitly on in-place updates.
- **Drain before swapping:** updating weights under in-flight requests yields one response from two policies and unusable behaviour log-probs. Pause, finish or abort first, or version every segment.
- **HTTP sleep endpoints are development endpoints:** (vLLM, as of 2026-12) they require `VLLM_SERVER_DEV_MODE=1` and must not be exposed to users.
- **Sleeping does not free everything:** driver contexts, CUDA graphs (by default) and some buffers remain, so size the trainer from measured free memory.
- **Frozen or auxiliary weights get lost:** level 2 discards speculative draft weights unless preserved by name; a reload that omits them silently kills acceptance.
- **Delta and quantized transfer accumulates error:** INT8 deltas halve HG's 2.8 s full sync to about 1.4 s, but drift. Send periodic full snapshots and compare checksums or log-probs.
- **Broadcast groups are fragile:** a hung or restarted rank stalls the NCCL collective until timeout. Rebuild the group on membership change and tag the weight version after success.

**See:** [Collective Communication Primitives](../05_llm_systems/distributed_training.md#collective-communication-primitives) · [GPU Interconnects and Topology](../05_llm_systems/gpu_fundamentals.md#gpu-interconnects-and-topology) · [PagedAttention and Virtual KV Blocks](../05_llm_systems/inference_serving.md#pagedattention-and-virtual-kv-blocks) · [Colocated vs Disaggregated RL Architectures](#colocated-vs-disaggregated-rl-architectures) · **Learn more:** [vLLM Sleep Mode](https://docs.vllm.ai/en/latest/features/sleep_mode/)

---

### Async RL, Off-Policy Staleness, and DualKV

**What:** **Async RL** keeps generating while training, so samples come from an older policy $\pi_{\mathrm{gen}}$ and need importance correction and a staleness bound $\eta_{\mathrm{stale}}$. Separately, **DualKV** speeds grouped updates by storing each shared prompt once, with exact attention over prompt and own-response keys and values.

**Why/When:** Long-CoT training where stragglers waste GPUs (AReaL), and GRPO/DAPO updates with many rollouts per long prompt.

**Key eq:** AReaL's decoupled PPO, with behaviour policy $\pi_{\mathrm{gen}}$ and recent target $\pi_{\theta_{\mathrm{old}}}$, then DualKV token compression for $N$ rollouts, prompt $P$, response $R$:

$$
J = \mathbb{E}_{a \sim \pi_{\mathrm{gen}}}\left[\min\left(\frac{\pi_\theta}{\pi_{\mathrm{gen}}} \hat{A}, \frac{\pi_{\theta_{\mathrm{old}}}}{\pi_{\mathrm{gen}}} \mathrm{clip}\left(\frac{\pi_\theta}{\pi_{\theta_{\mathrm{old}}}}, 1 - \epsilon_{\mathrm{clip}}, 1 + \epsilon_{\mathrm{clip}}\right) \hat{A}\right)\right]
$$

$$
\rho_{\mathrm{KV}} = \frac{N (P + R)}{P + N R}
$$

**Example:**

```python
rho = lambda N, P, R: round(N * (P + R) / (P + N * R), 1)   # DualKV compression
print(rho(32, 8192, 1024), rho(4, 8192, 2048), rho(8, 8192, 2048))  # 7.2 2.5 3.3
gen, old, new, A, eps = 0.2, 0.4, 0.5, 1.0, 0.2    # token probs; advantage; clip
clip = max(1 - eps, min(1 + eps, new / old))
J = min(new / gen * A, old / gen * clip * A)       # decoupled PPO
print(round(new / old, 2), round(new / gen, 2), round(J, 2))  # 1.25 2.5 2.4
```

**Gotchas & Edge Cases:**

- **Recomputed old log-probs hide staleness:** using current weights as the behaviour policy sets the ratio to 1 and treats stale data as on-policy. Store generation-time log-probs and the weight version.
- **Clipping truncates, it does not correct:** $\epsilon_{\mathrm{clip}}$ bounds the update's ratio but cannot fix a sampling distribution far from $\pi_\theta$. Cap version lag and filter or down-weight older samples.
- **One response can span versions:** interruptible rollouts resume under newer weights, so behaviour log-probs differ per segment. Keep them per token, never per trajectory.
- **Importance weights are heavy-tailed:** $\pi_\theta / \pi_{\mathrm{gen}}$ is unbounded when the behaviour probability is tiny. Work with log-differences and monitor effective sample size.
- **Stale advantages too:** critic values and group baselines computed for older policies bias $\hat{A}$, not only the ratio.
- **DualKV gain depends on co-batched rollouts:** $N$ is the number of same-prompt responses in a micro-batch, not the GRPO group size. $\rho_{\mathrm{KV}} = 7.2$ needs all 32 together; 4 or 8 at $R = 2048$ give 2.5 or 3.3.
- **Token compression is not speedup:** HG reports 1.63–2.09x faster policy updates on Qwen3-8B GRPO with 8K context; response-heavy batches gain little because $\rho_{\mathrm{KV}} \to 1$ as $R$ grows.
- **Prompt sharing needs causal, deterministic prefixes:** it holds for decoder-only causal attention. Per-copy dropout, bidirectional blocks or prompt-dependent padding break the equivalence.
- **DualKV is not prefix caching:** prefix caching reuses prompt KV during inference; DualKV removes replicated prompt work in the training forward and backward.

**See:** [On-Policy vs Off-Policy Learning](../06_rl/mdp_foundations.md#on-policy-vs-off-policy-learning) · [Monte Carlo and Importance Sampling](../00_math/probability_stats.md#monte-carlo-and-importance-sampling) · [Sequence-Level and Clipped Importance Ratios](policy_optimization.md#sequence-level-and-clipped-importance-ratios) · [FlashAttention Forward and Recomputation Backward](../05_llm_systems/flashattention.md#flashattention-forward-and-recomputation-backward) · **Learn more:** [AReaL (arXiv:2505.24298)](https://arxiv.org/abs/2505.24298) · [DualKV (arXiv:2605.15422)](https://arxiv.org/abs/2605.15422)

---

### Hybrid RL Engines and Fault-Tolerant Checkpointing

**What:** veRL's **HybridFlow** pairs a single controller, which writes the RL loop as one program, with multi-process worker groups that run distributed generation, training and scoring. Recovery needs checkpoints of the whole RL loop, not only actor weights.

**Why/When:** Swapping algorithms or backends (FSDP, Megatron, vLLM, SGLang) without rewriting the loop, and surviving multi-day runs.

**Key eq:** Trainer checkpoint size per trainable model (FP32 master plus Adam moments), and cluster failure interval:

$$
S_{\mathrm{ckpt}} \approx 12 \Psi \ \mathrm{bytes}, \qquad \mathrm{MTBF}_{\mathrm{cluster}} \approx \frac{\mathrm{MTBF}_{\mathrm{GPU}}}{N_{\mathrm{gpu}}}
$$

**Example:**

```python
import numpy as np
run = lambda f, x, n: np.concatenate([f(c) for c in np.array_split(x, n)])  # dispatch, gather
resp = run(lambda p: p * 10, np.arange(8), 4)         # rollout group, 4 ranks
rew = run(lambda y: (y % 20 == 0) * 1.0, resp, 2)     # reward group, 2 ranks
adv = rew - rew.mean()                                # on the single controller
print(resp.tolist())       # [0, 10, 20, 30, 40, 50, 60, 70]
print(adv[:4].tolist())    # [0.5, -0.5, 0.5, -0.5]
print(12 * 70e9 / 1e9, 10_000 / 512)                  # 840.0 19.53125  (GB, hours)
```

**Gotchas & Edge Cases:**

- **RL state goes beyond SFT:** save actor, critic, both optimizers and schedulers, scaler, KL coefficient and controller state, replay or sample buffer, RNG per rank, prompt cursor and weight version.
- **Pin the frozen models too:** record reference and reward-model hashes, verifier version, tokenizer and chat template. Resuming against a new reward model changes the objective mid-run.
- **Single controller is a single point of failure:** routing all data through it also adds transfer overhead. Pass references or shard handles for large tensors and checkpoint controller state.
- **Actors restart empty:** a restarted Ray actor reruns its constructor and loses in-memory weights and buffers. Restore and re-sync before it rejoins, and make retried calls idempotent.
- **Async saves can tear:** the trainer must snapshot tensors before the next in-place optimizer step, and publish a checkpoint only after every shard and the manifest are written.
- **Recovery differs by pool:** rollout workers are nearly stateless and reload the latest weights; trainers must restore sharded state and rebuild NCCL groups, possibly at a new world size.
- **In-flight rollouts are a choice:** dropping them after restart is simplest but biases away from long samples; keeping them requires their behaviour log-probs and version.
- **Size the I/O:** HG's 70B actor is about 840 GB per full checkpoint before a critic is counted. Keep several, since the latest can be corrupt or already diverged.
- **Framework APIs move fast:** veRL trainer classes, dispatch decorators and placement configs change between releases. Pin the version and read the matching docs.

**See:** [MFU, Activation Checkpointing, and Fault Tolerance](../05_llm_systems/distributed_training.md#mfu-activation-checkpointing-and-fault-tolerance) · [ZeRO and FSDP Sharding](../05_llm_systems/distributed_training.md#zero-and-fsdp-sharding) · [LLM RL Optimizer Settings and Training Diagnostics](policy_optimization.md#llm-rl-optimizer-settings-and-training-diagnostics) · [Four-Model Memory Footprint and Placement](#four-model-memory-footprint-and-placement) · **Learn more:** [veRL HybridFlow Guide](https://verl.readthedocs.io/en/latest/hybrid_flow.html) · [HybridFlow (arXiv:2409.19256)](https://arxiv.org/abs/2409.19256) · [Ray Actors](https://docs.ray.io/en/latest/core/actors/index.html)
