# Architecture and Efficiency Frontier
> Scope: sparse and linear-time attention, ultra-sparse mixture-of-experts, FP8 and FP4 training, diffusion language models, optimizers, scaling laws and disaggregated serving (snapshot as of 2026-12) · **Related:** [README.md](README.md) · [reasoning_agents.md](reasoning_agents.md) · [world_models.md](world_models.md) · [attention.md](../03_transformers/attention.md) · [moe.md](../03_transformers/moe.md) · [compression.md](../04_llm_training/compression.md) · [inference_serving.md](../05_llm_systems/inference_serving.md) · [linear_rnns_hybrids.md](../13_state_space_models/linear_rnns_hybrids.md) · **Source:** primary papers and posts linked in each card

### Native Sparse Attention and Sub-Quadratic Long-Context Backbones

**What:** Two routes to cheaper long context. Sparse attention trains the model to read short summaries plus a few selected blocks, while linear-time layers such as Mamba-3 or Kimi Delta Attention (KDA) keep a state of fixed size. Kimi K3 (vendor report, July 2026) still used full attention in a quarter of its layers, and K3.1 Pro (October 2026) made those layers sparse too.

**Why/When:** Worth it when inputs pass tens of thousands of tokens, as in agents, code bases and long documents, while at 8K the gain is small. The building blocks are in [Hybrid Transformer-SSM Architectures](../13_state_space_models/linear_rnns_hybrids.md#hybrid-transformer-ssm-architectures) and [Gated Linear Attention, DeltaNet, and Gated DeltaNet](../13_state_space_models/linear_rnns_hybrids.md#gated-linear-attention-deltanet-and-gated-deltanet).

**Key eq:** Native Sparse Attention (NSA) reads one summary per $d$ tokens of a context of $s$ tokens, plus $n$ selected blocks of $l$ tokens and the last $w$ tokens. KDA instead updates a state $S_t$ of fixed size. Its first factor removes what was stored under key $k_t$, $\beta_t$ is the write strength, and $\alpha_t$ sets how fast each channel fades:

$$
N_{\mathrm{load}} = \frac{s}{d} + n l + w, \qquad S_t = \left( I - \beta_t k_t k_t^\top \right) \mathrm{Diag}(\alpha_t) S_{t-1} + \beta_t k_t v_t^\top
$$

**Example:**

```python
import numpy as np
def load(s): return s // 16 + 16 * 64 + 512                    # NSA: one summary per 16 tokens, 16 blocks of 64 tokens, window of 512
print([(load(s), round(s / load(s), 1)) for s in (8192, 65536, 2**20)])    # [(2048, 4.0), (5632, 11.6), (67072, 15.6)]
def recall(n, d=64):                                           # KDA-style state without fading: write n pairs, then read all of them
    rng = np.random.default_rng(0); S = np.zeros((d, d))
    K = rng.normal(size=(n, d)); K /= np.linalg.norm(K, axis=1, keepdims=True); V = rng.choice([-1, 1], size=(n, d))
    for k, v in zip(K, V): S += np.outer(k, v - k @ S)
    hit = (np.sign(K @ S) == V).mean(1)                        # share of correct signs, 0.5 is guessing
    return [round(float(h.mean()), 2) for h in (hit[:n // 4], hit[-n // 4:])]    # oldest quarter, newest quarter
print([recall(n) for n in (16, 64, 256)])                      # [[0.99, 1.0], [0.72, 0.97], [0.51, 0.8]]
print(round(24 / 93, 2), round(93 / 24, 1))                    # 0.26 3.9
```

**Gotchas & Edge Cases:**

- **Kimi K3 is not sub-quadratic as a whole:** 69 of its 93 layers use KDA and 24 use gated full attention (vendor report, July 2026). Those 24 set the growth. Even if KDA cost nothing, attention would be at most 3.9 times cheaper. K3.1 Pro swaps those 24 for sparse attention that reads at most 2,048 positions per query, although its indexer still scores every earlier one. For a backbone whose cost grows linearly, look at Mamba-3 (ICLR 2026, March 2026).
- **NSA's 11.6x is expected, not measured:** NSA (preprint, February 2025) derives its decoding gain at 64K from the amount of memory it reads. Measured were 9.0x in the forward and 6.0x in the backward pass. At 8K these shrink to 2.1x and 1.1x.
- **The stride is the ceiling:** with one summary per 16 tokens, NSA still reads 5,632 tokens at 64K and would read 67,072 at 1M. The saving grows from 4.0x to 11.6x to 15.6x and can never pass 16. Total cost stays quadratic with a smaller constant.
- **A fixed state loses the oldest facts first:** in the toy, a 64-wide state that has seen 256 pairs gets 80% of signs right for the newest quarter and 51%, a coin flip, for the oldest. In the Mamba-3 paper the best pure 1.5B version scores 36.3 and 29.3 on two extraction tests, and a Transformer 48.9 and 58.4. One attention layer per five linear ones lifts this to 58.5 and 65.9.
- **A 1M window is not 1M recall:** on a test with eight similar needles (MRCR), DeepSeek-V4-Pro (vendor preview report, April 2026) scores 0.92 at 128K and 0.59 at 1M. V4-Flash falls from 0.87 to 0.49. Measure at the length you plan to use.
- **Prefix caching needs a saved state:** K3 can reuse a prefix only at a point where a KDA state was stored next to the attention cache. States are large, which forces shared blocks of 1,024 to 6,144 tokens, and its authors call caching at that size nearly useless. They hash every 512 tokens inside larger blocks instead.
- **Rejected drafts are hard to undo:** after speculative decoding, a KV cache can simply be cut back. A recurrent state has already absorbed the rejected tokens. K3 stores the small projected input of each draft token and rebuilds the state from the accepted ones.
- **Do not compare past the training length:** the 1.5B models in the Mamba-3 paper were trained on 2K-token inputs. In its simplest needle test at 4,096 tokens the Transformer scores 0 and Mamba-3 93. The authors suspect the baseline's position encoding, so this says little about attention itself.
- **Native does not mean from step one:** DeepSeek-V4-Flash used dense attention for its first 1T tokens and turned sparse once sequences reached 64K. V4-Pro stayed dense for longer. Plan that switch, and check the loss across it.
- **Ask what the baseline was:** by its own report, V4-Pro needs 27% of the compute and 10% of the KV cache of DeepSeek-V3.2 at 1M tokens, but V3.2 was already sparse. The K3 report's 2.5x scaling efficiency over K2 combines architecture, data and training recipe.

**See:** [Choosing Between Full Attention, SSMs, and Hybrids](../13_state_space_models/linear_rnns_hybrids.md#choosing-between-full-attention-ssms-and-hybrids) · [State Capacity, Recall Limits, and Associative Memory](../13_state_space_models/mamba.md#state-capacity-recall-limits-and-associative-memory) · [Attention Sinks and Sliding Window](../03_transformers/attention.md#attention-sinks-and-sliding-window) · [FlexAttention, Paged, and Sparse Kernels](../05_llm_systems/flashattention.md#flexattention-paged-and-sparse-kernels) · [Prefix Caching and RadixAttention](../05_llm_systems/inference_serving.md#prefix-caching-and-radixattention) · [Real-Time Interactive Video World Models and Autoregressive Diffusion](world_models.md#real-time-interactive-video-world-models-and-autoregressive-diffusion) · **Learn more:** [NSA](https://arxiv.org/abs/2502.11089) · [Kimi K3](https://arxiv.org/abs/2607.24653) · [Mamba-3](https://arxiv.org/abs/2603.15569) · [DeepSeek-V4](https://arxiv.org/abs/2606.19348) · [Kimi K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)

---

### Ultra-Sparse Fine-Grained MoE and Auxiliary-Loss-Free Routing

**What:** As of 2026-12 the largest open models use only about 1 to 10% of their weights per token by sending it to a few small experts out of hundreds. Load is balanced by adding a bias to each expert's score during selection only, instead of an extra loss term. Kimi K3 (July 2026) computes these biases from quantiles rather than in small steps.

**Why/When:** Adds capacity at a fixed cost per token (routing and collapse are explained in [Load Balancing and Routing Collapse](../03_transformers/moe.md#load-balancing-and-routing-collapse), expert size in [Fine-Grained and Shared Experts](../03_transformers/moe.md#fine-grained-and-shared-experts)). This card compares the balancing rules and lists what breaks with hundreds of experts, as of 2026-12.

**Key eq:** Token $i$ gives expert $j$ the score $s_{ij}$ and goes to the $k$ of $n$ experts with the largest $s_{ij} + b_j$. The sign rule moves the bias $b_j$ by a step $u$ toward the mean load $\bar{c}$. The quantile rule sets it at once from each token's cutoff $a_i$, its $(k+1)$-th largest biased score, with the quantile taken over tokens:

$$
b_j \leftarrow b_j + u \ \mathrm{sign}(\bar{c} - c_j) \qquad \mathrm{or} \qquad b_j \leftarrow -\mathrm{quantile}_{1 - k/n} \left( s_{ij} - a_i \right)
$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(0); m, n, k = 8192, 64, 4          # tokens, experts, experts per token
s = 1 / (1 + np.exp(-rng.normal(size=(m, n)) - rng.normal(size=n)))    # router scores, with some popular experts
def load(b): return np.bincount(np.argpartition(-(s + b), k, 1)[:, :k].ravel(), minlength=n)
def excess(b): return round(float(load(b).max() * n / (m * k) - 1), 2)    # extra load on the busiest expert, 0 is perfect
b, q = np.zeros(n), np.zeros(n); log = [excess(b)]
for step in range(300):                                        # sign rule with step size 0.001
    b += 0.001 * np.sign(m * k / n - load(b)); log += [excess(b)] if step in (99, 299) else []
for _ in range(4):                                             # quantile rule: a share k/n of all tokens should pass each expert's cutoff
    cutoff = -np.partition(-(s + q), k, 1)[:, k:k+1]
    q = -np.quantile(s - cutoff, 1 - k / n, axis=0); q -= q.mean()
print(log, excess(q))                                          # [6.46, 2.43, 0.03] 0.04
```

**Gotchas & Edge Cases:**

- **The step size is a compromise:** in the toy the sign rule cuts the extra load from 6.46 to 2.43 after 100 updates and to 0.03 after 300. The quantile rule reaches 0.04 after four. The paper behind the sign rule (preprint, August 2024) found that a step of 0.0001 converges slowly and that 0.01 makes the biases fluctuate late in training. The toy reuses one batch, so real routing is noisier.
- **Keep the bias out of the mixture weight:** the bias decides where a token goes, and the raw score decides how much each expert counts. A bias in both would change the model's output every time the load is corrected.
- **"Loss-free" is not literal:** DeepSeek-V3 (vendor report, December 2024) and V4 (vendor preview report, April 2026) both keep a small balance loss against imbalance within one sequence, in V4 with a weight of 0.0001. The bias replaces the main loss, not every loss.
- **Never route a batch by its own load:** the bias comes from earlier batches. In Expert Choice routing, where experts pick their tokens, later tokens affect earlier ones. The 2024 paper estimates that a small MoE of this kind could leak 50 bits per token, enough to identify the next one.
- **Expert ratio and active share differ:** K3 uses 16 of 896 experts, 56 to 1, and V4-Pro 6 of 384, 64 to 1. By share of active weights K3 is at 3.7%, V4-Pro at 3.1% and DeepSeek-V3 at 5.5%. Nemotron 3 Ultra activates 10%, while DeepSeek-V4.1-Flash activates 2.9% while writing and 1.4% while reading. Say which one you mean by "sparse".
- **Extreme sparsity adds failure modes:** K3 met exploding activations in the expert branch and needed a new balancing rule for its 896 experts. V4 fought loss spikes with a routing fix that costs about 20% of training time, so it runs only after a spike. Its authors say that the principles behind it "remain insufficiently understood".
- **A balanced batch is not a balanced GPU:** equal load over the whole batch still leaves some GPUs with more work than others in each step. K3's MoonEP copies experts on the fly so that every rank processes exactly the same number of tokens.
- **Live traffic is not training data:** the biases are frozen at inference, so real requests can overload some experts. DeepSeek-V3 duplicates the busy ones and adjusts the choice periodically, for example every ten minutes. Track load per expert in production.
- **Balance barely moves the loss:** in a 1B test in the August 2024 paper, replacing the auxiliary loss cut the extra load from 0.72 to 0.04 but perplexity only from 9.56 to 9.50. A variant with better balance (0.028) got 9.53. Balance for throughput, not for quality.
- **Active weights understate the bill:** all 2.78T parameters of K3 have to sit in memory. A pass over many tokens also touches many experts. In DiffusionGemma (vendor report, July 2026), 256 tokens reach about 84 experts per layer where one token reaches 8.

**See:** [Capacity Factor and Token Dropping](../03_transformers/moe.md#capacity-factor-and-token-dropping) · [MoE Training Stability and Router Z-Loss](../03_transformers/moe.md#moe-training-stability-and-router-z-loss) · [Context, Ring, and Expert Parallelism](../05_llm_systems/distributed_training.md#context-ring-and-expert-parallelism) · [Pretraining Instabilities and Loss Spikes](../04_llm_training/pretraining_scaling.md#pretraining-instabilities-and-loss-spikes) · [Parameter and FLOP Accounting](../03_transformers/transformer_block.md#parameter-and-flop-accounting) · **Learn more:** [Auxiliary-loss-free load balancing](https://arxiv.org/abs/2408.15664) · [DeepSeek-V3](https://arxiv.org/abs/2412.19437) · [Kimi K3](https://arxiv.org/abs/2607.24653) · [DeepSeek-V4](https://arxiv.org/abs/2606.19348) · [DiffusionGemma](https://arxiv.org/abs/2608.00146) · [DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969)

---

### FP8, FP4, and Sub-4-Bit Native Training and Inference

**What:** Training can run its matrix products directly in 8 or 4 bits, with one scale shared by each small block of numbers, while the optimizer keeps full-precision weights. FP8 has worked at frontier scale since DeepSeek-V3 (December 2024), and NVFP4 since Nemotron 3 Super (120B, April 2026) and Ultra (550B, June 2026). Three-valued weights remain small-scale.

**Why/When:** FP8 for large pretraining runs, and FP4 as of 2026-12 with native hardware and a recipe proven near your scale. Quantizing a finished model is covered in [LLM Weight and Activation Quantization](../04_llm_training/compression.md#llm-weight-and-activation-quantization), and the hardware in [Tensor Cores and Low-Precision MMA](../05_llm_systems/gpu_fundamentals.md#tensor-cores-and-low-precision-mma).

**Key eq:** A block $B$ of 16 numbers (NVFP4) or 32 (MXFP4) shares a scale $\sigma_B$, and $Q$ rounds to the nearest 4-bit value, of which 6 is the largest. An orthogonal rotation $H$ spreads outliers over the block and cancels out of the product. If steps are $g$ times faster but the run needs a share $e$ more tokens, it finishes $g / (1 + e)$ times sooner:

$$
\hat{x} = \sigma_B Q\left( \frac{x}{\sigma_B} \right), \qquad \sigma_B \approx \frac{\max_B \lvert x \rvert}{6}, \qquad (U H)(V H)^\top = U V^\top
$$

**Example:**

```python
import numpy as np
grid = np.array([0, .5, 1, 1.5, 2, 3, 4, 6]); grid = np.r_[-grid[:0:-1], grid]    # the 15 values of a 4-bit E2M1 float
def fp4(x, block, bits):                                       # one scale per block, rounded up to `bits` significant bits
    v = x.reshape(-1, block); m, e = np.frexp(np.abs(v).max(1, keepdims=True) / 6)
    scale = np.ldexp(np.ceil(m * 2**bits) / 2**bits, e)
    return (scale * grid[np.abs((v / scale)[..., None] - grid).argmin(-1)]).ravel()
H = np.ones((1, 1))
while len(H) < 16: H = np.block([[H, H], [H, -H]]) / 2**0.5    # 16-point Hadamard rotation, its own inverse
x = np.random.default_rng(0).standard_t(3, size=65536); rot = lambda v: (v.reshape(-1, 16) @ H).ravel()    # data with outliers
err = lambda y: round(float(((y - x)**2).sum() / (x**2).sum()), 3)
print([(err(fp4(x, n, p)), err(rot(fp4(rot(x), n, p)))) for n, p in ((16, 4), (32, 1))])    # [(0.01, 0.011), (0.023, 0.013)]
print(round(1.20 / 1.085, 2), round(1.20 / 1.265, 2))          # 1.11 0.95
```

**Gotchas & Edge Cases:**

- **Recipes do not transfer between setups:** for NVFP4 at 12B, NVIDIA (vendor report, v2, March 2026) calls stochastic rounding of gradients essential for convergence and reports lower quality when its Hadamard rotation has no random signs. For MXFP4 at 8B, AMD and Penn State (preprint, v4, August 2026) found that stochastic rounding or random signs keep the full FP4 pipeline from converging, while a deterministic rotation works. The format alone does not explain this: NVIDIA also trained an 8B model in MXFP4 with its randomized recipe, keeping the last eight blocks in BF16. It converged, but needed 36% more tokens to match NVFP4.
- **Weight gradients are the weak spot:** in the MXFP4 study, FP4 in the forward and activation-gradient passes cost 10–11% more tokens than FP8. Adding the weight gradients raised that to 26–27%. The deterministic rotation brought the full pipeline down to 8–9%.
- **A run can converge and still lose:** in the MXFP4 study, steps with the rotation were 20% faster than with FP8. The example turns this into 1.11 times sooner, close to the reported 9–10% end to end. At the same step speed, the version without rotation would come out at 0.95, slower than FP8.
- **Rotation helps coarse scales most:** in the toy, the first pair of errors is for blocks of 16 with fine scales, where rotation changes little. The second is for blocks of 32 with power-of-two scales, where it cuts the error from 0.023 to 0.013. This measures rounding error on random numbers, not training.
- **FP4 training is not FP4 everywhere:** NVIDIA keeps about 15% of the linear layers in higher precision and reports that training diverges when every linear layer is FP4. Ask which layers were left out.
- **Averages hide weak tasks:** the NVFP4 12B model matches its FP8 twin on MMLU-Pro (62.58 against 62.62) but trails on code, with 57.43 against 59.93 on HumanEval+ and 55.91 against 59.11 on MBPP+ (NVIDIA suspects noisy evaluations behind the coding gap).
- **Peak throughput is not training speed:** on paper FP4 runs 4 times faster than BF16 on GB200 and 6 times on GB300. The NVFP4 report studies accuracy and gives no measured run time. On native MXFP4 hardware, the measured step was 20% faster than FP8.
- **Released FP4 weights do not prove FP4 pretraining:** Kimi K3 (July 2026) and DeepSeek-V4 (preview, April 2026) bring in MXFP4 expert weights only in post-training. DeepSeek notes that FP4 times FP8 currently has the same peak speed as FP8 times FP8, so the gain is memory. K3 samples and trains in the same format during RL, which avoids a mismatch. The reverse exists too: Nemotron 3 Super and Ultra were pretrained in NVFP4, with the last 15% of the network in higher precision.
- **FP8 sums need more bits:** H800 GPUs add up FP8 products with about 14 bits, which gave DeepSeek-V3 a maximum relative error of nearly 2% in a test with matrices of inner size 4,096. It moves partial sums to FP32 every 128 elements. Test this on your own hardware.
- **Three-valued weights need scale:** BitNet b1.58 (preprint, February 2024) is worse than its FP16 twin at 700M (perplexity 12.87 against 12.33) and better only at 3B (9.91 against 10.04). Its activations stay at 8 bits, and the paper stops at 3.9B.

**See:** [Quantization Fundamentals](../04_llm_training/compression.md#quantization-fundamentals) · [Compression Evaluation and Failure Modes](../04_llm_training/compression.md#compression-evaluation-and-failure-modes) · [Gradient Clipping and Mixed Precision](../02_deep_learning/optimizers.md#gradient-clipping-and-mixed-precision) · [Arithmetic Intensity and Roofline Model](../05_llm_systems/gpu_fundamentals.md#arithmetic-intensity-and-roofline-model) · [Pretraining Instabilities and Loss Spikes](../04_llm_training/pretraining_scaling.md#pretraining-instabilities-and-loss-spikes) · **Learn more:** [DeepSeek-V3](https://arxiv.org/abs/2412.19437) · [Pretraining with NVFP4](https://arxiv.org/abs/2509.25149) · [MXFP4 on native FP4 hardware](https://arxiv.org/abs/2605.09825) · [BitNet b1.58](https://arxiv.org/abs/2402.17764) · [Kimi K3](https://arxiv.org/abs/2607.24653) · [DeepSeek-V4](https://arxiv.org/abs/2606.19348) · [Nemotron 3 Super](https://arxiv.org/abs/2604.12374) · [Nemotron 3 Ultra](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf)

---

### Diffusion Language Models and Non-Autoregressive Parallel Decoding

**What:** A diffusion language model fills or revises a whole block of tokens over a few denoising passes instead of writing one token per pass. Recent systems go block by block, so finished blocks can be cached. In the DiffusionGemma report (July 2026) this wins on speed for one user or small batches, while its autoregressive (AR) counterpart wins on quality and under heavy load.

**Why/When:** Short waiting times for a single user, or a fast drafter for an ordinary model, as of 2026-12. The training objective is in [Discrete Flow Matching and Masked Diffusion](../11_generative_models/flow_matching.md#discrete-flow-matching-and-masked-diffusion), and the rule that keeps drafting lossless in [Lossless Speculative Decoding and Rejection Sampling](../05_llm_systems/speculative_decoding.md#lossless-speculative-decoding-and-rejection-sampling).

**Key eq:** A reply of $n$ tokens fills $K$ blocks. Block $k$ takes $S_k$ denoising passes, and $K - 1$ further passes write finished blocks to the cache. TPF is the number of tokens per forward pass, and $r$ is how much longer such a pass takes than a one-token pass. A drafter that gains $\tau$ tokens per round needs $t_{\mathrm{token}}$ per token:

$$
\mathrm{TPF} = \frac{n}{\sum_{k=1}^{K} S_k + K - 1}, \qquad \mathrm{speedup} = \frac{\mathrm{TPF}}{r}, \qquad t_{\mathrm{token}} = \frac{t_{\mathrm{draft}} + t_{\mathrm{verify}}}{\tau}
$$

**Example:**

```python
import math
def tpf(blocks, passes): return 256 * blocks / (blocks * passes + blocks - 1)    # blocks of 256 tokens
print(round(tpf(4, 12), 1), round(tpf(4, 48), 1))              # 20.1 5.3
speed = 19.74 / 13.56e-3                                       # DiffusionGemma: average tokens per pass, seconds per pass
print(round(speed), round(speed / 204, 1), round(speed / 303, 1))    # 1456 7.1 4.8
r = 13.56e-3 * 204                                             # one pass against one token of the AR model, at 204 tokens per second
print(round(r, 1), round(19.74 / r, 1))                        # 2.8 7.1
lead = [4.11, 3.18, 2.38, 1.73, 1.35]                          # its total throughput against AR with MTP at 1, 2, 4, 8, 16 users
per_doubling = (lead[-1] / lead[0]) ** (1 / 4)
print(round(per_doubling, 2), round(16 * 2 ** (math.log(lead[-1]) / -math.log(per_doubling))))    # 0.76 34
```

**Gotchas & Edge Cases:**

- **The headline is for one user:** DiffusionGemma reaches 1,456 tokens per second on one H100, 7.1 times its AR counterpart and 4.8 times the AR model with multi-token prediction (MTP). In its load test, which assumes 16 tokens per pass, the lead over AR with MTP shrinks from 4.11 times with one user to 1.35 with 16. The trend in the example ends at 34 users, and the report says around 32.
- **The decoding mode costs quality:** on AIME 2026 DiffusionGemma scores 69.1% in diffusion mode and 84.2% when the same weights write one token at a time. The original Gemma 4 scores 88.3%. Look at all three to separate the cost of decoding from the cost of retraining.
- **A block of 256 is not 256 tokens per pass:** DiffusionGemma takes about 12 passes per block on average, so the yield is 19.7 tokens per pass. Code needs fewer passes than natural language, and hard problems need more. If every block used all 48 passes, the yield would be 5.3.
- **Experts make wide passes costly:** in DiffusionGemma a 256-token pass takes 3.2 times the GPU time of a one-token pass. Fixed overhead on the CPU narrows this to the 2.8 in the example. In the MoE layers it is 4.3 times, because 256 tokens wake about 84 experts per layer instead of 8. A dense model avoids most of that.
- **Few passes need their own training:** after supervised fine-tuning alone, DiffusionGemma with at most 48 passes per block often fell into repetition loops. The loops look confident, so they also triggered early stopping. RL combined with sampler distillation added 10 points and raised the yield from 5 to nearly 20 tokens per pass.
- **Full-sequence diffusion cannot cache:** LLaDA 8B (NeurIPS 2025, arXiv v3, October 2025) attends in both directions over the whole text, which rules out a KV cache. The length of the reply is a setting chosen in advance. Block-wise models avoid both limits.
- **Some mistakes are final:** LLaDA's sampler never changes a token once it is revealed. DiffusionGemma can still revise tokens inside the current block of 256, but finished blocks are frozen. Add an outer check for errors that show up later.
- **Drafting is the safer use:** in DFlash (ICML 2026, v2, May 2026) a small diffusion model proposes up to 16 tokens in one pass and the ordinary model verifies them, so the output stays lossless. The average speedup on Qwen3-8B is 4.86 times, but on chat it is 2.75.
- **Load hurts drafting too:** DFlash's speedup on math falls from 5.1 times with one user to 2.8 with 32. In the same paper, EAGLE-3 with 60 draft tokens runs Llama-3.1-8B at 32 users at 0.5 to 0.6 times the speed of no drafting at all. Shorten drafts as load grows. (On the MoE Qwen3-Coder-30B, DFlash's speedup barely falls with load, from 3.5 to 3.1.)
- **Drafters fade with context length:** a DFlash drafter trained on 4K contexts gets 4.91 tokens accepted per round at 4K on HotpotQA and 3.61 at 16K. Fine-tuning on 1,600 long samples raised the 16K value to 6.05.

**See:** [Acceptance Rate and Speedup Analysis](../05_llm_systems/speculative_decoding.md#acceptance-rate-and-speedup-analysis) · [Draft Models, Medusa, EAGLE, and MTP](../05_llm_systems/speculative_decoding.md#draft-models-medusa-eagle-and-mtp) · [Speculative Decoding in Production Serving](../05_llm_systems/speculative_decoding.md#speculative-decoding-in-production-serving) · [Multi-Token Prediction Heads](../03_transformers/prediction_heads.md#multi-token-prediction-heads) · [Temperature Scaling and Stochastic Sampling](../04_llm_training/decoding.md#temperature-scaling-and-stochastic-sampling) · [Distillation, Consistency Models, and Reflow](../11_generative_models/flow_matching.md#distillation-consistency-models-and-reflow) · **Learn more:** [DiffusionGemma](https://arxiv.org/abs/2608.00146) · [LLaDA](https://arxiv.org/abs/2502.09992) · [DFlash](https://arxiv.org/abs/2602.06036)

---

### Next-Generation Optimizers, Scaling Laws, and Disaggregated Inference Systems

**What:** Three levers on total cost: matrix optimizers (Muon, SOAP) that cut compute or survive larger batches, inference-aware scaling laws that pick smaller models trained longer, and disaggregated prefill/decode serving. With agent traffic, split serving's bottleneck moves to loading cached keys and values from storage (DualPath, preprint, February 2026).

**Why/When:** For planning a pretraining run or a serving cluster, as of 2026-12. The update rule is derived in [Muon](../02_deep_learning/optimizers.md#muon), the basic law in [Neural Scaling Laws and Chinchilla](../04_llm_training/pretraining_scaling.md#neural-scaling-laws-and-chinchilla), and the split of prefill and decode in [Disaggregated Serving and Latency SLAs](../05_llm_systems/inference_serving.md#disaggregated-serving-and-latency-slas).

**Key eq:** A model of $N$ parameters trains on $D_{\mathrm{tr}}$ tokens and later processes $D_{\mathrm{inf}}$. The cheapest plan minimizes total FLOPs at a fixed loss $\ell$, with fitted constants $E, A, B, \alpha, \beta$. Moonlight's version of Muon rescales the orthogonalized momentum $O_t$ of an $m \times n$ matrix and adds weight decay $\lambda$:

$$
\min_{N, D_{\mathrm{tr}}} \ 6 N D_{\mathrm{tr}} + 2 N D_{\mathrm{inf}} \quad \mathrm{with} \quad E + \frac{A}{N^\alpha} + \frac{B}{D_{\mathrm{tr}}^\beta} = \ell
$$

$$
W_t = W_{t-1} - \eta \left( 0.2 \sqrt{\max(m, n)} \ O_t + \lambda W_{t-1} \right)
$$

**Example:**

```python
import numpy as np
N = np.geomspace(1e9, 1e11, 400_001)                           # candidate model sizes
def plan(n0, served, a=0.336, b=0.283, A=406.4, B=410.7):      # cheapest model with the loss of a Chinchilla-optimal one of size n0
    d0 = (b * B * n0**a / (a * A)) ** (1 / b)                  # training tokens of that reference model
    gap = A / n0**a + B / d0**b - A / N**a                     # loss that is left for the data term
    d = (B / np.where(gap > 0, gap, np.nan)) ** (1 / b)        # training tokens that each candidate needs
    flops, flops0 = 6 * N * d + 2 * N * served, 6 * n0 * d0 + 2 * n0 * served
    i = np.nanargmin(flops); return [round(float(v), 2) for v in (N[i] / 1e9, d[i] / d0, 1 - flops[i] / flops0)]
print(plan(30e9, 1e13), plan(7e9, 1e11))                       # [13.61, 2.84, 0.28] [6.0, 1.18, 0.01]
print(plan(30e9, 1e13, 0.34, 0.28))                            # [15.86, 2.21, 0.18]
print(round(1 - 429 / 32_700, 3))                              # 0.987
```

**Gotchas & Edge Cases:**

- **The 2x claim has a narrow base:** Moonlight (vendor report, February 2025) fits Muon at about 52% of AdamW's FLOPs on dense models of 0.4B to 1.5B. After 1.2T tokens, its larger MoE is well ahead of an AdamW twin on HumanEval (37.2 against 29.3), level on MMLU (60.4 against 60.2) and behind on BBH (43.2 against 45.3). Repeat the comparison at your own scale.
- **Muon needs weight decay:** in Moonlight's 800M test model, Muon without it led the version with it by 0.023 in loss at step 24,000 and trailed by 0.017 at step 66,000. A short test run would have picked the wrong one.
- **Muon is not for every tensor:** Moonlight and DeepSeek-V4 (April 2026) keep AdamW for embeddings, the output head and norms. NVIDIA (vendor report, July 2026) saw lower accuracy and sometimes NaNs when Muon updated Mamba's Conv1D filters. Keep an explicit list of parameter groups.
- **Large batches are where matrix optimizers pay:** at up to 100M tokens per batch, NVIDIA found that Muon and SOAP stay stable while AdamW degrades. With 8 of 256 experts active, each expert sees about 3% of the batch, so dense and shared layers reach the limit first.
- **SOAP breaks on a stale basis:** its reference code refreshes the rotation only every few steps, such as every ten. In NVIDIA's runs (July 2026) that caused loss spikes at 621M and divergence at 8B. The repaired version is only slightly better than Muon and needs much more memory. Refreshing every step did not fix it alone; the current gradient also has to enter the basis.
- **A small, long-trained model is a bet on demand:** to match a 30B model that will serve 10 trillion tokens, the example picks 13.61B parameters and 2.84 times the data, and saves 28% of all FLOPs. For a 7B model and 100 billion tokens it saves 1%. The forecast has to be made before training.
- **Rounded exponents change the answer:** Chinchilla (March 2022) published 0.34 and 0.28, which are rounded. With them the same code picks 15.86B and saves 18%. Beyond Chinchilla-Optimal (ICML 2024, v3, April 2025) uses 0.336 and 0.283. It also warns that fits on short runs overrate extra data.
- **Splitting prefill and decode pays under latency targets:** DistServe (OSDI 2024, v3, June 2024) served up to 7.4 times more requests while over 90% met their limits. For offline jobs its authors say that chunked prefill may be the better choice, and with only a few GPUs a system without the split.
- **Agents wait for storage, not compute:** in DualPath's coding traces (February 2026) a round adds 429 tokens to a context of 32,700, so 98.7% is already cached. Prefill nodes then saturate their storage links while those of decode nodes sit idle. Using both raised online throughput 1.96 times on average, measured against the authors' own system.
- **Cheaper attention exposes slow storage:** by DualPath's count, DeepSeek-V3.2 with sparse attention loads 13 to 36 GB of cache per PFLOP of compute, and V3 4.8 to 5.8 (contexts of 16K to 64K). Kimi K3 (July 2026) puts a cache miss at orders of magnitude more than a hit, so it pins each session to one cluster and names a second as backup.

**See:** [AdamW and Decoupled Weight Decay](../02_deep_learning/optimizers.md#adamw-and-decoupled-weight-decay) · [Hyperparameter Transfer and muP](../04_llm_training/pretraining_scaling.md#hyperparameter-transfer-and-mup) · [ZeRO and FSDP Sharding](../05_llm_systems/distributed_training.md#zero-and-fsdp-sharding) · [Prefill vs Decode Compute Characteristics](../05_llm_systems/inference_serving.md#prefill-vs-decode-compute-characteristics) · [Agent FinOps, Caching, SLOs, and Observability](../10_agentic_ai/production_agentops.md#agent-finops-caching-slos-and-observability) · [Long-Horizon Autonomous Software and Computer-Use Agents](reasoning_agents.md#long-horizon-autonomous-software-and-computer-use-agents) · **Learn more:** [Muon is Scalable (Moonlight)](https://arxiv.org/abs/2502.16982) · [SOAP, Muon, and Beyond](https://arxiv.org/abs/2607.20548) · [Chinchilla](https://arxiv.org/abs/2203.15556) · [Beyond Chinchilla-Optimal](https://arxiv.org/abs/2401.00448) · [DistServe](https://arxiv.org/abs/2401.09670) · [DualPath](https://arxiv.org/abs/2602.21548) · [Kimi K3](https://arxiv.org/abs/2607.24653) · [DeepSeek-V4](https://arxiv.org/abs/2606.19348)
