# Mamba and Selective State Spaces
> Scope: input-dependent selection, parallel associative scan, the Mamba block and its decode cache, Mamba-2 and state space duality, recall limits of fixed-size state, training stability · **Related:** [ssm_foundations.md](ssm_foundations.md) · [linear_rnns_hybrids.md](linear_rnns_hybrids.md) · [attention.md](../03_transformers/attention.md) · [inference_serving.md](../05_llm_systems/inference_serving.md)

### Input-Dependent Selection in Mamba

**What:** Mamba computes the step size $\Delta_t$ and the matrices $B_t, C_t$ from the current token, while $A$ stays a learned constant. A large $\Delta_t$ overwrites the state with the new token. A small $\Delta_t$ skips the token and keeps the state.

**Why/When:** Fixes the main weakness of S4-style models on language, which apply the same filter whatever the content. It is the SSM counterpart of LSTM and GRU gates.

**Key eq:** Channel $d$ with $N$ real states, $A_{dn} = -e^{(A_{\log})_{dn}}$, $\bar B_t$ the discretized $B_t$, $\odot$ elementwise:

$$
\Delta_t = \mathrm{softplus}(W_\Delta x_t + b_\Delta), \quad B_t = W_B x_t, \quad C_t = W_C x_t, \quad \bar A_t = e^{\Delta_t A}, \quad h_t = \bar A_t \odot h_{t-1} + \bar B_t x_t, \quad y_t = C_t h_t
$$

$$
N = 1, \ A = -1, \ B = 1, \ \mathrm{ZOH}: \qquad h_t = (1 - g_t) h_{t-1} + g_t x_t, \qquad g_t = 1 - e^{-\Delta_t} = \sigma(W_\Delta x_t + b_\Delta)
$$

**Example:**

```python
import numpy as np
x = np.array([5.0, 0.3, -0.2, 0.4, 7.0, 0.1])                   # two signal tokens (5 and 7), rest is noise
def run(steps):                                                 # N = 1, A = -1, B = 1, exact ZOH
    h, out = 0.0, []
    for u, dt in zip(x, steps):
        g = -np.expm1(-dt); h = (1 - g) * h + g * u; out.append(round(float(h), 3))
    return out
print(run([20, 1e-3, 1e-3, 1e-3, 20, 1e-3]))                    # [5.0, 4.995, 4.99, 4.986, 7.0, 6.993]
print(run([0.7] * 6))                                           # [2.517, 1.401, 0.595, 0.497, 3.771, 1.923]
z = np.array([-3.0, 0.0, 4.0])                                  # softplus step size gives a sigmoid gate
print(np.allclose(-np.expm1(-np.log1p(np.exp(z))), 1 / (1 + np.exp(-z))))  # True
```

**Gotchas & Edge Cases:**

- **Large $\Delta$ forgets, small $\Delta$ remembers:** this is easy to read backwards. In the example $\Delta = 20$ replaces the state and $\Delta = 0.001$ keeps 99.9% of it. A fixed $\Delta = 0.7$ mixes noise into the signal.
- **Selection removes the convolution:** with $\Delta_t, B_t, C_t$ changing per token there is no single kernel, so the FFT path from S4 does not apply. Training uses a [scan](#hardware-aware-parallel-associative-scan).
- **The gates depend on the input, not the state:** that keeps the update linear in $h$ and therefore parallelizable. Feeding $h_{t-1}$ into $\Delta_t$, as an LSTM does, would force sequential training.
- **$A$ is not input-dependent:** it acts through $\Delta_t A$ only. One $\Delta_t$ per channel scales all $N$ decay rates together, so a channel cannot erase its slow states while keeping its fast ones.
- **$\Delta$ matters most, but not alone:** in Mamba's 350M-scale ablation perplexity was 10.93 with nothing selective, 9.81 with only $\Delta$, 9.98 with only $C$, 10.15 with only $B$, and 8.71 with all three.
- **The sigmoid identity needs exact ZOH:** the reference code (as of 2026-12) uses $\bar B = \Delta B$ instead, so at $\Delta = 20$ the state receives $20x$, not $x$. See the [stability card](#mamba-training-stability-initialization-and-discretization-tricks).
- **Softplus never reaches 0:** no token is skipped completely, and small leaks add up. Skipping 1,000 tokens at $\Delta \lvert A \rvert = 0.001$ still leaves only 37% of the state.
- **Resets are soft too:** packed documents can leak into each other unless the model learns a large $\Delta_t$ at the boundary. If isolation matters, reset the state (and the convolution cache) explicitly.
- **State mixing is not attention weighting:** the implied weights $C_t (\prod \bar A) \bar B_s$ can be negative and do not sum to 1, so do not read them as probabilities.

**See:** [Continuous-Time Linear State Space Models](ssm_foundations.md#continuous-time-linear-state-space-models) · [LSTM](../02_deep_learning/rnn_lstm.md#lstm) · [GRU](../02_deep_learning/rnn_lstm.md#gru) · [Gated Linear Attention, DeltaNet, and Gated DeltaNet](linear_rnns_hybrids.md#gated-linear-attention-deltanet-and-gated-deltanet) · **Learn more:** [Mamba](https://arxiv.org/abs/2312.00752)

---

### Hardware-Aware Parallel Associative Scan

**What:** A linear recurrence with time-varying coefficients can still be computed in parallel, because composing two affine updates gives another affine update and composition is associative. A scan returns all prefixes in logarithmic depth. Mamba also fuses discretization, scan and readout into one kernel, so the expanded state never reaches slow GPU memory.

**Why/When:** Training Mamba and S5, and prefill of long prompts. Relevant to any gated linear RNN whose gates do not depend on the hidden state.

**Key eq:** Each token is a pair $(a_t, b_t)$ with $b_t = \bar B_t x_t$, all products elementwise, first argument earlier in time:

$$
h_t = a_t h_{t-1} + b_t, \qquad (a_1, b_1) \bullet (a_2, b_2) = (a_2 a_1, \ a_2 b_1 + b_2), \qquad \mathrm{identity} = (1, 0)
$$

$$
\mathrm{Hillis\ Steele:} \ O(L \log L) \ \mathrm{work}, \ \log_2 L \ \mathrm{rounds}, \qquad \mathrm{Blelloch:} \ O(L) \ \mathrm{work}, \ 2 \log_2 L \ \mathrm{rounds}
$$

**Example:**

```python
import torch
torch.manual_seed(0); L = 1024
a, b = torch.rand(L, dtype=torch.float64), torch.randn(L, dtype=torch.float64)
h, seq = 0.0, []
for i in range(L): h = a[i] * h + b[i]; seq.append(h)              # sequential: 1,023 combines, depth 1,023
A, H, s, rounds, work = a.clone(), b.clone(), 1, 0, 0
while s < L:                                                       # Hillis-Steele: combine with s steps earlier
    A, H = torch.cat([A[:s], A[s:] * A[:-s]]), torch.cat([H[:s], A[s:] * H[:-s] + H[s:]])
    work += L - s; s *= 2; rounds += 1
print(torch.allclose(H, torch.stack(seq)), rounds, work)           # True 10 9217
```

**Gotchas & Edge Cases:**

- **Associative, not commutative:** with $p = (0.5, 1)$ and $q = (0.2, 3)$, $p \bullet q = (0.1, 3.2)$ but $q \bullet p = (0.1, 2.5)$. Swapped arguments keep the decay right and make the state wrong, which hides the bug.
- **Low depth is not low work:** the example takes 10 rounds but 9,217 combines, against 1,023 sequentially. A Blelloch scan needs about 2,046 combines in 20 rounds. Use the work-efficient form unless you have spare processors.
- **Diagonal $A$ is required in practice:** combining two dense $N \times N$ transitions costs $O(N^3)$. With a diagonal it is $O(N)$.
- **The expanded state is the memory problem:** storing $h$ for batch 64, length 1,024, inner width 4,096 and $N = 16$ takes 8 GiB in 16-bit, against 0.5 GiB for the output. The fused kernel keeps $h$ in SRAM and recomputes it in the backward pass.
- **A plain framework loop is not a fair baseline:** the Mamba paper reports its kernel as up to 20 to 40 times faster than a standard PyTorch scan, and faster than FlashAttention-2 only beyond about 2K tokens.
- **Results are not bit-identical:** floating-point addition is not associative, so scan, loop and step-by-step decode differ in the last digits. Compare with a tolerance, not `torch.equal`.
- **Never divide prefix products:** computing $\prod_{k=s+1}^{t} a_k$ as a ratio of cumulative products gives `0/0 = nan` after underflow. In FP32, $0.5^{200}$ is already 0. Combine pairs as above, or subtract sums of logs.
- **Scans do not use tensor cores:** the elementwise combine is not a matrix multiply, so the kernel runs far below peak GPU FLOPs. That limit is what motivated [Mamba-2](#mamba-2-and-state-space-duality).
- **Decode gets no speedup:** autoregressive generation produces one token at a time, so it uses the plain recurrence. The scan helps training, prefill and scoring.
- **Non-power-of-2 lengths need care:** pad with the identity $(1, 0)$. Padding with $(0, 0)$ inserts a full reset of the state.

**See:** [Recurrent vs Convolutional Duality](ssm_foundations.md#recurrent-vs-convolutional-duality) · [GPU Memory Hierarchy and Bandwidth](../05_llm_systems/gpu_fundamentals.md#gpu-memory-hierarchy-and-bandwidth) · [Tensor Cores and Low-Precision MMA](../05_llm_systems/gpu_fundamentals.md#tensor-cores-and-low-precision-mma) · **Learn more:** [Prefix sum](https://en.wikipedia.org/wiki/Prefix_sum) · [GPU Gems 3: Parallel Prefix Sum](https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda) · [Mamba](https://arxiv.org/abs/2312.00752)

---

### Mamba Block Architecture and Constant-Memory Inference

**What:** A Mamba block expands the width, applies a short causal depthwise convolution, a SiLU and the selective SSM, multiplies by a gated branch and projects back. It replaces both attention and the MLP. Decoding carries only a convolution window and the SSM state per layer, whatever the context length.

**Why/When:** Pure Mamba language models, the Mamba layers inside hybrids, and streaming inference where a KV cache would grow too large.

**Key eq:** Model width $D$, inner width $E D$ with expansion $E = 2$, convolution width $w = 4$, state size $N = 16$:

$$
[u, z] = W_{\mathrm{in}} x, \qquad y = W_{\mathrm{out}} \left( \mathrm{SSM}(\mathrm{SiLU}(\mathrm{Conv}(u))) \odot \mathrm{SiLU}(z) \right)
$$

$$
\mathrm{cache \ per \ sequence} = n_{\mathrm{layers}} \cdot E D \cdot (N + w) \ \mathrm{numbers}, \ \mathrm{independent \ of} \ T
$$

**Example:**

```python
import math
D, layers, E, N, w, vocab = 2560, 64, 2, 16, 4, 50280      # mamba-2.8b configuration
I, R = E * D, math.ceil(D / 16)                             # inner width 5120, rank of the dt projection 160
proj = 2 * D * I + I * D                                    # in_proj and out_proj, no bias
ssm = I * (w + 1) + I * (R + 2 * N) + (R * I + I) + I * N + I  # conv, x_proj, dt_proj, A_log, D
total = layers * (proj + ssm + D) + vocab * D + D           # RMSNorm weights, tied embedding
print(total, round(proj / (proj + ssm), 3))                 # 2768345600 0.953
cache = layers * I * (N + w)
print(cache, cache * 2 / 2**20)                             # 6553600 12.5
kv_per_token = 32 * 2 * D                                   # 32-layer multi-head attention, same width
print(cache / kv_per_token)                                 # 40.0
```

**Gotchas & Edge Cases:**

- **Constant in length, not free:** the 2.8B model keeps 12.5 MiB per sequence in FP16. A 32-layer multi-head Transformer of the same width passes that after 40 tokens, but against grouped-query attention the break-even comes later.
- **Constant memory applies to decoding only:** training still stores activations for every token, so memory grows linearly with length, as it does with FlashAttention.
- **Trim the convolution output:** `nn.Conv1d(..., padding=w-1)` pads both sides and returns $T + 3$ positions for $w = 4$. Keep `[..., :T]`. Taking the last $T$ positions instead leaks 3 future tokens.
- **Two states, not one:** saving only the SSM state and forgetting the convolution window feeds wrong values to the SSM for the next 3 tokens, and the error stays in the state. Copy, reorder and reset both together, for example under beam search.
- **The state cannot be cut back:** removing the last 10 tokens of a KV cache is a slice, but an SSM state must be recomputed or restored from a snapshot. This affects prefix caching, speculative decoding and edits.
- **Padding is not masked for you:** the block has no attention mask. Right-pad and read outputs at the last real token, or group by length. Left padding runs pad tokens through the convolution and the state first.
- **Reference cache updates happen in place:** the `state-spaces/mamba` code overwrites its state tensors at each step and accepts one token per step once decoding has started (as of 2026-12). Clone the states before branching.
- **There is no MLP:** 95% of layer parameters sit in the input and output projections. Compare models at equal parameters: 64 Mamba layers match 32 attention plus MLP layers, not 64.
- **Throughput gains come from batching:** the paper's 4 to 5 times higher inference throughput relies on much larger batches that fit without a KV cache. Expect less at batch size 1.

**See:** [KV Cache Mechanics and Memory Sizing](../05_llm_systems/inference_serving.md#kv-cache-mechanics-and-memory-sizing) · [Prefix Caching and RadixAttention](../05_llm_systems/inference_serving.md#prefix-caching-and-radixattention) · [Feed-Forward Networks and SwiGLU](../03_transformers/transformer_block.md#feed-forward-networks-and-swiglu) · **Learn more:** [Mamba](https://arxiv.org/abs/2312.00752) · [state-spaces/mamba](https://github.com/state-spaces/mamba)

---

### Mamba-2 and State Space Duality

**What:** State space duality (SSD) shows that a selective SSM whose decay is one scalar per head equals linear attention multiplied by a lower-triangular decay mask. Mamba-2 uses this to run matrix multiplies inside chunks and a recurrence between them, which makes larger states affordable.

**Why/When:** Choosing between Mamba variants, understanding how SSMs relate to linear attention, and reusing Transformer tooling such as heads and tensor parallelism for SSMs.

**Key eq:** One head with rows $\bar B_t^\top, C_t^\top \in \mathbb{R}^{N}$ and $X_t^\top \in \mathbb{R}^{P}$, state $h_t \in \mathbb{R}^{N \times P}$, scalar decay $a_t = e^{-\Delta_t e^{A_{\log}}}$:

$$
h_t = a_t h_{t-1} + \bar B_t X_t^\top, \qquad y_t^\top = C_t^\top h_t \qquad \iff \qquad Y = \left( L \odot C \bar B^\top \right) X
$$

$$
L_{ij} = \prod_{k=j+1}^{i} a_k \ (i \ge j), \quad L_{ii} = 1, \quad L_{ij} = 0 \ (i \lt j), \qquad C \to Q, \ \bar B \to K, \ X \to V
$$

**Example:**

```python
import torch
torch.manual_seed(0); T, N, P = 64, 4, 3
X, B, C = (torch.randn(T, n, dtype=torch.float64) for n in (P, N, N))
a = torch.rand(T, dtype=torch.float64)                       # one scalar decay per token
h, rec = torch.zeros(N, P, dtype=torch.float64), []
for t in range(T): h = a[t] * h + torch.outer(B[t], X[t]); rec.append(C[t] @ h)      # linear form
cum = torch.cumsum(a.log(), 0)
mask = torch.tril(torch.exp(cum[:, None] - cum[None, :]))    # L[i, j] = a[j+1] ... a[i], diagonal 1
M = mask * (C @ B.T)
print(torch.allclose(M @ X, torch.stack(rec)))               # True
print(torch.linalg.matrix_rank(M).item(), torch.linalg.matrix_rank(M[32:, :32]).item())  # 64 4
```

**Gotchas & Edge Cases:**

- **The diagonal of $L$ is 1:** token $j$ is not decayed by its own $a_j$, so the product starts at $j + 1$. Starting at $j$ scales every contribution by an extra $a_j$ and still trains.
- **It is dual to linear attention, not softmax attention:** there is no softmax and no row normalization. Existing Transformer weights cannot be converted this way.
- **Every past-to-future block has rank at most $N$:** the full 64 by 64 matrix above has rank 64, but the block linking the first 32 tokens to the last 32 has rank 4. That is the recall limit in matrix form.
- **The scalar decay gives something up:** Mamba-1 has $N$ decay rates per channel, while Mamba-2 forgets all $N \times P$ entries of a head at one rate. It compensates with more heads and a larger $N$ (typically 64 or 128 instead of 16).
- **Exact resets break the log trick:** $a_t = 0$ gives $\log 0 = -\infty$, and $\infty - \infty$ puts `nan` in the mask. Clamp $a_t$ or reset the state between chunks.
- **Do not use the quadratic form for long inputs:** it costs $O(T^2)$. The chunked algorithm costs $O(T N^2)$ per head when $N$, $P$ and the chunk length are equal. The reference default chunk is 256 tokens (as of 2026-12).
- **The speedup is for the layer at large state:** the paper reports 2 to 8 times over Mamba's fused scan at $N = 64$, passing FlashAttention-2 near 2K tokens. It also notes the whole model may train slower than a Transformer at such short lengths, since Transformers spend half their layers on fast MLPs.
- **The decode state is larger than Mamba-1's:** at width 2,560 with 64 layers and $N = 128$ it holds 43.3M numbers per sequence, 6.6 times the Mamba-1 cache. It is still constant in $T$.
- **$B$ and $C$ are shared across heads by default:** only $X$ and $\Delta$ are per head, similar to sharing keys and queries but not values. It is not a copy of multi-head attention.
- **Quality is similar, not strictly better:** at 2.7B parameters on the Pile the paper reports perplexity 6.09 for Mamba-2 and 6.13 for its Transformer baseline, with the same average zero-shot accuracy of 60.2.

**See:** [Linear Attention and Kernel Feature Maps](linear_rnns_hybrids.md#linear-attention-and-kernel-feature-maps) · [Tensor Cores and Low-Precision MMA](../05_llm_systems/gpu_fundamentals.md#tensor-cores-and-low-precision-mma) · [Scaled Dot-Product Attention](../03_transformers/attention.md#scaled-dot-product-attention) · **Learn more:** [Transformers are SSMs (Mamba-2)](https://arxiv.org/abs/2405.21060) · [Tri Dao: State Space Duality Part I](https://tridao.me/blog/2024/mamba2-part1-model/)

---

### State Capacity, Recall Limits, and Associative Memory

**What:** A fixed-size state can hold only a fixed number of bits, so beyond some length a recurrent model cannot repeat its input exactly. Attention avoids this by storing every token. Used as an associative memory, the state also suffers crosstalk between stored pairs well before the bit limit.

**Why/When:** Predicting where SSMs fail: long verbatim copying, phone-book lookup, multi-key recall and quoting retrieved documents.

**Key eq:** Copying $L$ uniform random tokens from a vocabulary of size $V$ with $\lvert \mathcal{S} \rvert$ possible states, and a linear memory of $n$ random unit keys in $\mathbb{R}^{d_k}$:

$$
P(\mathrm{error}) \ge 1 - \frac{\lvert \mathcal{S} \rvert}{V^{L}} \quad \Rightarrow \quad \log_2 \lvert \mathcal{S} \rvert \gtrsim L \log_2 V \ \mathrm{bits \ for \ reliable \ copying}
$$

$$
S = \sum_{i=1}^{n} v_i k_i^\top, \qquad S k_j = v_j + \sum_{i \ne j} v_i (k_i^\top k_j), \qquad \mathrm{crosstalk \ variance \ per \ unit \ value \ variance} \approx \frac{n}{d_k}
$$

**Example:**

```python
import math, torch
F = torch.nn.functional; torch.manual_seed(0)
def recall(n, d=64, vocab=1000, trials=8):                    # store n pairs in one d x d state, then query each
    E, hits = F.normalize(torch.randn(vocab, d), dim=1), 0
    for _ in range(trials):
        K, y = F.normalize(torch.randn(n, d), dim=1), torch.randint(vocab, (n,))
        S = E[y].T @ K                                        # sum of outer products v k^T
        hits += ((K @ S.T @ E.T).argmax(1) == y).sum().item()
    return round(hits / (n * trials), 1)
print([(n, recall(n)) for n in (16, 64, 256, 512)])           # [(16, 1.0), (64, 1.0), (256, 0.7), (512, 0.3)]
print(int(1000 * 32 / math.log2(50000)))                      # 2050
```

**Gotchas & Edge Cases:**

- **The bound counts bits, not parameters:** more weights do not help unless the state grows. Conversely, 1,000 FP32 numbers could in principle hold 2,050 tokens from a 50,000-word vocabulary, so small states are not hopeless.
- **Capacity on paper is rarely reached:** in the copying study Transformers needed about 100 times fewer training samples than the best recurrent model, even on strings of up to 300 characters that fit in the state.
- **Scale does not close the gap:** in the same study's phone-book test a 410M Pythia Transformer beat a 2.8B Mamba once the list had 70 or more entries.
- **Perplexity hides the problem:** the same Mamba models had slightly lower perplexity on the Pile than the Pythia models that beat them at copying. Test recall directly.
- **Million-token induction is not a counterexample:** Mamba's induction-heads task extrapolates to $2^{20}$ tokens, but only one association has to survive. Length alone is easy; the number of stored items is hard.
- **Linear memories degrade gradually:** with $d_k = 64$ the example still finds almost all of 64 pairs, then falls to 0.7 at 256 and 0.3 at 512. The argmax over a codebook hides much of the crosstalk; reading out the raw vector is much noisier.
- **A larger state helps directly:** on a harder multi-query recall task, Mamba-2 improved steadily from $N = 16$ to 64 to 256.
- **Put the question first when you can:** a model that knows the query can store only what matters. With the question after a long document, the state must keep everything that might be asked.
- **Quantizing the state costs capacity:** moving it from FP32 to FP16 halves the available bits, unlike weight quantization, which leaves the state size alone.
- **A few attention layers are the usual fix:** they restore exact lookup while most layers stay recurrent. See [Hybrid Transformer-SSM Architectures](linear_rnns_hybrids.md#hybrid-transformer-ssm-architectures).

**See:** [Choosing Between Full Attention, SSMs, and Hybrids](linear_rnns_hybrids.md#choosing-between-full-attention-ssms-and-hybrids) · [Surprisal and Bits vs Nats](../00_math/information_theory.md#surprisal-and-bits-vs-nats) · [Context Rot, Lost-in-the-Middle, and Token Budgets](../10_agentic_ai/context_engineering.md#context-rot-lost-in-the-middle-and-token-budgets) · **Learn more:** [Repeat After Me](https://arxiv.org/abs/2402.01032) · [Mamba-2](https://arxiv.org/abs/2405.21060)

---

### Mamba Training Stability, Initialization, and Discretization Tricks

**What:** Mamba stays stable by keeping decay rates negative through $A = -e^{A_{\log}}$ and starting $\Delta$ log-uniformly between 0.001 and 0.1. State parameters stay in FP32 without weight decay. Discretization is exact for $A$ and simplified for $B$.

**Why/When:** Porting Mamba to a new framework, training it with mixed precision, or debugging a run that forgets everything, spikes or returns `nan`.

**Key eq:** Drawn step size $\Delta_0$, bias $b_\Delta$ of the $\Delta$ projection, state index $n = 1, \dots, N$:

$$
\Delta_0 = \exp(\mathcal{U}(\ln 0.001, \ln 0.1)), \qquad b_\Delta = \mathrm{softplus}^{-1}(\Delta_0) = \Delta_0 + \ln\left(1 - e^{-\Delta_0}\right), \qquad A_{\log, n} = \ln n
$$

$$
\bar A = e^{\Delta A}, \qquad \bar B_{\mathrm{ZOH}} = \frac{e^{\Delta A} - 1}{A} B \approx \Delta B = \bar B_{\mathrm{code}} \quad \mathrm{for} \ \Delta \lvert A \rvert \ll 1
$$

**Example:**

```python
import math, torch
F = torch.nn.functional; torch.manual_seed(0)
dt = torch.exp(torch.rand(4096) * math.log(0.1 / 0.001) + math.log(0.001))
bias = dt + torch.log(-torch.expm1(-dt))                          # stable inverse of softplus
print(torch.allclose(F.softplus(bias), dt), round(F.softplus(torch.tensor(0.0)).item(), 3))  # True 0.693
decay = lambda x, dtype: torch.exp(torch.tensor(-x, dtype=dtype)).item()
print(decay(0.001, torch.bfloat16), decay(0.004, torch.bfloat16))  # 1.0 0.99609375
print(torch.exp(torch.tensor(12.0, dtype=torch.float16)).item())  # inf
ratio = lambda x: round(-math.expm1(-x) / x, 3)                   # exact ZOH B over simplified B, x = dt * |A|
print([ratio(x) for x in (0.001, 0.1, 1.6)])                      # [1.0, 0.952, 0.499]
```

**Gotchas & Edge Cases:**

- **Frameworks may zero the $\Delta$ bias:** a post-init hook that clears all `nn.Linear` biases resets $\Delta$ to $\ln 2 = 0.693$. With $A = -1$ the state then halves every token and keeps 0.1% after 10. The reference code (as of 2026-12) marks this bias `_no_reinit`; other trainers ignore that flag.
- **BF16 can switch forgetting off:** $e^{-x}$ rounds to exactly 1.0 for $x$ below about 0.00195, and the smallest initial $\Delta$ is 0.001. Slow states then never decay. Compute the discretization and the recurrence in FP32.
- **Keep $A_{\log}$ in FP32:** in FP16, $e^{A_{\log}}$ overflows once $A_{\log} \gt 11.09$, which makes $A = -\infty$. The reference code (as of 2026-12) calls `.float()` before the exponential for this reason.
- **Do not store weights in half precision:** the authors trained with AMP, which keeps parameters in FP32, and name FP32 storage as the first thing to try when runs are unstable. Pure BF16 parameters are a different setup.
- **Exclude $A_{\log}$, $D$ and the $\Delta$ bias from weight decay:** shrinking $A_{\log}$ toward 0 pulls every rate toward $-1$ and erases the spread of timescales. A name-based rule for `bias` misses the first two.
- **Simplified $\bar B$ is not ZOH:** at $\Delta \lvert A \rvert = 1.6$ the code writes 2.0 times what exact ZOH would. $B$ is learned, so training absorbs it, but mixing the two between training and inference kernels changes the outputs.
- **Use the stable inverse softplus:** `log(exp(x) - 1)` loses digits for small $x$ in FP32. Use `x + log(-expm1(-x))`.
- **A flipped sign fails quickly:** with $A = +16$ and $\Delta = 0.1$ the state exceeds the FP32 range after 56 tokens. If `nan` appears at a similar position in every run, check the sign first.
- **Large models need extra normalization:** Mamba-2 adds a norm before the output projection because larger models became unstable. Jamba saw loss spikes at 7B scale from large activations inside Mamba layers and fixed them with RMSNorm.
- **Count residual branches when scaling init:** the reference code (as of 2026-12) divides the output projection by $\sqrt{n_{\mathrm{layers}}}$, which is 1/8 for 64 layers. With an added MLP each layer has two residual branches, so use $\sqrt{2 n_{\mathrm{layers}}}$.

**See:** [Discretization with Zero-Order Hold and Bilinear Transform](ssm_foundations.md#discretization-with-zero-order-hold-and-bilinear-transform) · [Gradient Clipping and Mixed Precision](../02_deep_learning/optimizers.md#gradient-clipping-and-mixed-precision) · [AdamW and Decoupled Weight Decay](../02_deep_learning/optimizers.md#adamw-and-decoupled-weight-decay) · [Pretraining Instabilities and Loss Spikes](../04_llm_training/pretraining_scaling.md#pretraining-instabilities-and-loss-spikes) · **Learn more:** [state-spaces/mamba](https://github.com/state-spaces/mamba) · [Mamba](https://arxiv.org/abs/2312.00752)
