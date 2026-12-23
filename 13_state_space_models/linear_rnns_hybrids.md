# Linear RNNs and Hybrid Architectures
> Scope: linear attention and feature maps, GLA, DeltaNet and Gated DeltaNet, RWKV, RetNet and xLSTM, Transformer-SSM hybrids, choosing an architecture · **Related:** [ssm_foundations.md](ssm_foundations.md) · [mamba.md](mamba.md) · [attention.md](../03_transformers/attention.md) · [transformer_block.md](../03_transformers/transformer_block.md)

### Linear Attention and Kernel Feature Maps

**What:** Linear attention replaces the softmax with a product of feature maps, $\phi(q)^\top \phi(k)$. The sums over past tokens then no longer depend on the query, so they fit in a fixed-size matrix that is updated once per token. The same layer is both an attention layer and an RNN.

**Why/When:** The common ancestor of RetNet, GLA, DeltaNet and Mamba-2, and a cheap alternative when sequence length $T$ is far larger than the head dimension.

**Key eq:** Feature dimension $m$, causal attention, state $S_t \in \mathbb{R}^{d_v \times m}$ and normalizer $z_t \in \mathbb{R}^{m}$:

$$
y_t = \frac{\sum_{j \le t} v_j \ \phi(k_j)^\top \phi(q_t)}{\sum_{j \le t} \phi(k_j)^\top \phi(q_t)} = \frac{S_t \ \phi(q_t)}{z_t^\top \phi(q_t)}, \qquad \phi(x) = \mathrm{elu}(x) + 1
$$

$$
S_t = S_{t-1} + v_t \ \phi(k_t)^\top, \qquad z_t = z_{t-1} + \phi(k_t), \qquad \mathrm{cost} \ O(T m d_v) \ \mathrm{vs} \ O(T^2 d)
$$

**Example:**

```python
import torch, torch.nn.functional as F
torch.manual_seed(0); T, d = 256, 64
phi = lambda x: F.elu(x) + 1
Q, K, V = torch.randn(3, T, d, dtype=torch.float64)
W = torch.tril(phi(Q) @ phi(K).T); par = W @ V / W.sum(1, keepdim=True)          # parallel form, O(T^2)
S, z, rec = torch.zeros(d, d, dtype=torch.float64), torch.zeros(d, dtype=torch.float64), []
for q, k, v in zip(phi(Q), phi(K), V):                                           # recurrent form, O(1) state
    S += torch.outer(v, k); z += k; rec.append(S @ q / (z @ q))
print(torch.allclose(par, torch.stack(rec)))                                     # True
q = K[0]; lin = phi(K) @ phi(q); soft = torch.softmax(K @ q / d**0.5, 0)         # query equal to key 0
print(round((lin / lin.sum())[0].item(), 3), round(soft[0].item(), 2))           # 0.006 0.89
```

**Gotchas & Edge Cases:**

- **It does not approximate softmax:** with a query equal to one of 256 keys, softmax puts 0.89 of the weight on that key and $\mathrm{elu}+1$ only 0.006, close to the uniform 0.004. Swapping it into a trained Transformer breaks the model.
- **Scaling the inputs does not sharpen it:** $\mathrm{elu}+1$ grows linearly, not exponentially. Large logits that would make softmax pick one key barely change these weights.
- **The normalizer needs positive features:** with $\phi(x) = x$ the denominator can be zero or negative, and outputs blow up. Many later models drop the denominator and put a LayerNorm or GroupNorm on the output instead.
- **$\mathrm{elu}+1$ hits exact zero:** $\mathrm{elu}(x) + 1$ equals $e^x$ for $x \lt 0$, but computing $-1 + 1$ cancels. It returns 0 at $x = -20$ in FP32 and at $x = -10$ in BF16. If all features vanish, the ratio is `0/0`. Compute $e^x$ directly on the negative side.
- **It is faster only when $T \gg m$:** the state update costs $d_v \times m$ per token. Random-feature approximations of softmax need large $m$, which moves the break-even point further out.
- **Rank is capped at $m$:** the unmasked score matrix has rank at most $m$, so no more than $m$ keys can be told apart exactly. Beyond that, stored values mix.
- **Heads shrink the state:** $H$ heads of width $d/H$ store $d^2 / H$ numbers in total. More heads means less memory, unlike a KV cache, whose size does not depend on $H$.
- **Accumulate in FP32:** the state is a running sum. In BF16, adding 1 repeatedly stops at 256, so later tokens vanish from the memory.
- **Nothing is ever forgotten:** old associations are only diluted, never removed. Decay gates and delta updates in the [next card](#gated-linear-attention-deltanet-and-gated-deltanet) address this.
- **Transposes differ between papers:** this file uses $S \in \mathbb{R}^{d_v \times d_k}$ with updates $v k^\top$ and reads $S q$. GLA and RetNet store $k^\top v$ with row vectors and read $q S$.

**See:** [Scaled Dot-Product Attention](../03_transformers/attention.md#scaled-dot-product-attention) · [The Kernel Trick and Mercer Condition](../01_classic_ml/svm_kernels.md#the-kernel-trick-and-mercer-condition) · [Mamba-2 and State Space Duality](mamba.md#mamba-2-and-state-space-duality) · **Learn more:** [Transformers are RNNs](https://arxiv.org/abs/2006.16236) · [Fast Weight Programmers](https://arxiv.org/abs/2102.11174)

---

### Gated Linear Attention, DeltaNet, and Gated DeltaNet

**What:** These models fix the purely additive memory of linear attention. Gated Linear Attention (GLA) decays old content with an input-dependent gate. DeltaNet replaces the value already stored under a key by writing only the prediction error, and Gated DeltaNet does both.

**Why/When:** Linear-time language models that need better in-context recall than plain decay, and the recurrent layers in some hybrid stacks.

**Key eq:** Decay gate $\alpha_t \in (0, 1)$, write strength $\beta_t \in (0, 1)$, keys with $\Vert k_t \Vert_2 = 1$ for the delta rules:

```math
\begin{aligned}
\mathrm{GLA:} \quad & S_t = S_{t-1} \mathrm{diag}(\alpha_t) + v_t k_t^\top, \qquad \alpha_t \in (0,1)^{d_k} \\
\mathrm{DeltaNet:} \quad & S_t = S_{t-1} + \beta_t (v_t - S_{t-1} k_t) k_t^\top = S_{t-1} (I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top \\
\mathrm{Gated \ DeltaNet:} \quad & S_t = \alpha_t S_{t-1} (I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top, \qquad \alpha_t \in (0,1)
\end{aligned}
```

**Example:**

```python
import torch
k1, k2 = torch.eye(4)[0], torch.eye(4)[1]                 # orthonormal keys
seq = [(k1, 1.0), (k2, 5.0), (k1, 3.0)]                   # key 1 is written twice: 1, then updated to 3
def run(alpha, beta, delta):                              # scalar values, so S is a row vector
    S = torch.zeros(4)
    for k, v in seq:
        S = alpha * S; S = S + beta * (v - delta * (S @ k)) * k
    return [round((S @ k).item(), 2) for k in (k1, k2)]
print(run(1.0, 1.0, 0), run(0.9, 1.0, 0))                 # [4.0, 5.0] [3.81, 4.5]
print(run(1.0, 1.0, 1), run(0.9, 1.0, 1))                 # [3.0, 5.0] [3.0, 4.5]
```

**Gotchas & Edge Cases:**

- **Decay and overwrite solve different problems:** after key 1 is updated from 1 to 3, plain linear attention returns 4.0 and a 0.9 decay returns 3.81. Both delta rules return 3.0. Decay fades everything; the delta rule edits one key.
- **The error includes the decay:** Gated DeltaNet expands to $\alpha_t S_{t-1} + \beta_t (v_t - \alpha_t S_{t-1} k_t) k_t^\top$. Computing the error from the undecayed $S_{t-1}$ is a common implementation bug, and it disappears at $\alpha_t = 1$, so test with $\alpha_t \lt 1$.
- **Key norm controls stability:** along $k_t$ the old state is multiplied by $1 - \beta_t \Vert k_t \Vert^2$, so it diverges once $\beta_t \Vert k_t \Vert^2 \gt 2$. With $\beta_t = 0.9$ and $\Vert k_t \Vert^2 = 3$, 20 repeats of one key amplify the state 4e4 times. L2-normalize the keys.
- **Overwriting is exact only in the ideal case:** it needs $\beta_t = 1$, unit-norm keys, and stored keys that are identical or orthogonal. A smaller $\beta_t$ only moves the value part of the way, and writing to a correlated key also changes its neighbors. In a test with 256 random 64-dimensional keys and $\beta_t = 1$, read-back error exceeded the variance of the values for both rules, about 4.0 additive and 1.5 delta on average.
- **Each design wins a different recall test:** on 1.3B models in the Gated DeltaNet paper, pass-key retrieval at 8K tokens was 98.8 for DeltaNet, 91.8 for Gated DeltaNet and 30.4 for Mamba-2. Finding a number in real essays at 4K was 18.6, 92.2 and 56.2.
- **DeltaNet cannot clear its memory:** each step edits one direction. After a topic change, old entries stay until their keys are written again, which is why the gate was added.
- **The naive loop is sequential:** the transition $I - \beta_t k_t k_t^\top$ is dense, so the diagonal scan does not apply. Practical training uses the compact WY form for products of Householder-like matrices inside chunks.
- **Do not form GLA's parallel version by division:** dividing by cumulative gate products underflows on long sequences. Work with log sums inside a small block and pass states between chunks.
- **Gates start too forgetful by default:** a sigmoid at 0 gives $\alpha = 0.5$, which erases 99.9% in 10 tokens. GLA uses $\sigma(\cdot)^{1/16}$, which gives 0.958 at the same logit.
- **Gate shape is a design choice:** GLA has one decay per key dimension, Gated DeltaNet and Mamba-2 one scalar per head, and Mamba-1 a full matrix. Finer gates are more expressive and harder to express as matrix multiplies.

**See:** [State Capacity, Recall Limits, and Associative Memory](mamba.md#state-capacity-recall-limits-and-associative-memory) · [Input-Dependent Selection in Mamba](mamba.md#input-dependent-selection-in-mamba) · [LSTM](../02_deep_learning/rnn_lstm.md#lstm) · **Learn more:** [GLA](https://arxiv.org/abs/2312.06635) · [DeltaNet](https://arxiv.org/abs/2406.06484) · [Gated DeltaNet](https://arxiv.org/abs/2412.06464) · [Fast Weight Programmers](https://arxiv.org/abs/2102.11174)

---

### RWKV, RetNet, and Modern Parallelizable RNNs

**What:** These models keep an RNN's constant-size decode state while training most of the computation in parallel. RetNet is linear attention with a fixed exponential decay per head, and the original RWKV keeps a per-channel weighted average of values. xLSTM adds exponential gates and a matrix memory to the LSTM.

**Why/When:** Attention-free language models, streaming or on-device inference, and the background for reading later gated linear RNNs.

**Key eq:** RetNet head $i$ of $H$ with fixed decay $\gamma_i$, and the original RWKV operator with channel-wise decay $w \ge 0$ and current-token weight $u$:

$$
\mathrm{RetNet:} \ S_t = \gamma_i S_{t-1} + v_t k_t^\top, \quad y_t = S_t q_t, \quad D_{tj} = \gamma_i^{t-j} \ (t \ge j), \qquad \gamma_i = 1 - 2^{-5-i}, \ i = 0, \dots, H - 1
$$

$$
\mathrm{RWKV:} \ \mathrm{wkv}_t = \frac{\sum_{j=1}^{t-1} e^{-(t-1-j) w + k_j} \odot v_j + e^{u + k_t} \odot v_t}{\sum_{j=1}^{t-1} e^{-(t-1-j) w + k_j} + e^{u + k_t}}
$$

**Example:**

```python
import torch
torch.manual_seed(0); T, d, g = 8, 4, 1 - 2**-5                              # fastest RetNet head, gamma = 0.96875
Q, K, V = torch.randn(3, T, d, dtype=torch.float64); i = torch.arange(T)
D = torch.tril(g ** (i[:, None] - i[None, :]).double())
par = (Q @ K.T * D) @ V                                                      # parallel
S, rec = 0, []
for t in range(T): S = g * S + torch.outer(V[t], K[t]); rec.append(S @ Q[t])  # recurrent
R = V[:4].T @ (K[:4] * g ** torch.arange(3, -1, -1)[:, None])                # state after chunk 1
chunk = (Q[4:] @ K[4:].T * D[:4, :4]) @ V[4:] + (Q[4:] @ R.T) * g ** torch.arange(1, 5)[:, None]
print(torch.allclose(par, torch.stack(rec)), torch.allclose(par[4:], chunk))  # True True
gam = 1 - 2.0 ** (-5 - torch.arange(8)); half_life = torch.log(torch.tensor(0.5)) / torch.log(gam)
print([round(v) for v in half_life.tolist()], int((gam.bfloat16() == 1).sum()))  # [22, 44, 88, 177, 355, 709, 1419, 2839] 4
```

**Gotchas & Edge Cases:**

- **RetNet's decay is not learned from content:** each head has a fixed half-life, from 22 to 2,839 tokens with 8 heads. An important token fades as fast as filler. Later gated models make the decay depend on the input.
- **BF16 erases the slow decays:** 4 of the 8 RetNet $\gamma_i$ values round to exactly 1.0 in BF16, which turns those heads into plain accumulators. Keep $\gamma_i$ and the state update in FP32.
- **Mask before you exponentiate:** $\gamma^{t-j}$ for future positions grows without bound. At 3,000 tokens and $\gamma = 0.96875$ it reaches 2e41, which overflows FP32, and `inf * 0` then gives `nan`. Clamp the exponent to be non-negative, then apply the causal mask.
- **Chunk boundaries are off by one easily:** the first token of a new chunk sees the previous state decayed by $\gamma^1$, not $\gamma^0$. Test chunked output against the step-by-step form, as the example does.
- **RetNet needs positions and per-head norm:** queries and keys carry xPos-style rotations, so streaming decode must track the absolute step. GroupNorm is applied per head because different $\gamma_i$ give outputs with different variance.
- **RWKV exponentials overflow:** the raw formula sums $e^{k_j}$. Practical code tracks a running maximum and stores the sums relative to it. In FP16, $e^{12}$ is already `inf`.
- **RWKV state is a vector, not a matrix:** the original model stores a few width $d$ vectors per layer, including the previous token's input for token shift. That is far less memory for associations than a matrix state. Later RWKV versions differ, so name the version.
- **Token shift is part of the state:** time mixing and channel mixing each blend in the previous token's input. Dropping it between streaming chunks silently changes the first output of every chunk.
- **Only half of xLSTM is parallel:** mLSTM has a matrix memory and no hidden-to-hidden connections, so it can be parallelized. sLSTM keeps those connections and must run step by step.
- **Exponential gates need a stabilizer:** xLSTM input gates use $e^{x}$ and can overflow. The paper subtracts a running log-scale $m_t$ from the log-gates, which leaves outputs and gradients unchanged.

**See:** [Vanilla RNN and BPTT](../02_deep_learning/rnn_lstm.md#vanilla-rnn-and-bptt) · [ALiBi and Relative Position Biases](../03_transformers/embeddings_positional.md#alibi-and-relative-position-biases) · [Log-Space Arithmetic and Log-Sum-Exp](../00_math/calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) · **Learn more:** [RetNet](https://arxiv.org/abs/2307.08621) · [RWKV](https://arxiv.org/abs/2305.13048) · [xLSTM](https://arxiv.org/abs/2405.04517)

---

### Hybrid Transformer-SSM Architectures

**What:** Hybrids use recurrent or SSM layers for most of the stack and insert a few attention layers. The recurrent layers mix sequences cheaply, and the attention layers provide exact lookup of earlier tokens. The KV cache shrinks in proportion to the number of attention layers.

**Why/When:** Long-context language models that need retrieval quality and low serving memory. Jamba is the reference example, with one attention layer for every seven Mamba layers.

**Key eq:** $n_a$ attention layers with $h_{kv}$ KV heads of width $d_h$, $n_s$ Mamba layers of width $D$, context $T$, $b$ bytes per number:

$$
M_{\mathrm{cache}}(T) = \underbrace{2 \ n_a h_{kv} d_h T b}_{\mathrm{grows \ with} \ T} + \underbrace{n_s E D (N + w) b}_{\mathrm{constant}}, \qquad \frac{M_{\mathrm{hybrid}}}{M_{\mathrm{attention}}} \to \frac{n_a}{n_a + n_s} \ \ (T \to \infty)
$$

**Example:**

```python
def cache(ctx, n_attn, n_ssm, kv_heads, head=128, D=4096, E=2, N=16, w=4, by=2):
    kv = n_attn * 2 * kv_heads * head * ctx * by          # 16-bit keys and values
    ssm = n_ssm * E * D * (N + w) * by                    # SSM state plus convolution window
    return round(kv / 2**30, 2), round(ssm / 2**20, 2)    # GiB, MiB
ctx = 256 * 1024
print(cache(ctx, 32, 0, kv_heads=32))                     # (128.0, 0.0)
print(cache(ctx, 32, 0, kv_heads=8))                      # (32.0, 0.0)
print(cache(ctx, 4, 28, kv_heads=8))                      # (4.0, 8.75)
# rows: Llama-2-7B shape, Mixtral shape, Jamba shape; the KV sizes match Table 1 of the Jamba paper
```

**Gotchas & Edge Cases:**

- **The cache still grows with context:** 1 attention layer in 8 cuts the KV cache by 8, here from 32 to 4 GiB at 256K tokens. It does not make it constant. The 28 Mamba layers add only 8.75 MiB in total.
- **More attention is not always better:** for a 350M, 48-layer Mamba-2 model perplexity was 8.60 with no attention layers, 8.26 with 6, 8.50 with 24, and 8.68 for the Transformer baseline. The authors summarize the best ratio as around 10%.
- **The exact ratio matters little at small scale:** Jamba's 1.3B ablation found no substantial difference between ratios of 1:3 and 1:7 and chose the cheaper one. Retune if your task depends on heavy recall.
- **Placement matters somewhat:** the Mamba-2 authors found the exact position unimportant as long as attention layers are spread out and not at the very start or end.
- **Window attention does not restore global recall:** hybrids that pair recurrent layers with sliding-window attention get precise local lookup only. Anything older than the window still has to survive in the state.
- **Explicit positions may be unnecessary:** Jamba uses no positional encoding, since adding RoPE to its attention layers gave similar results. The Mamba layers before them already encode order. Do not assume this for attention-first layouts.
- **Two cache types need two policies:** KV entries can be truncated or shared by prefix, while recurrent states only exist at snapshot points. A prefix-cache hit is usable only where both are available.
- **Instability appears late:** Jamba trained smoothly at 1.3B and hit large loss spikes at 7B scale until RMSNorm was added inside the Mamba layers. Small pilot runs will not show this.
- **Count MLPs and MoE separately:** Jamba also uses MoE in every second layer, so its quality and speed do not come from Mamba alone. In Mamba-2's 2.7B test, adding attention lowered perplexity from 6.09 to 5.95, while swapping half the layers for MLPs raised it to 6.13.
- **Attention still sets the asymptotic cost:** prefill stays quadratic in $T$ with a smaller constant. At very long contexts the few attention layers dominate both time and memory.

**See:** [KV Cache Mechanics and Memory Sizing](../05_llm_systems/inference_serving.md#kv-cache-mechanics-and-memory-sizing) · [MQA and GQA](../03_transformers/attention.md#mqa-and-gqa) · [Attention Sinks and Sliding Window](../03_transformers/attention.md#attention-sinks-and-sliding-window) · [Sparse Mixture of Experts](../03_transformers/moe.md#sparse-mixture-of-experts) · **Learn more:** [Jamba](https://arxiv.org/abs/2403.19887) · [Mamba-2](https://arxiv.org/abs/2405.21060) · [Gated DeltaNet](https://arxiv.org/abs/2412.06464)

---

### Choosing Between Full Attention, SSMs, and Hybrids

**What:** The choice trades exact access to every past token against memory and time that grow with context. Full attention is the default for short contexts and heavy recall, pure SSMs suit long streams that can be summarized, and hybrids cover long contexts that also need lookup.

**Why/When:** Picking a backbone for a new model, or judging whether a linear-time model would help an existing workload.

**Key eq:** Per layer, attention with $h_{kv}$ KV heads of width $d_h$ against a recurrent layer whose state holds $s$ numbers. The two use equal cache memory at $T^{\ast}$:

$$
M_{\mathrm{attn}} \propto 2 h_{kv} d_h T, \qquad M_{\mathrm{rec}} \propto s, \qquad T^{\ast} = \frac{s}{2 h_{kv} d_h}
$$

$$
\mathrm{prefill:} \ O(T^2 d) \ \mathrm{vs} \ O(T d s'), \qquad \mathrm{decode \ per \ token:} \ O(T d) \ \mathrm{vs} \ O(d s'), \qquad s' = \mathrm{state \ size \ per \ channel}
$$

**Example:**

```python
D, E, w = 4096, 2, 4                                         # model width, expansion, conv window
kv = 2 * 8 * 128                                             # numbers per token per layer: 8 KV heads of 128
mamba1 = E * D * (16 + w)                                    # state 16 per channel, plus conv window
mamba2 = E * D * 128 + (E * D + 2 * 128) * w                 # state 128; the conv also covers B and C
print(mamba1 / kv, mamba2 / kv)                              # 80.0 528.5
mib = lambda numbers: round(numbers * 2 / 2**20, 1)          # FP16
for_T = lambda T: (mib(32 * kv * T), mib(4 * kv * T + 28 * mamba1), mib(32 * mamba1))
print(for_T(1024))                                           # (128.0, 24.8, 10.0)
print(for_T(131072))                                         # (16384.0, 2056.8, 10.0)
# columns in MiB per sequence: 32 attention layers, 4 attention + 28 Mamba layers, 32 Mamba layers
```

**Gotchas & Edge Cases:**

- **Memory break-even comes early, quality break-even may not:** per layer, the cache is smaller for Mamba after 80 tokens and for Mamba-2 after about 530. At equal parameters a pure Mamba stack has about twice the layers, which doubles both figures. That says nothing about whether the smaller state keeps what the task needs.
- **Short contexts rarely justify a switch:** the Mamba and Mamba-2 papers report their kernels passing FlashAttention-2 near 2K tokens, and GLA reports a faster standalone layer already at 1K. Layer speed is not model speed: the Mamba-2 authors note that a whole Transformer may still train faster at about 2K, because half its layers are cheap MLPs.
- **Test recall at your real length:** use copying, multi-key lookup and needle tests with realistic filler. One needle in repeated text is the easy case and separates models poorly.
- **Equal perplexity does not mean equal capability:** Mamba-2 and a Transformer matched on the Pile at 2.7B, and Mamba models with slightly better perplexity than Pythia still lost badly on phone-book lookup.
- **Compare against an efficient Transformer:** grouped-query or latent attention, sliding windows and KV quantization already cut the cache by large factors. The 32-head baseline is four times bigger than the 8-head one used here.
- **Match parameters, not layer counts:** a pure Mamba layer has no MLP, so an equal-parameter model has about twice as many layers. Per-layer benchmarks favor whichever side you did not adjust.
- **Editing and branching favor attention:** agents that rewrite earlier context, share prefixes or roll back drafts can slice a KV cache. Recurrent states need snapshots at every point you may return to.
- **Streams favor recurrence:** for audio, sensors, logs or always-on sessions with no fixed end, constant memory per session matters more than exact recall.
- **Batch size changes the answer:** at batch 1 a 16 GiB cache may fit and be fine. At high concurrency the cache limits how many sessions share a GPU, and this is where linear-state models gain most.
- **Fine-tuning cannot fix a state that is too small:** if required information exceeds the state's capacity, use retrieval, a larger state or attention layers rather than more training data.

**See:** [State Capacity, Recall Limits, and Associative Memory](mamba.md#state-capacity-recall-limits-and-associative-memory) · [Long-Context Architecture Tweaks](../03_transformers/transformer_block.md#long-context-architecture-tweaks) · [Multi-Head Latent Attention](../03_transformers/attention.md#multi-head-latent-attention) · [Prefill vs Decode Compute Characteristics](../05_llm_systems/inference_serving.md#prefill-vs-decode-compute-characteristics) · **Learn more:** [Jamba](https://arxiv.org/abs/2403.19887) · [Mamba-2](https://arxiv.org/abs/2405.21060) · [Gated DeltaNet](https://arxiv.org/abs/2412.06464)
