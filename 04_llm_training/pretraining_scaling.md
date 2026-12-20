# Pretraining and Scaling Laws
> Scope: next-token pretraining and data pipelines, Chinchilla scaling laws, data mixing and annealing, mid-training and long-context adaptation, loss spikes, and muP hyperparameter transfer · **Related:** [README.md](README.md) · [decoding.md](decoding.md) · [sft.md](sft.md) · [optimizers.md](../02_deep_learning/optimizers.md) · [prediction_heads.md](../03_transformers/prediction_heads.md) · **Source:** HG Part I + broader LLM

### Next-Token Pretraining and Data Pipelines

**What:** Causal language modeling (CLM) trains a decoder to predict every token from its prefix, minimizing cross-entropy averaged over $T$ positions. With enough data and scale this single objective yields in-context learning and reasoning. The data pipeline sets the ceiling: language and URL filters, quality classifiers, near-duplicate removal, then domain mixing. Published runs use roughly 2–18T tokens (Llama-3 405B: 15.6T; Qwen-2.5: 18T, per HG Table 1.10).

**Why/When:** The first stage of every base model (Llama-3, Qwen-2.5, PaLM); dedup and filter choices change downstream accuracy at fixed compute, which is why FineWeb-style ablations are run before launching a large job.

**Key eq:**

$$\mathcal{L}_{\mathrm{CLM}} = -\frac{1}{T}\sum_{t=1}^{T}\log P_\theta(x_t \mid x_{\lt t}), \qquad \mathrm{BPB} = \frac{\mathcal{L}_{\mathrm{nats}}\,N_{\mathrm{tok}}}{N_{\mathrm{bytes}}\ln 2}, \qquad J(A,B) = \frac{\lvert A \cap B\rvert}{\lvert A \cup B\rvert}$$

**Example:**

```python
import math
docs = ["the cat sat on the mat today", "the cat sat on the mat now", "stock prices fell sharply on friday"]
def sh(t, n=3): w = t.split(); return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
S = [sh(d) for d in docs]
jac = lambda a, b: len(a & b) / len(a | b)
print(round(jac(S[0], S[1]), 4), round(jac(S[0], S[2]), 4))   # 0.6667 0.0 : near-duplicate vs distinct pair
for nats, bytes_per_tok in [(2.3, 4.0), (2.8, 5.0)]:        # per-token loss, avg bytes per token
    print(nats, round(nats / (bytes_per_tok * math.log(2)), 4))   # 2.3 0.8295 / 2.8 0.8079 bits per byte
```

**Gotchas & Edge Cases:**

- **Per-token loss is not comparable across tokenizers:** a tokenizer with longer tokens has a higher loss per token but predicts more bytes each time. In the example, 2.8 nats/token at 5 bytes/token is **0.8079** bits/byte, better than 2.3 nats/token at 4 bytes/token (**0.8295**). Compare bits-per-byte, or keep the tokenizer fixed.
- **Label shift:** logits at position $t$ predict token $t+1$. Shifting twice (pre-shifted labels into a HuggingFace `*ForCausalLM`) trains the wrong target, and not shifting at all gives a near-zero loss that reveals nothing. Mask padding with `-100`.
- **Packing without document boundaries:** concatenating documents with an EOS token but a plain causal mask lets document B attend to document A. Decide deliberately between intra-document masking (block-diagonal mask plus position reset) and plain packing, and apply the same choice at training and evaluation.
- **Near-duplicates survive exact hashing:** one changed word defeats a content hash. The pair above shares 4 of 6 distinct 3-word shingles (Jaccard **0.6667**) despite differing in the last word. MinHash-LSH approximates Jaccard at scale; tune the threshold on a labeled sample rather than copying one.
- **Duplicates drive memorization:** repeated text is regurgitated verbatim far more often and wastes tokens (Lee et al.). Deduplicate within the corpus, then separately decontaminate against evaluation sets (see [Data Leakage](../01_classic_ml/ml_fundamentals.md#data-leakage)).
- **Quality classifiers encode their positives:** a classifier trained against Wikipedia-style references down-weights dialects, informal writing and niche domains. Audit removal rates per language and domain before trusting the filtered set.
- **Heuristic filters misfire outside English prose:** symbol-ratio and line-length rules tuned for English delete code, tables and non-Latin scripts. Set thresholds per language and domain, and check token counts after filtering (see [Tokenization Failure Modes](../03_transformers/tokenization.md#tokenization-failure-modes)).
- **Loss normalization across microbatches:** averaging per-microbatch means differs from the global token mean when valid-token counts differ. Sum token losses and divide by the global count (see [Batch Size, LR Scaling, and Gradient Accumulation](../02_deep_learning/training_dynamics.md#batch-size-lr-scaling-and-gradient-accumulation)).
- **Reproducible data order:** shard-level shuffling gives correlated batches, and an unlogged order makes a loss spike impossible to replay. Record shard and offset per step so a run can resume or skip batches exactly.

**See:** [Language Modeling Head](../03_transformers/prediction_heads.md#language-modeling-head) · [Cross-Entropy](../00_math/information_theory.md#cross-entropy) · [Perplexity](../00_math/information_theory.md#perplexity) · [Subword Tokenization Tradeoffs](../03_transformers/tokenization.md#subword-tokenization-tradeoffs) · [Causal and Padding Masks](../03_transformers/attention.md#causal-and-padding-masks) · [Sequence Packing and Attention Masking](sft.md#sequence-packing-and-attention-masking) · **Learn more:** [FineWeb blog](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1) · [Deduplicating Training Data (Lee et al.)](https://arxiv.org/abs/2107.06499)

---

### Neural Scaling Laws and Chinchilla

**What:** Pretraining loss falls as a power law in parameters $N$, training tokens $D$ and compute $C$. Chinchilla fits $L(N,D)$ with an irreducible floor plus two power-law terms, and shows that for fixed compute $C \approx 6ND$ the best $N$ and $D$ grow together, about 20 tokens per parameter. A 70B model is compute-optimal at roughly 1.4T tokens.

**Why/When:** Sizing a pretraining run, choosing between a larger model and more data, and extrapolating a loss target from small pilot runs before spending the full budget.

**Key eq:**

$$L(N,D) = E + \frac{A}{N^{\alpha_N}} + \frac{B}{D^{\beta_D}}, \qquad C \approx 6ND, \qquad N_{\mathrm{opt}} \propto C^{0.5}, \quad D_{\mathrm{opt}} \propto C^{0.5}\ \ (\text{Approaches 1–2})$$

**Example:**

```python
import math
N, D = 70e9, 1.4e12
C = 6 * N * D
print(f"{C:.3e}", D / N)                                  # 5.880e+23 20.0 : FLOPs and tokens per parameter
E, A, B, a, b = 1.69, 406.4, 410.7, 0.34, 0.28            # Chinchilla fit (Hoffmann et al.)
print(round(E + A / N**a + B / D**b, 4))                  # 1.9366 : predicted loss at 70B / 1.4T
n_opt = math.sqrt(C / (6 * 20))                           # solve C = 6 N (20 N)
print(f"{n_opt:.3e}", f"{20 * n_opt:.3e}")                # 7.000e+10 1.400e+12
print(15e12 / 8e9)                                        # 1875.0 : Llama-3 8B tokens per parameter
```

**Gotchas & Edge Cases:**

- **Compute-optimal is not inference-optimal:** Llama-3 8B saw 15T tokens, **1875** tokens per parameter, about 94 times the 20-token rule. Serving cost scales with $N$ rather than training tokens, so teams overtrain smaller models; the 20:1 ratio minimizes training loss per FLOP only.
- **`6ND` is an approximation:** it counts forward ($2ND$) plus backward ($4ND$) matmul FLOPs on non-embedding parameters. It ignores the attention term that grows with context length, and activation recomputation adds hardware FLOPs not in the model FLOPs (see [Parameter and FLOP Accounting](../03_transformers/transformer_block.md#parameter-and-flop-accounting)).
- **Which parameter count:** fits differ on whether embeddings are included. For MoE, FLOPs follow active parameters while memory follows total parameters, so scaling-law comparisons against dense models need an explicit convention (see [Sparse Mixture of Experts](../03_transformers/moe.md#sparse-mixture-of-experts)).
- **Repeated data is not new data:** Muennighoff et al. find up to about 4 epochs behave almost like unique data (8.7B model, 4 epochs: only 0.5% higher validation loss), but returns decay toward zero near 40 epochs. Plug effective unique tokens into $D$, not raw tokens seen.
- **Fits are specific to their setup:** the constants ($E=1.69$, $A=406.4$, $B=410.7$, $\alpha_N=0.34$, $\beta_D=0.28$) belong to Chinchilla's data, tokenizer and schedule (note those Approach-3 constants imply $N_{\mathrm{opt}} \propto C^{0.46}$, whereas Approaches 1–2 give $C^{0.5}$). The cosine schedule must be sized to each run's length, and refitting on your own pilots is required before trusting an extrapolation.
- **Extrapolate only a bounded distance:** fits are reliable inside the sampled range of $N$ and $D$ and degrade fast outside it. Hold out the largest pilot run and check that the fit predicts it before extrapolating another 10 times.
- **Loss is smoother than benchmarks:** next-token loss extrapolates well, but benchmark accuracy can be flat and then jump, so a loss forecast is not a capability forecast.
- **The loss floor is not zero:** loss cannot drop below the entropy of the data under that tokenizer; units are per-token cross-entropy, so changing the tokenizer shifts the whole curve (see [Cross-Entropy](../00_math/information_theory.md#cross-entropy)).

**See:** [Parameter and FLOP Accounting](../03_transformers/transformer_block.md#parameter-and-flop-accounting) · [Perplexity](../00_math/information_theory.md#perplexity) · [Double Descent and Interpolation](../02_deep_learning/training_dynamics.md#double-descent-and-interpolation) · [Learning Rate Warmup and Schedules](../02_deep_learning/optimizers.md#learning-rate-warmup-and-schedules) · [Fine-Grained and Shared Experts](../03_transformers/moe.md#fine-grained-and-shared-experts) · **Learn more:** [Neural scaling law (Wikipedia)](https://en.wikipedia.org/wiki/Neural_scaling_law) · [Chinchilla (Hoffmann et al.)](https://arxiv.org/abs/2203.15556) · [Scaling Data-Constrained LMs](https://arxiv.org/abs/2305.16264)

---

### Data Mixing, Curricula, and Annealing

**What:** A pretraining mix assigns each domain (web, code, math, multilingual) a sampling weight. Temperature-weighted sampling sets $p_i \propto n_i^{1/T_{\mathrm{mix}}}$ to flatten large sources, but upweighting a small domain repeats it. A curriculum orders data over time, and annealing ends the run with learning-rate decay on an upweighted high-quality mix.

**Why/When:** Llama-3's final mix is roughly 50% general knowledge, 25% math and reasoning, 17% code and 8% multilingual tokens, and code and math are upweighted to help reasoning; annealing tails and staged mixtures (MiMo ramps math and code to 70%) are the same idea.

**Key eq:**

$$p_i = \frac{n_i^{1/T_{\mathrm{mix}}}}{\sum_j n_j^{1/T_{\mathrm{mix}}}}, \qquad \mathrm{epochs}_i = \frac{p_i\,D_{\mathrm{budget}}}{n_i}$$

**Example:**

```python
import numpy as np
names = ["web", "code", "math", "multi"]
tokens = np.array([800, 100, 20, 80.0])                  # billions of tokens available
budget = 500.0                                           # billions of tokens to train on
for T_mix in (1.0, 2.0):
    w = tokens ** (1 / T_mix); w /= w.sum()
    epochs = w * budget / tokens                         # passes over each source
    print(T_mix, [round(v, 4) for v in w.tolist()], [round(v, 4) for v in epochs.tolist()])
# 1.0 [0.8, 0.1, 0.02, 0.08] [0.5, 0.5, 0.5, 0.5]
# 2.0 [0.5471, 0.1934, 0.0865, 0.173] [0.3419, 0.9671, 2.1625, 1.0813]
```

**Gotchas & Edge Cases:**

- **Upweighting is repetition:** at $T_{\mathrm{mix}}=2$ math gets **2.1625** epochs while web gets 0.3419. A 20B-token corpus given 30% of a 1T-token run would be seen 15 times, which memorizes. Cap epochs per domain (see [Neural Scaling Laws and Chinchilla](#neural-scaling-laws-and-chinchilla)).
- **Mixture ablations do not transfer cleanly:** weights tuned on a small proxy shift with model size and token budget. Re-validate the chosen mix at the largest proxy you can afford and treat the optimum as a range.
- **Weights are in tokens, not documents:** a tokenizer change moves the effective mix, because code and non-English text tokenize at different rates. Re-derive sampling weights after any tokenizer change (see [Subword Tokenization Tradeoffs](../03_transformers/tokenization.md#subword-tokenization-tradeoffs)).
- **Annealing confound:** the gain at the end of training mixes two effects, the learning-rate decay and the better data. Ablate decay on the original mix against decay on the annealing mix, using the same schedule (see [Learning Rate Warmup and Schedules](../02_deep_learning/optimizers.md#learning-rate-warmup-and-schedules)).
- **Annealing data contaminates benchmarks:** curated math, code and QA sets overlap GSM8K, MATH and HumanEval-style evaluations. Decontaminate by n-gram overlap before annealing, or reported gains are leakage (see [Data Leakage](../01_classic_ml/ml_fundamentals.md#data-leakage)).
- **Late data has outsized influence:** the final tokens shape style, format and what is forgotten. Keep a replay slice of earlier domains (multilingual especially) in the annealing mix to avoid regressions.
- **Curriculum evidence is weak and dataset-specific:** domain mix usually moves results more than ordering. Claim a curriculum gain only against a shuffled control with the same total mix.
- **Track per-domain validation loss:** a token-weighted average hides a domain that regresses. Plot each domain's held-out loss and use it as the signal for adjusting weights.
- **Sampler design changes variance:** drawing each sequence's domain i.i.d. gives noisier realized proportions than deterministic quotas per batch, and without shuffling inside each domain a small source can be seen in clumps.

**See:** [Next-Token Pretraining and Data Pipelines](#next-token-pretraining-and-data-pipelines) · [Mid-Training and Long-Context Adaptation](#mid-training-and-long-context-adaptation) · [Learning Rate Warmup and Schedules](../02_deep_learning/optimizers.md#learning-rate-warmup-and-schedules) · [Multi-Task SFT Data Mixing](sft.md#multi-task-sft-data-mixing) · [Class Imbalance](../01_classic_ml/ml_fundamentals.md#class-imbalance) · **Learn more:** [FineWeb blog](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1) · [PaLM (Chowdhery et al.)](https://arxiv.org/abs/2204.02311)

---

### Mid-Training and Long-Context Adaptation

**What:** Mid-training (continued pretraining, annealing) is a distinct stage between raw pretraining and post-training. It upweights STEM, math and code on curated data, extends context to 128K–256K tokens, and usually ends with a learning-rate decay. Its aim is to instill verification, backtracking and subgoal habits that later RL amplifies, rather than new facts.

**Why/When:** OctoThinker showed Llama bases stall under the same RL recipe that improves Qwen bases until mid-training closes the gap; Llama-3's annealing tail and MiMo's staged mix follow the same pattern. Long-context adaptation also raises the RoPE base.

**Key eq:**

$$\theta_i = b_{\mathrm{rope}}^{-2i/d_h}, \qquad \ell_i = 2\pi\, b_{\mathrm{rope}}^{2i/d_h}$$

**Example:**

```python
import numpy as np
d_h = 128
for base in (1e4, 5e5):
    i = np.arange(d_h // 2)
    wavelength = 2 * np.pi * base ** (2 * i / d_h)          # tokens per full RoPE rotation
    print(f"{base:.0e}", f"{wavelength.max():.0f}", int((wavelength > 8192).sum()), int((wavelength > 131072).sum()))
# 1e+04 54410 14 0
# 5e+05 2559196 29 15   (columns: base, longest wavelength, pairs above 8K, pairs above 128K, out of 64)
```

**Gotchas & Edge Cases:**

- **The mix, not the size, decides RL-readiness:** OctoThinker found Qwen bases improve steadily under RL while Llama bases stall or drift to degenerate, overly long outputs. Mid-training Llama on math web data, then question-answer and long chain-of-thought data, largely closed that gap.
- **Behaviors, not knowledge:** the purpose is verification, backtracking and subgoal decomposition. Judge a mid-training run by RL headroom (pass@k and entropy on the target tasks), not only by perplexity.
- **Budget and schedule:** OctoThinker used 200B tokens at a constant rate then 20B more while decaying; budgets run from tens to hundreds of billions of curated tokens. Plan the decay at the end rather than inheriting a finished cosine tail (see [Learning Rate Warmup and Schedules](../02_deep_learning/optimizers.md#learning-rate-warmup-and-schedules)).
- **Re-warming from a decayed checkpoint:** jumping back to the original peak learning rate causes a loss spike and forgetting. Re-warm to a lower peak, or branch from a stable-phase WSD checkpoint instead.
- **Short-context regression:** training only on long documents lowers short-context benchmark scores. Keep a share of short documents in every long-context stage.
- **Concatenated documents teach little long-range use:** stitching unrelated short texts into 128K sequences adds cost but no dependency to learn. Use naturally long sources (books, repositories) or synthetic retrieval and aggregation tasks.
- **RoPE base must match at serving:** the example shows base $10^4$ leaves 0 of 64 frequency pairs with a wavelength beyond 131072 tokens, while $5\times10^5$ leaves **15**. Serve with the same `rope_theta` the model was adapted with, or quality degrades silently (see [Context Extension with PI, NTK, and YaRN](../03_transformers/embeddings_positional.md#context-extension-with-pi-ntk-and-yarn)).
- **Advertised is not effective context:** needle-in-a-haystack passes while multi-hop and aggregation tasks fail. Plot per-position loss and use harder long-context evals (see [Long-Context Architecture Tweaks](../03_transformers/transformer_block.md#long-context-architecture-tweaks)).
- **Systems cost:** attention FLOPs and KV memory grow with length, so long stages need sequence or context parallelism (see [Context, Ring, and Expert Parallelism](../05_llm_systems/distributed_training.md#context-ring-and-expert-parallelism) and [KV Cache Mechanics and Memory Sizing](../05_llm_systems/inference_serving.md#kv-cache-mechanics-and-memory-sizing)).

**See:** [Rotary Position Embedding](../03_transformers/embeddings_positional.md#rotary-position-embedding) · [Context Extension with PI, NTK, and YaRN](../03_transformers/embeddings_positional.md#context-extension-with-pi-ntk-and-yarn) · [Data Mixing, Curricula, and Annealing](#data-mixing-curricula-and-annealing) · [SFT as RL Ceiling and Format Priming](sft.md#sft-as-rl-ceiling-and-format-priming) · [Attention Sinks and Sliding Window](../03_transformers/attention.md#attention-sinks-and-sliding-window) · **Learn more:** [OctoThinker (arXiv:2506.20512)](https://arxiv.org/abs/2506.20512)

---

### Pretraining Instabilities and Loss Spikes

**What:** A loss spike is a sudden loss increase mid-run, from a bad batch, numerical overflow or a sharp optimizer state, and it may recover or diverge. Global-norm clipping rescales the gradient $\nabla$ to a maximum norm, but is not a cure: PaLM-540B spiked about 20 times with clipping on. Z-loss penalizes drift of the softmax log-normalizer.

**Why/When:** Any run beyond a few billion parameters or a long token horizon; monitoring and recovery policy are decided before launch.

**Key eq:**

$$\hat\nabla = \nabla \cdot \min\left(1, \frac{c_{\mathrm{clip}}}{\lVert \nabla\rVert_2}\right), \qquad \mathcal{L}_z = \lambda_z\,(\log Z)^2, \quad Z = \sum_v e^{z_v}$$

**Example:**

```python
import torch
z = torch.tensor([2.0, 1.0, 0.0])
for shift in (0.0, 50.0):
    logz = torch.logsumexp(z + shift, 0)
    ce = logz - (z + shift)[0]                            # CE for target class 0
    print(shift, round(ce.item(), 4), round(logz.item(), 4), round(1e-4 * logz.item() ** 2, 4))
# 0.0 0.4076 2.4076 0.0006 / 50.0 0.4076 52.4076 0.2747 : CE identical, z-loss term differs
p = torch.nn.Parameter(torch.zeros(2)); p.grad = torch.tensor([30.0, 40.0])
n = torch.nn.utils.clip_grad_norm_([p], max_norm=1.0)     # returns the pre-clip norm
print(n.item(), [round(v, 4) for v in p.grad.tolist()])  # 50.0 [0.6, 0.8]
```

**Gotchas & Edge Cases:**

- **Clipping does not prevent spikes:** PaLM's largest model spiked roughly 20 times at irregular intervals despite clipping. Clipping caps one step's size, not the damage already done to optimizer moments or attention logits.
- **Rollback recipe:** PaLM restarted from a checkpoint roughly 100 steps before the spike and skipped roughly 200–500 batches, and the spike did not recur. The same batches replayed from an earlier checkpoint did not spike, so the cause is a batch together with a particular parameter state, not bad data alone.
- **Resume must restore the data position:** a checkpoint without the dataloader offset and RNG state cannot reproduce or skip the offending batches. Without that, a rollback just replays different data and tells you nothing.
- **Adam second-moment lag:** with Adam $\beta_2=0.999$, the variance estimate is slow after a quiet stretch, so a sudden large gradient produces an oversized step; LLM recipes often use $\beta_2=0.95$ (see [Adam](../02_deep_learning/optimizers.md#adam)).
- **Attention-logit growth:** query and key norms grow, softmax saturates and entropy collapses. QK-norm or logit capping bounds it, and Muon needs QK-clip for the same reason (see [Attention Pathologies](../03_transformers/attention.md#attention-pathologies) and [Muon](../02_deep_learning/optimizers.md#muon)).
- **Output-logit drift is invisible to cross-entropy:** adding 50 to every logit leaves CE unchanged at **0.4076** but moves $\log Z$ from 2.4076 to 52.4076, and low-precision logits lose resolution at that scale. A small $\lambda_z$ (around $10^{-4}$) pins it (see [Logit Soft-Capping and z-Loss](../03_transformers/prediction_heads.md#logit-soft-capping-and-z-loss)).
- **Low precision overflows quietly:** BF16 keeps FP32 range but only about 3 digits, so keep FP32 master weights, moments and reductions (see [Gradient Clipping and Mixed Precision](../02_deep_learning/optimizers.md#gradient-clipping-and-mixed-precision)).
- **Monitor before the spike:** log the pre-clip grad norm, per-layer max attention logit, per-batch loss and the fraction of steps clipped. If nearly every step clips, clipping has silently become a smaller learning rate.
- **Reproducible spike or hardware fault:** replay the suspect batch on a different node. If it spikes again, the cause is data and optimizer state; if not, suspect a bad GPU or silent data corruption.
- **Some runs barely spike:** Llama-3 reports only a few spikes and no need for such interventions, so budget for the worst case but do not assume it.

**See:** [Gradient Clipping and Mixed Precision](../02_deep_learning/optimizers.md#gradient-clipping-and-mixed-precision) · [Vanishing and Exploding Gradients](../02_deep_learning/training_dynamics.md#vanishing-and-exploding-gradients) · [MoE Training Stability and Router Z-Loss](../03_transformers/moe.md#moe-training-stability-and-router-z-loss) · [Pre-Norm vs Post-Norm](../03_transformers/transformer_block.md#pre-norm-vs-post-norm) · [Log-Space Arithmetic and Log-Sum-Exp](../00_math/calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) · **Learn more:** [PaLM (Chowdhery et al.)](https://arxiv.org/abs/2204.02311)

---

### Hyperparameter Transfer and muP

**What:** Under standard parameterization the best learning rate shifts as width grows, so each size needs its own sweep. Maximal Update Parametrization (muP) rescales initialization, per-layer learning rates, the readout multiplier and the attention scale with width, so each layer's update stays $O(1)$ per coordinate. Hyperparameters tuned on a narrow proxy then transfer to a wide model.

**Why/When:** Tuning a large pretraining run from a cheap proxy; the transfer is verified for width, not automatically for depth or token horizon.

**Key eq:**

$$m = \frac{d}{d_{\mathrm{base}}}, \qquad \eta_{\mathrm{hid}} = \frac{\eta_{\mathrm{base}}}{m}, \qquad \eta_{\mathrm{emb/out}} = \eta_{\mathrm{base}}, \qquad z = \frac{1}{m}\,W_{\mathrm{out}}\,h, \qquad \mathrm{attn\ scale} = \frac{1}{d_k}$$

**Example:**

```python
import torch
torch.manual_seed(0)
eta, d_base = 3e-3, 256
for d in (256, 1024, 4096):
    m = d / d_base                                        # width multiplier
    x = torch.randn(d)                                    # unit-scale input activations
    dh = eta * x.abs().sum().item()                       # Adam step dW = -eta*sign(u x^T) moves h by eta*||x||_1
    print(d, round(dh, 4), round(eta / m * x.abs().sum().item(), 4), eta / m)   # SP vs muP hidden LR eta/m
print(1 / 64, 1 / 64 ** 0.5)                              # 0.015625 0.125 : attention scale 1/d_k vs 1/sqrt(d_k)
# 256 0.5712 0.5712 0.003 / 1024 2.5389 0.6347 0.00075 / 4096 9.6305 0.6019 0.0001875
```

**Gotchas & Edge Cases:**

- **Fixed LR makes the update grow with width:** the one-step toy shows the preactivation shift rising from **0.5712** at width 256 to **9.6305** at 4096 under a fixed $\eta$, while $\eta/m$ keeps it near 0.6. That is why the optimal LR drifts down in standard parameterization.
- **The toy is one aligned step:** real muP also changes init and the readout multiplier, so use it as intuition, not as the full rule set.
- **Per-group learning rates are mandatory:** hidden matrices use $\eta/m$; embeddings and the readout (behind the $1/m$ output multiplier) keep the base LR (Adam rules). One global LR in a muP codebase destroys transfer.
- **Run a coordinate check first:** train a few steps at several widths and verify typical activation and update sizes stay flat across width; a drift means a missed multiplier. This is cheaper than a failed sweep.
- **Adam `eps` must scale too:** under muP gradients shrink with width, so a fixed `eps=1e-8` can start to dominate the denominator at large width. Scale Adam `eps` down with width and confirm with the coordinate check (see [Adam](../02_deep_learning/optimizers.md#adam)).
- **Rules are optimizer-specific:** the $1/m$ rule is for Adam-style updates, SGD uses different exponents, and Muon has its own scaling (see [Muon](../02_deep_learning/optimizers.md#muon) and [AdamW and Decoupled Weight Decay](../02_deep_learning/optimizers.md#adamw-and-decoupled-weight-decay)).
- **Attention scale is 1/d_k:** here $1/64 = 0.015625$ instead of $1/\sqrt{64} = 0.125$. Keep the default $1/\sqrt{d_k}$ in a muP model and attention logits grow with width (see [Scaled Dot-Product Attention](../03_transformers/attention.md#scaled-dot-product-attention)).
- **Tied embeddings:** with the $1/m$ output multiplier both roles want a constant LR, so tying works (`mup.MuSharedReadout`; see [Token Embeddings and Weight Tying](../03_transformers/embeddings_positional.md#token-embeddings-and-weight-tying)).
- **Transfer is width-only by default:** depth, batch size and token horizon also move the optimal LR. Depth transfer needs residual-branch scaling (see [Residual Stream and Layer Scaling](../03_transformers/transformer_block.md#residual-stream-and-layer-scaling)), and batch effects follow [Batch Size, LR Scaling, and Gradient Accumulation](../02_deep_learning/training_dynamics.md#batch-size-lr-scaling-and-gradient-accumulation).
- **Name the base width:** at $m=1$ muP equals standard parameterization, so every tuned value is meaningful only with its $d_{\mathrm{base}}$. Confirm transfer at two widths before the big run.

**See:** [Xavier and He Initialization](../02_deep_learning/training_dynamics.md#xavier-and-he-initialization) · [Adam](../02_deep_learning/optimizers.md#adam) · [Language Modeling Head](../03_transformers/prediction_heads.md#language-modeling-head) · [Neural Scaling Laws and Chinchilla](#neural-scaling-laws-and-chinchilla) · [Pretraining Instabilities and Loss Spikes](#pretraining-instabilities-and-loss-spikes) · **Learn more:** [Tensor Programs V (muP)](https://arxiv.org/abs/2203.03466)
