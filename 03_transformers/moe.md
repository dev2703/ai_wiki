# Mixture of Experts
> Scope: sparse MoE feed-forward layers, top-k routing, load balancing, capacity and token dropping, fine-grained/shared experts, and router stability losses · **Related:** [README.md](README.md) · [transformer_block.md](transformer_block.md) · [attention.md](attention.md) · [prediction_heads.md](prediction_heads.md) · [embeddings_positional.md](embeddings_positional.md) · **Source:** HG Part I + broader DL

### Sparse Mixture of Experts

**What:** A sparse MoE layer replaces the dense feed-forward block with $E$ expert FFNs and a small router. Each token is sent to its top-$k$ experts and the outputs are combined with the router weights, so total parameters grow with $E$ while per-token compute grows only with $k$.

**Why/When:** Scaling parameter count (capacity) at near-constant FLOPs; Mixtral-style models use 8 experts with top-2 per layer, and many larger models use hundreds of small experts.

**Key eq:**

$$y=\sum_{i\in\mathrm{TopK}(p)}g_i\,\mathrm{FFN}_i(x),\qquad p=\mathrm{softmax}(xW_r),\qquad g_i=\frac{p_i}{\sum_{j\in\mathrm{TopK}(p)}p_j}$$

**Example:**

```python
import torch
torch.manual_seed(0)
E, k, d = 4, 2, 3
x = torch.randn(5, d); Wr = torch.randn(d, E); W = torch.randn(E, d, d)
p = torch.softmax(x @ Wr, -1); tp, ti = p.topk(k, -1)
g = tp / tp.sum(-1, keepdim=True)
y = torch.stack([sum(g[t, r] * (x[t] @ W[ti[t, r]]) for r in range(k)) for t in range(5)])
print(ti[:3].tolist(), tuple(y.shape))  # [[3, 0], [0, 3], [3, 2]] (5, 3)
print(round(g.sum(-1).min().item(), 4), round(tp.sum(-1).min().item(), 4))  # 1.0 0.7726
print([3 * 4096 * 14336 * n for n in (1, 2, 8)])  # [176160768, 352321536, 1409286144]
```

**Gotchas & Edge Cases:**

- **Active FLOPs are not memory:** a top-2-of-8 layer computes 2 SwiGLU experts (352M parameters for $d=4096$, $d_{\mathrm{ff}}=14336$) but must store all 8 (1.41B per layer, last line above); weights, gradients and optimizer states of every expert occupy VRAM, so "13B active" can still need a 47B-parameter memory budget.
- **Decode is memory-bound across experts:** at small batch the union of selected experts across tokens covers most of the layer, so each step reads nearly all expert weights; throughput gains from sparsity appear at large batch or with expert parallelism, not for single-stream latency.
- **Selection is non-differentiable:** gradients reach the router only through the gate values $g_i$ of chosen experts; unchosen experts get no signal for that token, and renormalising over the top-$k$ (sum exactly 1.0, versus raw mass 0.77 above) changes both gradient and output scale. Mixtral-style code applies softmax over the chosen logits, which is identical.
- **Expert parallelism needs all-to-all:** tokens are shuffled to the device holding their expert and back; communication, load imbalance across ranks, and variable-length per-expert batches dominate real throughput. Naive per-expert Python loops are slow; use grouped GEMM or dropless kernels.
- **Not every layer is MoE:** many models alternate dense and MoE layers or keep the first layers dense; the choice affects stability and cache/parameter budgets, so replicate it when porting configs. Each expert is an FFN with the SwiGLU shape from [Feed-Forward Networks and SwiGLU](transformer_block.md#feed-forward-networks-and-swiglu).
- **Upcycling from dense:** initialising all experts as copies of a trained dense FFN and adding a fresh router is cheap but gives identical experts; router noise and continued training are needed to break symmetry, otherwise experts stay redundant.
- **Experts rarely specialise by topic:** analyses of open MoE models report routing correlated with token type and syntax more than with domain, so do not assume you can prune or swap "the math expert" safely.
- **Router dtype and bias:** the router is a small linear layer, usually without bias, and should be computed in FP32 even under BF16 training; see [MoE Training Stability and Router Z-Loss](#moe-training-stability-and-router-z-loss).

**See:** [Top-K and Noisy Top-K Routing](#top-k-and-noisy-top-k-routing) · [Load Balancing and Routing Collapse](#load-balancing-and-routing-collapse) · [Parameter and FLOP Accounting](transformer_block.md#parameter-and-flop-accounting) · [Gaussian Mixture Models and EM](../01_classic_ml/clustering_mixtures.md#gaussian-mixture-models-and-em) · [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · **Learn more:** [Mixture of Experts Explained (HF)](https://huggingface.co/blog/moe) · [Mixture of experts](https://en.wikipedia.org/wiki/Mixture_of_experts) · [Mixtral (HF)](https://huggingface.co/blog/mixtral)

---

### Top-K and Noisy Top-K Routing

**What:** The router scores each token against $E$ experts and keeps the $k$ largest, giving the others zero weight. Noisy top-$k$ adds learned, input-dependent Gaussian noise to the logits before selection so that near-ties explore different experts during training.

**Why/When:** $k=1$ (Switch) minimises compute and communication, $k=2$ is the classic Mixtral/GShard setting, and larger $k$ appears with fine-grained experts.

**Key eq:**

$$H(x)=xW_g+\mathcal N(0,1)\odot\mathrm{softplus}(xW_{\mathrm{noise}}),\qquad G(x)=\mathrm{softmax}\big(\mathrm{KeepTopK}(H(x),k)\big)$$

**Example:**

```python
import torch
l = torch.tensor([2.0, 1.0, 0.5, -1.0])
p = torch.softmax(l, 0); tp, ti = p.topk(2)
print([round(v, 4) for v in tp.tolist()], round(tp.sum().item(), 4))  # [0.6095, 0.2242] 0.8337
print([round(v, 4) for v in (tp / tp.sum()).tolist()])  # [0.7311, 0.2689]
print([round(v, 4) for v in torch.softmax(l[ti], 0).tolist()])  # [0.7311, 0.2689]
```

**Gotchas & Edge Cases:**

- **Softmax-then-top-k vs top-k-then-softmax:** the raw top-2 probabilities sum to only 0.8337, so using them directly shrinks the layer output; renormalising over the chosen experts equals taking the softmax of the top-$k$ logits (identical last two lines). Switch routing ($k=1$) deliberately keeps the raw probability so the gate carries gradient.
- **Gate values at $k=1$:** renormalising a single selected expert gives gate exactly 1 and removes all router gradient from the output path; Switch therefore multiplies by the un-renormalised probability.
- **Ties and ordering:** `topk` breaks ties arbitrarily and non-deterministically across devices; exact ties occur in low precision (BF16 logits 1.003 and 1.001 both round to 1.0), making routing depend on kernel details. Compute router logits in FP32.
- **Noise only in training:** the noise term must be disabled at eval and inference, otherwise expert assignment (and outputs) differ across identical runs; with distributed training each rank needs independent but reproducible noise seeds.
- **Noise vs jitter:** Switch uses multiplicative jitter on router inputs instead of additive logit noise, and later work often drops both in favour of auxiliary losses; if porting a config check which is enabled.
- **Expert choice routing flips the axis:** instead of tokens choosing experts, each expert picks its top tokens, which gives perfect load balance but lets a token be chosen by zero or many experts and breaks causal-decoding assumptions (a token's routing depends on future tokens in the batch).
- **Top-$k$ cost:** selection over $E$ is $O(E)$ per token and trivial for 8 experts but non-trivial for 256; hierarchical/group-limited routing (select expert groups first) bounds communication to a few devices.
- **Dispatch tensors:** the one-hot `[tokens, E, capacity]` dispatch used by GShard-style code is $O(TEC)$ memory; index-based `scatter`/sort dispatch is the scalable form.

**See:** [Sparse Mixture of Experts](#sparse-mixture-of-experts) · [Load Balancing and Routing Collapse](#load-balancing-and-routing-collapse) · [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · [Causal and Padding Masks](attention.md#causal-and-padding-masks) · [Log-Space Arithmetic and Log-Sum-Exp](../00_math/calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) · **Learn more:** [Mixture of Experts Explained (HF)](https://huggingface.co/blog/moe) · [Mixtral (HF)](https://huggingface.co/blog/mixtral)

---

### Load Balancing and Routing Collapse

**What:** Without a balancing term the router can send most tokens to a few experts: they train faster, get chosen more, and the rest starve (routing collapse). The standard fix is an auxiliary loss pushing the fraction of tokens $f_i$ and the mean router probability $P_i$ toward uniform.

**Why/When:** Required for stable, efficient MoE training; balance also determines GPU utilisation under expert parallelism.

**Key eq:**

$$\mathcal L_{\mathrm{aux}}=\alpha\,E\sum_{i=1}^{E}f_iP_i,\qquad f_i=\frac1T\sum_t\mathbf 1[\arg\max p_t=i],\quad P_i=\frac1T\sum_tp_{t,i},\quad \min=\alpha\ \text{at uniform}$$

**Example:**

```python
import torch
def aux(logits, E):
    p = logits.softmax(-1); f = torch.bincount(p.argmax(-1), minlength=E).float() / len(p)
    return round((E * (f * p.mean(0)).sum()).item(), 4)
bal = torch.eye(4).repeat(2, 1) * 3
col = torch.tensor([[3., 0, 0, 0]]).repeat(8, 1)
print(aux(bal, 4), aux(col, 4))  # 1.0 3.4802
```

**Gotchas & Edge Cases:**

- **Minimum is 1 at uniform:** perfectly balanced routing gives $E\sum f_iP_i=1.0$ and total collapse onto one expert gives $E\cdot P_{\max}=3.48$ here, approaching $E$ as the router saturates; scale by the coefficient $\alpha$ (Switch uses about $10^{-2}$) so it competes without dominating the language-modelling loss.
- **$f_i$ is not differentiable:** only $P_i$ carries gradient (the hard counts are constants), so the loss pushes down the probability of overloaded experts; computing $f_i$ with soft probabilities instead changes the objective. Keep `f` detached.
- **Balance over which tokens:** statistics computed per micro-batch or per sequence are noisy and over-constrain domain-specific routing; computing $f,P$ over the global batch (all-reduced across data-parallel ranks) is more faithful but costs a collective, and balancing per sequence blocks legitimate specialisation.
- **Aux loss vs quality:** a large $\alpha$ flattens routing into noise and hurts quality, a tiny one allows collapse. Loss-free balancing (DeepSeek-V3-style) adds a per-expert bias to the routing scores only for top-$k$ selection, updating it up or down by a small step according to recent load, so the gate values and gradients are not distorted.
- **Collapse is self-reinforcing and silent:** the loss curve can look healthy while 2 of 64 experts take most tokens; log per-expert token fractions, router entropy and the dropped-token rate every few hundred steps, and alert on the max/mean load ratio.
- **Initialisation matters:** large router weights at init give near one-hot probabilities and early collapse; initialise the router with a small std and start with a warmup of the balancing coefficient or noise.
- **Dead experts do not recover:** an expert with near-zero probability gets no gradient and no data; fixes are reinitialisation, router noise, or a temporary higher balance weight, not simply training longer.
- **Inference is a separate problem:** at serving time, batch composition determines expert load; balancing losses do not guarantee even load per request, so capacity and placement policies apply (see [Capacity Factor and Token Dropping](#capacity-factor-and-token-dropping)).
- **Interaction with top-$k$ and shared experts:** with shared experts the routed experts can specialise more because common knowledge is handled elsewhere; the balance loss still applies only to routed experts.

**See:** [Sparse Mixture of Experts](#sparse-mixture-of-experts) · [Capacity Factor and Token Dropping](#capacity-factor-and-token-dropping) · [Fine-Grained and Shared Experts](#fine-grained-and-shared-experts) · [Shannon Entropy](../00_math/information_theory.md#shannon-entropy) · [Expectation, Variance, and Covariance](../00_math/probability_stats.md#expectation-variance-and-covariance) · **Learn more:** [Mixture of Experts Explained (HF)](https://huggingface.co/blog/moe) · [MoE transformers (HF)](https://huggingface.co/blog/moe-transformers)

---

### Capacity Factor and Token Dropping

**What:** Each expert processes at most $C=\lceil \mathrm{cf}\cdot k\cdot T/E\rceil$ tokens per batch, where cf is the capacity factor. Tokens routed beyond an expert's capacity are dropped from that expert and, with a residual connection, pass through the layer unchanged.

**Why/When:** Fixed-shape buffers for static graphs and expert parallelism (GShard, Switch); cf of 1.0 to 1.25 in training, higher at evaluation.

**Key eq:**

$$C=\Big\lceil \mathrm{cf}\cdot\frac{k\,T}{E}\Big\rceil,\qquad \text{dropped}_i=\max(0,\ n_i-C),\qquad \text{drop rate}=\frac{\sum_i\text{dropped}_i}{kT}$$

**Example:**

```python
import math, torch
T, E, k, cf = 8, 4, 1, 1.0
cap = math.ceil(cf * k * T / E)
assign = torch.tensor([0, 0, 0, 1, 0, 2, 0, 3])
cnt = torch.bincount(assign, minlength=E)
rank = torch.stack([(assign[: t + 1] == assign[t]).sum() for t in range(T)])
keep = rank <= cap
print(cap, cnt.tolist())  # 2 [5, 1, 1, 1]
print(keep.int().tolist(), round(keep.float().mean().item(), 4))  # [1, 1, 0, 1, 0, 1, 0, 1] 0.625
```

**Gotchas & Edge Cases:**

- **First-come priority is positional bias:** here expert 0 receives 5 tokens but capacity 2, so the 3rd, 5th and 7th tokens are dropped (37.5% of tokens); processing in sequence order means later positions are dropped first, while priority by router probability (Batch Prioritized Routing) keeps the most confident tokens instead.
- **Dropped does not mean deleted:** a dropped token takes the residual path (its FFN contribution is zero), so quality degrades gracefully, but the layer silently sees less compute for exactly the tokens the router wanted to concentrate on.
- **Capacity depends on the batch:** $C$ scales with the number of tokens $T$ in the batch (or group), so a short eval or decode batch has tiny $C$ and large drop rates unless cf is raised or dropping is disabled; per-device groups of 512 to 4096 tokens trade smoothness against padding waste.
- **Padding eats capacity:** pad tokens routed to experts consume slots unless masked out of the dispatch; always exclude padded positions before routing.
- **Higher cf costs memory and FLOPs:** every expert buffer is padded to $C$ even if lightly loaded, so cf = 2 doubles expert compute and activation memory regardless of actual load; cf near 1 needs a good balance loss.
- **Dropless alternatives:** block-sparse kernels (MegaBlocks) and sort-based grouped GEMM process variable-size expert batches with no drop and no padding at the price of more complex kernels and uneven rank time; most recent large MoE training uses dropless or very high capacity.
- **Training/eval mismatch:** models trained with dropping and evaluated without it see a distribution shift in the residual path; evaluate with the same cf as training or retrain with dropless routing.
- **Expert-parallel stragglers:** the slowest rank (most-loaded expert) sets step time; a drop-less system with imbalance has no cap on that time, which is why balance losses and capacity both persist.

**See:** [Load Balancing and Routing Collapse](#load-balancing-and-routing-collapse) · [Top-K and Noisy Top-K Routing](#top-k-and-noisy-top-k-routing) · [Causal and Padding Masks](attention.md#causal-and-padding-masks) · [Residual Stream and Layer Scaling](transformer_block.md#residual-stream-and-layer-scaling) · [Tensors, Broadcasting, and Einsum](../00_math/linear_algebra.md#tensors-broadcasting-and-einsum) · **Learn more:** [Mixture of Experts Explained (HF)](https://huggingface.co/blog/moe) · [MoE transformers (HF)](https://huggingface.co/blog/moe-transformers)

---

### Fine-Grained and Shared Experts

**What:** Fine-grained MoE splits each expert into $m$ smaller experts (width $d_{\mathrm{ff}}/m$) and activates $mk$ of them, keeping parameters and active FLOPs the same but allowing far more expert combinations. Shared experts are always active for every token and absorb common knowledge so routed experts can specialise.

**Why/When:** DeepSeekMoE-style layers (e.g., an illustrative large config pairs 1 shared plus 256 routed experts with 8 active per token; check model config for exact counts); better specialisation at equal compute.

**Key eq:**

$$y=\sum_{s=1}^{N_s}\mathrm{FFN}^{\mathrm{shared}}_s(x)+\sum_{i\in\mathrm{TopK}}g_i\,\mathrm{FFN}^{\mathrm{routed}}_i(x),\qquad \#\text{combinations}=\binom{mE}{mk}\gg\binom{E}{k}$$

**Example:**

```python
import math
print(math.comb(8, 2), math.comb(64, 16))  # 28 488526937079580
d, dff = 4096, 14336
big, small = 3 * d * dff, 3 * d * (dff // 8)
print(2 * big == 16 * small)  # True
```

**Gotchas & Edge Cases:**

- **Same budget, far more routes:** top-2 of 8 offers 28 expert subsets per token, while top-16 of 64 eighth-width experts offers about $4.9\times10^{14}$ for identical total and active parameters (last line above checks the width arithmetic); more routes mean finer specialisation.
- **Small experts hurt hardware efficiency:** tiny expert GEMMs (width a few hundred to a couple of thousand) underutilise Tensor Cores and increase all-to-all message counts, so fine-grained models need fused grouped-GEMM kernels and careful expert placement.
- **Shared experts count as always-on compute:** active FLOPs are shared plus routed, not just $k$ experts; shared expert outputs are added (often unweighted) to the routed mixture, and including them in capacity or balancing calculations double counts load.
- **Shared experts change the balance problem:** with common knowledge in shared experts, routed experts can be more specialised and less uniform in load, so aggressive balancing against specialisation hurts; DeepSeek-V3-style recipes pair bias-based loss-free balancing with a small auxiliary loss (check model config for whether it is sequence-wise or batch-wise).
- **Gate normalisation differs:** some DeepSeekMoE-style configs use softmax gates over all routed experts and top-$k$ without renormalisation, while others use a sigmoid score and normalise over the selected top-$k$; check the specific model's config (`norm_topk_prob`, scoring function) before porting.
- **Group-limited routing:** with hundreds of experts, restricting each token to experts on at most a few devices (node-limited routing) bounds all-to-all traffic; this is a constraint on top-$k$ selection and changes which experts are legal, not just their weights.
- **Expert granularity vs top-$k$ scaling:** raising $m$ should scale $k$ proportionally ($mk$ active) to keep active FLOPs constant; changing only the number of experts changes the compute per token.
- **Routed scaling factor:** some configs multiply the routed output by a constant (`routed_scaling_factor`) so the shared and routed contributions have comparable norm; omitted in a port, the mix is badly balanced even though shapes are right.

**See:** [Sparse Mixture of Experts](#sparse-mixture-of-experts) · [Load Balancing and Routing Collapse](#load-balancing-and-routing-collapse) · [Multi-Head Latent Attention](attention.md#multi-head-latent-attention) · [Feed-Forward Networks and SwiGLU](transformer_block.md#feed-forward-networks-and-swiglu) · [Rank, Span, and Null Space](../00_math/linear_algebra.md#rank-span-and-null-space) · **Learn more:** [Mixture of Experts Explained (HF)](https://huggingface.co/blog/moe) · [MoE transformers (HF)](https://huggingface.co/blog/moe-transformers)

---

### MoE Training Stability and Router Z-Loss

**What:** MoE training is prone to loss spikes because the discrete router amplifies small logit changes. The router z-loss penalises the squared log-sum-exp of the router logits, $\log^2\sum_ie^{z_i}$, keeping logits small and softmax inputs well-conditioned; computing the router in FP32 avoids rounding-driven expert flips.

**Why/When:** Introduced in ST-MoE and used in later large MoE models; z-loss weight about $10^{-3}$ is the commonly cited setting alongside the balance loss.

**Key eq:**

$$\mathcal L_z=\frac1T\sum_{t=1}^{T}\Big(\log\sum_{i=1}^{E}e^{z_{t,i}}\Big)^{2},\qquad \mathcal L=\mathcal L_{\mathrm{LM}}+\alpha\,\mathcal L_{\mathrm{aux}}+c_z\,\mathcal L_z$$

**Example:**

```python
import torch
l = torch.tensor([[2., 1., 0.], [20., 10., 0.]])
z = torch.logsumexp(l, -1)
print([round(v, 4) for v in z.tolist()], round((z ** 2).mean().item(), 2))  # [2.4076, 20.0] 202.9
b = torch.tensor([1.003, 1.001, 0.5])
print(b.bfloat16().tolist(), b.topk(1).indices.item())  # [1.0, 1.0, 0.5] 0
```

**Gotchas & Edge Cases:**

- **Z-loss targets magnitude, not balance:** it penalises logits like $[20,10,0]$ (log-sum-exp 20.0, squared 400) far more than $[2,1,0]$ (2.41, squared 5.8), shrinking logits without changing which expert wins; the mean over the batch is dominated by the large-logit rows, 202.9 above. It is independent of the aux load loss and both are needed.
- **Router precision is the cheapest fix:** BF16 rounds logits 1.003 and 1.001 to the same 1.0, so ties and expert flips appear between runs and devices (second line); keep the router matmul and softmax in FP32 and cast the dispatch weights afterwards. See [Gradient Clipping and Mixed Precision](../02_deep_learning/optimizers.md#gradient-clipping-and-mixed-precision).
- **Same idea as LM z-loss:** the output-logit variant penalises $\log^2 Z$ of the vocabulary softmax to stabilise the LM head; the router version applies it per MoE layer, and logits there are `[T, E]` rather than `[T, V]`. See [Logit Soft-Capping and z-Loss](prediction_heads.md#logit-soft-capping-and-z-loss).
- **Coefficient tuning:** too small (below about $10^{-4}$) does nothing; too large flattens routing preferences and slows learning. Normalise by the number of tokens and sum across MoE layers consistently, since averaging versus summing over layers changes the effective weight by the layer count.
- **Router init and jitter:** small router init (reduced std versus other layers) and input jitter or noise early in training reduce collapse and spikes; Switch also scales down the init of the experts and uses selective precision.
- **Loss spikes need skip-and-restart tooling:** monitor gradient norm and router entropy; skipping batches that cause spikes, lowering the learning rate or restarting from an earlier checkpoint with different data order is common. Pair with gradient clipping.
- **Expert dropout and fine-tuning:** MoE models overfit small fine-tuning sets more than dense ones; higher dropout inside experts, freezing the router, or fine-tuning only some experts is used, and fine-tuning with aux loss active avoids post-hoc collapse.
- **Attention-side instabilities add up:** MoE blocks are not the only source of spikes; QK-norm and logit capping on the attention side matter too. See [Attention Pathologies](attention.md#attention-pathologies).
- **Token dropping at eval can look like instability:** a train/eval gap from capacity effects is not a numerical problem; check the drop rate before adding stability losses (see [Capacity Factor and Token Dropping](#capacity-factor-and-token-dropping)).

**See:** [Load Balancing and Routing Collapse](#load-balancing-and-routing-collapse) · [Logit Soft-Capping and z-Loss](prediction_heads.md#logit-soft-capping-and-z-loss) · [Log-Space Arithmetic and Log-Sum-Exp](../00_math/calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) · [Adam](../02_deep_learning/optimizers.md#adam) · **Learn more:** [Mixture of Experts Explained (HF)](https://huggingface.co/blog/moe) · [MoE transformers (HF)](https://huggingface.co/blog/moe-transformers)
