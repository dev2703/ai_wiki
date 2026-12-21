# Prediction Heads
> Scope: LM head, conditional/classification heads, value & reward heads, multi-token prediction (MTP), and logit soft-capping / z-loss · **Related:** [README.md](README.md) · [transformer_block.md](transformer_block.md) · [embeddings_positional.md](embeddings_positional.md) · [nn_basics.md](../02_deep_learning/nn_basics.md) · **Source:** HG Part I + broader DL

### Language Modeling Head

**What:** The language modeling (LM) head projects each final normalized hidden state $h_t \in \mathbb{R}^d$ to unnormalized vocabulary logits $z_t \in \mathbb{R}^V$, modeling next-token probabilities $P(x_{t+1} \mid x_{\le t}) = \mathrm{softmax}(z_t)$. Usually bias-free (`nn.Linear(d, V, bias=False)`), it may be tied to the input embedding matrix or learned separately.

**Why/When:** Output layer for every causal LLM during pretraining, SFT, and autoregressive decoding; dominates peak memory when $B \cdot T \cdot V$ logits are materialized in FP32.

**Key eq:**

$$z_t = W_{\mathrm{lm}} h_t \in \mathbb{R}^V, \qquad P_\theta(x_{t+1} \mid x_{\le t}) = \mathrm{softmax}(z_t), \qquad \mathcal{L}_{\mathrm{NTP}} = -\frac{1}{N}\sum_{t} \log P_\theta(x_{t+1} \mid x_{\le t})$$

**Example:**

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
B, T, d, V = 2, 4, 8, 100
h = torch.randn(B, T, d)
lm_head = nn.Linear(d, V, bias=False)
logits = lm_head(h)                          # [B, T, V]
labels = torch.randint(0, V, (B, T))
# Manual causal shift: logits at t predict token at t+1
shift_logits = logits[:, :-1, :].contiguous()
shift_labels = labels[:, 1:].contiguous()
loss = F.cross_entropy(shift_logits.view(-1, V), shift_labels.view(-1))
print(tuple(logits.shape), tuple(shift_logits.shape), round(loss.item(), 4)) # (2, 4, 100) (2, 3, 100) 4.3936
```

**Gotchas & Edge Cases:**

- **Double-shifting vs missing-shift with HuggingFace `CausalLM`:** HuggingFace's `*ForCausalLM.forward(input_ids, labels=labels)` shifts `logits[..., :-1, :]` and `labels[..., 1:]` **internally**! Pre-shifting `labels` yourself shifts by **2 tokens** (catastrophic!), whereas custom PyTorch loops that forget to shift predict token $t$ from itself (instant `~0` loss!).
- **Huge logit tensor VRAM spike:** Materializing `[B, T, V]` in FP32 for `B=4, T=4096, V=128k` consumes `8.4 GB` just for logits (and another `8.4 GB` for gradients!). Compute chunked/fused linear cross-entropy (Liger / Cut Cross-Entropy) to avoid ever materializing full logits.
- **FP32 logits before `cross_entropy`:** Computing large-vocab `log_softmax` in BF16 or FP16 loses precision and underflows rare tokens. Keep the final logit matmul or at least the softmax/logsumexp reduction in FP32.
- **Vocab padding mismatch:** Models often pad `lm_head` rows to a multiple of `64`/`128` for Tensor Cores (e.g., `128256` -> unused tail IDs). Unmasked unused tokens start receiving negative logit push every step; keep their IDs unused or mask them when sampling.
- **Initialization magnitude (`log V` baseline):** Random standard normal `lm_head` weights yield huge initial logits and loss $\gg \log V$ (for $V=128\text{k}$, uniform loss is $\ln 128000 \approx 11.76$). Initialize with small std (`~0.02` or `1/sqrt(d)` / muP `1/d`) so step-0 loss starts near $\log V$.
- **Tied-embedding optimizer & checkpoint bugs:** With `lm_head.weight = embed_tokens.weight`, never copy instead of aliasing, deduplicate parameter groups before `AdamW`, and verify `tie_weights()` after loading checkpoints (see [Weight Tying and Parameter Sharing](../02_deep_learning/nn_basics.md#weight-tying-and-parameter-sharing)).
- **Document packing boundary leak:** When packing multiple documents into one sequence, cross-entropy at the final token of document A must NOT predict the first token of document B! Mask that transition label with `-100` and reset causal mask/position IDs.

**See:** [Weight Tying and Parameter Sharing](../02_deep_learning/nn_basics.md#weight-tying-and-parameter-sharing) · [Loss Functions in Deep Learning](../02_deep_learning/nn_basics.md#loss-functions-in-deep-learning) · [Logit Soft-Capping and z-Loss](#logit-soft-capping-and-z-loss) · [Cross-Entropy](../00_math/information_theory.md#cross-entropy) · **Learn more:** [Wikipedia: Language model](https://en.wikipedia.org/wiki/Language_model) · [HuggingFace Causal LM Tasks](https://huggingface.co/docs/transformers/tasks/language_modeling)

---

### Conditional and Classification Heads

**What:** A conditional generation head reuses the exact same `lm_head` architecture while restricting loss strictly to target/response tokens (masking prompt and pad positions with `-100`). A classification head replaces `lm_head` with a pooled linear projection `pool(h) -> [B, C]` for sentiment, routing, safety guardrails, or multi-label tagging.

**Why/When:** Conditional heads power SFT and instruction following ([SFT Objective and Completion-Only Masking](../04_llm_training/sft.md#sft-objective-and-completion-only-masking)); classification heads power encoder/decoder sequence classifiers, NLI judges, and token-level NER/tagging models.

**Key eq:**

$$\mathcal{L}_{\mathrm{SFT}} = -\frac{1}{\sum_t m_t}\sum_t m_t \log P_\theta(y_t \mid x, y_{\lt t}), \qquad z_{\mathrm{cls}} = W_{\mathrm{cls}}\,\mathrm{pool}(H) + b_{\mathrm{cls}} \in \mathbb{R}^C$$

**Example:**

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
h = torch.randn(2, 5, 8)                     # [B=2, T=5, d=8]
mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
w = mask.unsqueeze(-1).float()
h_mean = (h * w).sum(1) / w.sum(1).clamp_min(1.0)
h_last = h[torch.arange(2), mask.sum(1) - 1] # last non-pad token pooling
cls_head = nn.Linear(8, 3)
print(tuple(cls_head(h_mean).shape), tuple(cls_head(h_last).shape))                                 # (2, 3) (2, 3)
tok_logits = torch.randn(2, 5, 10); tok_y = torch.tensor([[-100,-100,1,2,3],[-100,4,5,6,7]])
print(round(F.cross_entropy(tok_logits.view(-1, 10), tok_y.view(-1), ignore_index=-100).item(), 4)) # 2.8411
```

**Gotchas & Edge Cases:**

- **Pooling position bug on causal vs bidirectional models:** Bidirectional encoders (BERT) pool index `0` (`[CLS]`); **causal** decoders (Llama/GPT) MUST pool the **last non-pad token** (`last_idx` above) — pooling index `0` sees only token 0!
- **Left- vs right-padding breaks naive `h[:, -1]`:** With right-padding, `h[:, -1]` is a `<pad>` token! Derive `last_idx` from `attention_mask` (with right-padding: `mask.sum(1) - 1`, or flip mask if non-contiguous; with left-padding, `h[:, -1]` is safe).
- **Mean-pooling division by zero or pad leakage:** Unmasked `h.mean(1)` dilutes short sequences with pad embeddings; masking without `.clamp_min(1.0)` divides `0 / 0 = NaN` if an empty sequence slips into a batch.
- **Gradient-accumulation weighting bug in SFT:** Averaging `loss / accum_steps` across microbatches with wildly different response lengths (e.g., 10 vs 1000 assistant tokens) upweights short examples `100x`! Sum token losses and divide by the **global** valid-token count across the step.
- **All-`-100` SFT microbatch yields `NaN`:** When a long prompt fills `max_seq_len` and truncates the entire assistant response, all labels become `-100`, so `F.cross_entropy(..., reduction='mean')` returns `NaN` and kills training! Filter truncated prompt-only examples out of the dataset.
- **Missing EOS in SFT mask:** Masking `<|eot_id|>` / `<eos>` with `-100` prevents the model from learning when to stop generating.
- **Multi-label vs single-label head loss:** Mutually exclusive classes use `CrossEntropyLoss` (`softmax`); overlapping multi-label tags use **`BCEWithLogitsLoss`** (independent `sigmoid` per class). Swapping them forces tags to sum to 1!

**See:** [Language Modeling Head](#language-modeling-head) · [Special Tokens and Chat Templates](tokenization.md#special-tokens-and-chat-templates) · [Loss Functions in Deep Learning](../02_deep_learning/nn_basics.md#loss-functions-in-deep-learning) · [Precision, Recall, and F1](../01_classic_ml/metrics.md#precision-recall-and-f1) · **Learn more:** [HuggingFace Sequence Classification](https://huggingface.co/docs/transformers/tasks/sequence_classification) · [Wikipedia: Softmax function](https://en.wikipedia.org/wiki/Softmax_function)

---

### Value and Reward Heads

**What:** A **value head** (PPO critic) projects each hidden state to a scalar estimate $V_\phi(s_t) \in \mathbb{R}$ of expected return-to-go, trained with MSE/clipped value loss. A **reward head** (RLHF outcome/preference model) outputs a scalar quality score $r_\psi(x, y) \in \mathbb{R}$ — typically read at the final EOS token — trained with Bradley-Terry pairwise ranking loss.

**Why/When:** Core components of 4-model RLHF/PPO pipelines ([Reward Model Architectures and Training Tricks](../07_rl_for_llms/reward_models.md#reward-model-architectures-and-training-tricks), [Token-Level LLM PPO and KL Penalty Variants](../07_rl_for_llms/policy_optimization.md#token-level-llm-ppo-and-kl-penalty-variants)); swap `lm_head` (`[d, V]`) for a single linear vector (`[d, 1]`).

**Key eq:**

$$\mathcal{L}_{\mathrm{BT}} = -\mathbb{E}_{(x, y_w, y_l)}\bigl[\log \sigma\bigl(r_\psi(x, y_w) - r_\psi(x, y_l)\bigr)\bigr], \qquad \mathcal{L}_V = \tfrac{1}{2}\bigl(V_\phi(s_t) - \hat{R}_t\bigr)^2$$

**Example:**

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
d = 8; rm_head = nn.Linear(d, 1, bias=False)
nn.init.normal_(rm_head.weight, std=1.0 / (d ** 0.5))
h_w, h_l = torch.randn(4, d), torch.randn(4, d)
r_w, r_l = rm_head(h_w).squeeze(-1), rm_head(h_l).squeeze(-1)
bt_loss = -F.logsigmoid(r_w - r_l).mean()    # Bradley-Terry pairwise ranking loss
v_head = nn.Linear(d, 1)
nn.init.zeros_(v_head.weight); nn.init.zeros_(v_head.bias)
print(round(bt_loss.item(), 4), round(v_head(h_w).abs().max().item(), 4)) # 0.8067 0.0
```

**Gotchas & Edge Cases:**

- **Shift invariance of Bradley-Terry reward loss:** Adding any constant $c$ (or prompt-dependent offset $c(x)$) to $r_\psi(x, y)$ cancels identically in $r_w - r_l$. Reward models therefore drift in mean/variance across checkpoints — normalize/whiten rewards per batch or anchor with a centering term (e.g., $\lambda r^2$) before RL!
- **Initializing value head from `lm_head` or huge std breaks PPO:** A large random initial `v_head` outputs noisy values (`+-5`), injecting massive fake TD errors into GAE advantages at step 0 and destabilizing the policy. Zero-init (or tiny `std=1/sqrt(d)` / `1e-2`) `v_head` and run critic warmup steps before updating the actor!
- **`bias=True` vs `bias=False` on reward/value heads:** Reward heads usually use `bias=False` because additive bias cancels in Bradley-Terry pairs (leaving the bias param unregularized/dead). Value heads *should* keep `bias=True` so they can represent nonzero baseline returns quickly.
- **Silent `[B]` vs `[B, 1]` broadcast bug:** Forgetting `.squeeze(-1)` on `r_w` (`[B, 1]`) when subtracting `r_l` (`[B]`) silently broadcasts into a `[B, B]` matrix and produces finite garbage loss!
- **Never compute raw `log(sigmoid(diff))`:** Large negative margins saturate `sigmoid(-100) = 0 -> log(0) = -inf`. Always use `F.logsigmoid(r_w - r_l)`.
- **Evaluating reward at the wrong token (EOS vs last pad):** For outcome reward models trained on variable-length sequences, reading the score at `h[:, -1]` with right-padding scores a **pad token** instead of the EOS token! Index explicitly at the EOS/last valid position.
- **Weight decay & dropout on value/reward heads:** Turn **dropout off** (`0.0`) during RLHF critic/RM passes (dropout noise makes reward rankings and value targets jitter across identical prompts!). Avoid heavy weight decay on the tiny `[d, 1]` scalar head.
- **Reward model overfitting in ~1 epoch:** Pairwise preference datasets are small; reward models routinely memorize/overfit after `1`–`2` epochs, driving validation loss up and producing severe reward hacking under RL/Best-of-N optimization.

**See:** [Conditional and Classification Heads](#conditional-and-classification-heads) · [Loss Functions in Deep Learning](../02_deep_learning/nn_basics.md#loss-functions-in-deep-learning) · [Log-Space Arithmetic and Log-Sum-Exp](../00_math/calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) · **Learn more:** [torch.nn.BCEWithLogitsLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html)

---

### Multi-Token Prediction Heads

**What:** Multi-token prediction (MTP) attaches $K$ auxiliary prediction heads predicting future tokens $x_{t+2}, \dots, x_{t+1+K}$ alongside standard next-token prediction ($x_{t+1}$). The heads reuse the shared `lm_head` (keeping parameter overhead small) and act both as a richer training objective and as built-in draft heads for self-speculative decoding ([Draft Models, Medusa, EAGLE, and MTP](../05_llm_systems/speculative_decoding.md#draft-models-medusa-eagle-and-mtp)).

**Why/When:** Adopted in DeepSeek-V3 (sequential MTP modules), Meta's parallel MTP work, and speculative-decoding assistants; improves representation planning and speeds up inference decoding by `1.4–2x+`.

**Key eq:**

$$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{NTP}}(x_{t+1}) + \frac{\lambda_{\mathrm{MTP}}}{K}\sum_{k=1}^K \mathcal{L}_k(x_{t+1+k}), \qquad h_t^{(k)} = \mathrm{MTP}_k\bigl(h_t^{(k-1)},\, e(x_{t+k})\bigr)$$

**Example:**

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
B, T, d, V, K = 2, 6, 8, 50, 2
h, toks = torch.randn(B, T, d), torch.randint(0, V, (B, T))
lm_head = nn.Linear(d, V, bias=False)
mtp_proj = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(K)])
losses = []
for k in range(1, K + 1):
    hk = mtp_proj[k - 1](h[:, :-(k + 1), :])  # head k at t predicts t + k + 1
    losses.append(F.cross_entropy(lm_head(hk).reshape(-1, V), toks[:, k + 1:].reshape(-1)))
loss_mtp = 0.3 * sum(losses) / K
print([round(l.item(), 4) for l in losses], round(loss_mtp.item(), 4)) # [3.9341, 3.7387] 1.1509
```

**Gotchas & Edge Cases:**

- **Off-by-one target alignment bug:** `h[:, t]` already predicts `x_{t+1}` via `lm_head`, so extra head `k` must read `h[:, :-(k+1)]` and target `toks[:, k+1:]` (as above); aligning by `k` silently turns head 1 into a duplicate of next-token prediction.
- **Parallel vs sequential (DeepSeek-V3) MTP:** Independent parallel heads predict $x_{t+2}, \dots, x_{t+1+K}$ *without* seeing $x_{t+1}$, which struggles with high-entropy tokens. Sequential MTP feeds the previous embedding `e(x_{t+k})` into a lightweight causal block, keeping causal chains coherent and improving speculative acceptance rates.
- **Unnormalized MTP weight hurts NTP quality:** Setting $\lambda_{\mathrm{MTP}}$ too high (`>= 1.0`) pulls trunk features away from exact next-token calibration; typical values are `0.1–0.3` (often annealed down late in training).
- **Document-packing boundary leakage multiplies by $K$:** With `K`-step lookahead, the last $K$ tokens of document A must be masked from predicting the start of document B — not just the last 1 token!
- **Extra activation memory from $K$ logit tensors:** Materializing $K$ separate `[B, T, V]` logit matrices blows up VRAM linearly in $K$. Compute heads sequentially and fuse cross-entropy (or drop MTP heads at inference when not doing speculative decoding).
- **MTP trunk gradient conflict (Soft-MTP insight):** Standard cross-entropy MTP sends noisy high-variance gradients from hard distant tokens straight into the shared trunk and output head, which can collapse the effective rank of `lm_head`. Soft-MTP aligns MTP heads toward the model's own NTP distribution to preserve draft acceptance and output-head rank.
- **Inference memory savings:** If you only want standard greedy/sampled decoding, simply discard the MTP projection weights at deployment (`0` serving overhead).

**See:** [Language Modeling Head](#language-modeling-head) · [Parameter and FLOP Accounting](transformer_block.md#parameter-and-flop-accounting) · [Loss Functions in Deep Learning](../02_deep_learning/nn_basics.md#loss-functions-in-deep-learning) · **Learn more:** [HuggingFace Causal LM Tasks](https://huggingface.co/docs/transformers/tasks/language_modeling)

---

### Logit Soft-Capping and z-Loss

**What:** **Logit soft-capping** smoothly squashes raw attention or LM-head logits into $(-c, c)$ via $c \tanh(z / c)$ (Gemma-2, Grok-1) to prevent extreme spikes and FP16/BF16 overflow. **z-loss** (PaLM, Chameleon, Olmo-2) adds a tiny quadratic penalty $\alpha_z (\log \sum_v e^{z_v})^2$ anchoring the softmax partition function $\log Z$ near `0` against drift.

**Why/When:** Both curb runaway logit growth that destabilizes BF16 mixed-precision pretraining and triggers sudden late-stage loss spikes (for MoE router z-loss, see [MoE Training Stability and Router Z-Loss](moe.md#moe-training-stability-and-router-z-loss)).

**Key eq:**

$$\tilde{z} = c\,\tanh\left(\frac{z}{c}\right), \quad \frac{d\tilde{z}}{dz} = 1 - \tanh^2\left(\frac{z}{c}\right), \qquad \mathcal{L}_z = \alpha_z \left(\log \sum_{v=1}^V e^{z_v}\right)^2$$

**Example:**

```python
import torch
logits = torch.tensor([-100., -10., 0., 10., 100.], requires_grad=True)
cap = 30.0
capped = cap * torch.tanh(logits / cap)
capped.sum().backward()
print([round(v, 4) for v in capped.tolist()])            # [-29.9237, -9.6454, 0.0, 9.6454, 29.9237]
print([round(v, 4) for v in logits.grad.tolist()])       # [0.0051, 0.8966, 1.0, 0.8966, 0.0051]
# PaLM-style auxiliary z-loss: alpha * logsumexp(z)^2
z = torch.tensor([[10.0, 12.0, 8.0], [100.0, 102.0, 98.0]])
lse = torch.logsumexp(z, dim=-1)
z_loss = 1e-4 * lse.pow(2)
print([round(v, 4) for v in lse.tolist()], [round(v, 4) for v in z_loss.tolist()]) # [12.1429, 102.1429] [0.0147, 1.0433]
```

**Gotchas & Edge Cases:**

- **Soft-capping saturates gradients at large $\lvert z \rvert$:** At `cap=30.0` and `z=100`, the derivative drops to **`0.0051`** (almost zero!). Once logits stray past ~`2c`, updates stall and can freeze runaway projections instead of pulling them back — pair with weight decay or z-loss.
- **Breaks FlashAttention fast paths:** Attention-score soft-capping (`c * tanh(QK^T / sqrt(d) / c)`, e.g., Gemma-2 `cap=50.0` attn / `30.0` final) prevents calling stock unfused/older FlashAttention kernels unless using custom FlexAttention/FlashAttn-2 softcap kernels — slowing throughput markedly!
- **Softmax shift invariance causes silent logit drift:** Because $\mathrm{softmax}(z) = \mathrm{softmax}(z + b)$ for any constant $b$, cross-entropy never penalizes the mean offset of logits! Over long BF16 runs, `logsumexp(z)` silently drifts to `100+`, losing BF16 mantissa precision. `z-loss` (`alpha_z = 1e-4`) breaks shift invariance cleanly (`0.0147` vs `1.0433` above!).
- **Applying `z-loss` after subtracting `max(z)` destroys it:** Since $\log \sum_v e^{z_v - m} = \log Z - m$, subtracting max removes the very drift `z-loss` tries to suppress! Use numerically stable `torch.logsumexp(z, dim=-1)` (which subtracts *and adds back* $m$).
- **Overly large `alpha_z` distorts probabilities:** Standard `alpha_z = 1e-4` barely alters logits at healthy magnitudes (`lse ~ 12 -> 0.0147`), while raising `alpha_z` to `1e-2` crushes peak probabilities and harms entropy/calibration.
- **Must compute `logsumexp` and `tanh` in FP32:** Computing `logsumexp` or `z_loss = lse ** 2` in FP16 overflows once `logsumexp >= 256` (`256^2 = 65536 > 65504`; `102^2 = 10404` still fits). Upcast `z` to FP32 first.
- **Temperature-sampling interaction with final soft-capping:** Capping final logits at `[-30, 30]` bounds max possible log-prob margin (`60` nats), which rarely affects normal sampling yet changes extreme low-entropy tokens and alters calibration under distillation if the teacher was uncapped.

**See:** [Language Modeling Head](#language-modeling-head) · [MoE Training Stability and Router Z-Loss](moe.md#moe-training-stability-and-router-z-loss) · [Log-Space Arithmetic and Log-Sum-Exp](../00_math/calculus_autodiff.md#log-space-arithmetic-and-log-sum-exp) · [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · **Learn more:** [Wikipedia: Softmax function](https://en.wikipedia.org/wiki/Softmax_function)
