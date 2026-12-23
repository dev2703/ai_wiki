# Recurrent Neural Networks and Sequence Models
> Scope: vanilla RNNs & BPTT, LSTM, GRU, bidirectional/multi-layer stacks, Seq2Seq/teacher forcing, and Bahdanau/Luong attention · **Related:** [README.md](README.md) · [nn_basics.md](nn_basics.md) · [training_dynamics.md](training_dynamics.md) · [attention.md](../03_transformers/attention.md) · **Source:** HG Part I + broader DL

### Vanilla RNN and BPTT

**What:** A vanilla RNN processes sequences step-by-step by updating a fixed-size hidden state $h_t$ with shared weights $(W_{xh}, W_{hh})$. Backpropagation Through Time (BPTT) unrolls the recurrence across $T$ steps and sums parameter gradients, turning gradient propagation across lag $k$ into a $k$-fold matrix product.

**Why/When:** Conceptually foundational for understanding vanishing gradients, hidden-state bottlenecks, and modern recurrent/SSM hybrids ([Continuous-Time Linear State Space Models](../13_state_space_models/ssm_foundations.md#continuous-time-linear-state-space-models)).

**Key eq:**

$$h_t = \tanh(W_{xh} x_t + W_{hh} h_{t-1} + b), \qquad \frac{\partial h_t}{\partial h_s} = \prod_{k=s+1}^{t} \mathrm{diag}\bigl(1 - h_k^2\bigr)\, W_{hh}$$

**Example:**

```python
import torch, torch.nn as nn
torch.manual_seed(0)
x = torch.randn(2, 5, 3)  # [B=2, T=5, d_in=3]
rnn_bf = nn.RNN(3, 4, batch_first=True)
out, h_n = rnn_bf(x)
print(tuple(out.shape), tuple(h_n.shape), torch.allclose(out[:, -1, :], h_n[-1]))  # (2, 5, 4) (1, 2, 4) True
rnn_tf = nn.RNN(3, 4)     # default batch_first=False expects [T, B, d_in]
out_tf, _ = rnn_tf(x)
print(tuple(out_tf.shape))                                                          # (2, 5, 4)
```

**Gotchas & Edge Cases:**

- **Silent `batch_first=False` default:** `nn.RNN`, `nn.LSTM`, and `nn.GRU` default to `[T, B, d]`, NOT `[B, T, d]`. Passing `[B, T, d]` runs without error and preserves the exact same shape `(2, 5, 4)` above while silently scrambling batch and time axes!
- **Exponential vanishing/exploding gradients in BPTT:** The Jacobian product scales roughly as $\sigma_{\max}(W_{hh})^{t-s}$. Singular values `< 1` erase long-range gradients exponentially (forgetting distant tokens); values `> 1` explode (requiring gradient norm clipping — see [Gradient Clipping and Mixed Precision](optimizers.md#gradient-clipping-and-mixed-precision)).
- **Forgetting `.detach()` in truncated BPTT causes OOM:** Carrying `h` across chunk boundaries without `h = h.detach()` keeps the entire previous chunk's computation graph alive, silently turning truncated BPTT into full-epoch BPTT until GPU memory explodes.
- **Sequential dependence prevents time-parallelism:** Step $t$ requires $h_{t-1}$, forcing $O(T)$ sequential kernel steps during training (unlike Transformers' $O(1)$ parallel forward over $T$).
- **Default `nonlinearity='tanh'` and zero initial state:** `nn.RNN` uses `tanh` by default; passing `h_0=None` silently initializes zeros. Switching to `nonlinearity='relu'` without orthogonal/identity init explodes activations rapidly.
- **Padding corrupts final hidden state `h_n`:** Right-padded zeros still advance the recurrence and overwrite `h_n` with post-pad states! Use `nn.utils.rnn.pack_padded_sequence` (and `pad_packed_sequence`) so padding steps are skipped cleanly.
- **`out` vs `h_n` shapes differ:** `out` has shape `[B, T, H]` (with `batch_first=True`), whereas `h_n` is **always** `[num_layers * num_dirs, B, H]` — batch is axis 1 even when `batch_first=True`!

**See:** [Backpropagation in Neural Nets](nn_basics.md#backpropagation-in-neural-nets) · [Vanishing and Exploding Gradients](training_dynamics.md#vanishing-and-exploding-gradients) · [LSTM](#lstm) · [GRU](#gru) · **Learn more:** [torch.nn.RNN](https://docs.pytorch.org/docs/stable/generated/torch.nn.RNN.html) · [Wikipedia: BPTT](https://en.wikipedia.org/wiki/Backpropagation_through_time)

---

### LSTM

**What:** Long Short-Term Memory (LSTM) adds a separate additive cell state $c_t$ regulated by three sigmoid gates (input $i_t$, forget $f_t$, output $o_t$) and a `tanh` candidate $g_t$. Because $c_t = f_t \odot c_{t-1} + i_t \odot g_t$ is additive, gradients flow nearly unchanged whenever $f_t \approx 1$.

**Why/When:** Dominant recurrent architecture for audio, streaming time series, robotics state tracking, and small-footprint edge sequence models needing reliable long-horizon gating without quadratic attention.

**Key eq:**

$$c_t = f_t \odot c_{t-1} + i_t \odot \tanh(W_{ig} x_t + W_{hg} h_{t-1} + b_g), \qquad h_t = o_t \odot \tanh(c_t)$$

**Example:**

```python
import torch, torch.nn as nn
torch.manual_seed(0)
lstm = nn.LSTM(3, 4, batch_first=True)
x = torch.randn(2, 5, 3)
out, (h_n, c_n) = lstm(x)
print(tuple(out.shape), tuple(h_n.shape), tuple(c_n.shape))       # (2, 5, 4) (1, 2, 4) (1, 2, 4)
print(sum(p.numel() for p in lstm.parameters()))                  # 144
# PyTorch gate chunk order: (i, f, g, o)
print(tuple(lstm.weight_ih_l0.shape), tuple(lstm.weight_hh_l0.shape)) # (16, 3) (16, 4)
print(torch.allclose(out[:, -1, :], h_n[-1]))                     # True
```

**Gotchas & Edge Cases:**

- **Packed gate order is `(i, f, g, o)`:** `weight_ih_l0` and `bias_ih_l0` concatenate input, forget, cell-candidate, and output gates along dim 0 (`4*H` rows). Initializing the forget gate bias positively (`+1` or `+2`) targets slice `[H : 2*H]`, NOT `[0 : H]`!
- **Two hidden tensors `(h_n, c_n)` and duplicate biases:** Passing a bare tensor instead of a tuple `(h_0, c_0)` crashes. Also PyTorch stores **both** `bias_ih` and `bias_hh` per layer (making parameter count `4*(d_in*H + H*H + 2*H)` — `144` above, not `128`), so setting forget bias to `+1` should adjust `bias_ih` (or both summing to `+1`).
- **Batch axis is ALWAYS dim 1 for `(h_n, c_n)`:** Even with `batch_first=True`, `h_n` and `c_n` keep shape `[num_layers * num_dirs, B, H]`.
- **Forget-gate initialization matters:** Default uniform init centers $f_t \approx 0.5$, shrinking gradients by $0.5^T$ immediately. Setting forget-gate bias to `+1.0` keeps $f_t \approx 0.73$ so early training preserves memory across longer spans.
- **LSTM still suffers *exploding* gradients and saturating outputs:** The cell carousel solves vanishing gradients along $c_t$ when $f_t \approx 1$, yet recurrent matrix $W_{hh}$ still feeds all 4 gates and can explode. Always pair with gradient clipping (`max_norm=1.0`).
- **Orthogonal init for `weight_hh`:** Initializing `weight_hh` with `nn.init.orthogonal_` (instead of default uniform) preserves singular values near `1`, improving long-range optimization dramatically.
- **Unbounded cell state magnitude:** Unlike `h_t` (bounded in `(-1, 1)` by `tanh`), `c_t` is additive and can grow very large over long sequences, saturating `tanh(c_t)` into its flat regime where $\partial h_t / \partial c_t \approx 0$.
- **cuDNN kernel requirements:** `nn.LSTM` dispatches to fused cuDNN only with contiguous weights/inputs, compatible dropout/bidirectional settings, and `proj_size == 0` limitations in older builds; non-contiguous weights trigger a `flatten_parameters` warning and per-call compaction overhead.

**See:** [Vanilla RNN and BPTT](#vanilla-rnn-and-bptt) · [GRU](#gru) · [Residual Connections and Highway Paths](training_dynamics.md#residual-connections-and-highway-paths) · **Learn more:** [Understanding LSTMs (Colah)](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)

---

### GRU

**What:** The Gated Recurrent Unit (GRU) merges LSTM's cell and hidden states into a single vector $h_t$ and reduces three gates to two: update gate $z_t$ (interpolating old vs new state) and reset gate $r_t$ (modulating how much past state enters the candidate). It uses 25% fewer parameters than an LSTM of equal hidden width.

**Why/When:** Faster, leaner alternative to LSTM on moderate-length sequences, speech/time-series encoders, and low-latency streaming decoders.

**Key eq:**

$$h_t = (1 - z_t) \odot \tilde{h}_t + z_t \odot h_{t-1}, \qquad \tilde{h}_t = \tanh\bigl(W_{in} x_t + b_{in} + r_t \odot (W_{hn} h_{t-1} + b_{hn})\bigr)$$

**Example:**

```python
import torch, torch.nn as nn
torch.manual_seed(0)
gru = nn.GRU(3, 4, batch_first=True)
x = torch.randn(2, 5, 3)
out, h_n = gru(x)
print(tuple(out.shape), tuple(h_n.shape))                             # (2, 5, 4) (1, 2, 4)
print(sum(p.numel() for p in gru.parameters()))                       # 108
print(tuple(gru.weight_ih_l0.shape), tuple(gru.weight_hh_l0.shape))   # (12, 3) (12, 4)
print(torch.allclose(out[:, -1, :], h_n[-1]))                         # True
```

**Gotchas & Edge Cases:**

- **PyTorch GRU gate order is `(r, z, n)` and non-standard `r` placement:** PyTorch packs `[reset, update, new]` (3 chunks of `H`), and multiplies $r_t$ *outside* $(W_{hn} h_{t-1} + b_{hn})$ rather than inside $W_{hn}(r_t \odot h_{t-1})$ as in the original Cho et al. paper. Weight ports across frameworks produce silently wrong numbers unless matched!
- **Update-gate polarity depends on convention:** In PyTorch (and Cho et al. 2014) $z_t \approx 1$ **keeps** $h_{t-1}$, the same sense as LSTM's $f_t \approx 1$; d2l/Wikipedia write the flipped form. To bias a PyTorch GRU toward memory, add a **positive** bias to the `z` slice `[H : 2*H]` of `bias_ih_l0`.
- **No separate cell state limits unbounded counting:** Merging `c` and `h` forces the exposed output to also serve as long-term memory, bounded in `(-1, 1)`. On synthetic counting tasks (e.g., matching nested parentheses), LSTMs consistently outperform GRUs.
- **Same `batch_first=False` and `h_n` axis-1 traps as RNN/LSTM:** `h_n` is always `[num_layers * num_dirs, B, H]`, and passing `[B, T, d]` without `batch_first=True` silently transposes batch and time.
- **Duplicate `bias_ih` + `bias_hh` per layer:** `3 * (d_in*H + H*H + 2*H)` gives `108` params above vs `144` for the matching LSTM (`0.75x`). Note the extra `b_{hn}` term matters explicitly in the `n` gate formula.
- **Still bounded to sequential $O(T)$ training:** Despite fewer matrix multiplies than LSTM, GRU remains sequential over time and cannot match Transformer training throughput on long contexts.

**See:** [LSTM](#lstm) · [Vanilla RNN and BPTT](#vanilla-rnn-and-bptt) · [Seq2Seq and Teacher Forcing](#seq2seq-and-teacher-forcing) · **Learn more:** [Wikipedia: GRU](https://en.wikipedia.org/wiki/Gated_recurrent_unit)

---

### Bidirectional and Multi-Layer RNNs

**What:** A bidirectional RNN runs a forward recurrence ($t=1 \to T$) and a backward recurrence ($t=T \to 1$) and concatenates their states `[h_fwd, h_bwd]` at every step, doubling output width to `2*H`. Multi-layer (stacked) RNNs feed each layer's output sequence into the next layer's input, with optional inter-layer dropout.

**Why/When:** Standard for offline sequence labeling, encoder halves of Seq2Seq models, and speech/audio encoders where future context is available at inference time.

**Key eq:**

$$h_t^{(\ell)} = \bigl[\,\overrightarrow{h}_t^{(\ell)} \;;\; \overleftarrow{h}_t^{(\ell)}\,\bigr] \in \mathbb{R}^{2H}, \qquad \text{layer }\ell+1\text{ receives input dim } 2H$$

**Example:**

```python
import torch, torch.nn as nn
torch.manual_seed(0)
bi = nn.LSTM(3, 4, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
x = torch.randn(2, 5, 3)
out, (h_n, c_n) = bi(x)
print(tuple(out.shape), tuple(h_n.shape))                                          # (2, 5, 8) (4, 2, 4)
# Top layer forward=h_n[-2], backward=h_n[-1]
print(torch.allclose(out[:, -1, :4], h_n[-2]), torch.allclose(out[:, 0, 4:], h_n[-1])) # True True
# Common bug: reading forward final state at index 0 instead of -1
print(torch.allclose(out[:, 0, :4], h_n[-2]))                                      # False
```

**Gotchas & Edge Cases:**

- **Never use bidirectional RNNs for autoregressive / causal modeling:** The backward pass reads future tokens directly, causing trivial label leakage (near-zero train loss, useless at streaming/generation time).
- **`out[:, -1, :]` is NOT the full final summary:** In a BiRNN, `out[:, -1, :H]` has seen the whole sequence forward, while `out[:, -1, H:]` has seen **only the last token** backward! Concatenate `h_n[-2]` (forward end at `t=T-1`) and `h_n[-1]` (backward end at `t=0`) instead.
- **`dropout` in `nn.RNN/LSTM/GRU` does NOT apply to `num_layers=1` or the final layer:** PyTorch applies `dropout` strictly between stacked layers (`0 .. L-2`), ignoring it with a warning when `num_layers=1`, and never applying it to the top output `out`.
- **`h_n` layer-direction indexing:** PyTorch packs `h_n` as `[num_layers * 2, B, H]` ordered `[l0_fwd, l0_bwd, l1_fwd, l1_bwd, ...]`, so indexing by `view(num_layers, num_dirs, B, H)` prevents off-by-one slicing mistakes.
- **Hidden width doubles between layers:** Layer 0 takes `d_in`, whereas layer 1+ takes `2*H` for bidirectional stacks. Parameter counts are not simply `num_layers * layer0_params`!
- **Variable-length padding leaks into backward pass:** Without `pack_padded_sequence`, the backward RNN begins at trailing pad tokens, injecting pad state into real tokens even at `t=0`. Always pack padded sequences for bidirectional encoders.
- **Deep stacked RNNs (>4 layers) lack built-in residuals:** PyTorch RNN modules do not include skip connections between layers; stacking many layers degrades gradient flow unless you wrap layers manually with residuals and LayerNorm.

**See:** [LSTM](#lstm) · [Vanilla RNN and BPTT](#vanilla-rnn-and-bptt) · [Seq2Seq and Teacher Forcing](#seq2seq-and-teacher-forcing) · [Data Leakage](../01_classic_ml/ml_fundamentals.md#data-leakage) · **Learn more:** [torch.nn.RNN](https://docs.pytorch.org/docs/stable/generated/torch.nn.RNN.html)

---

### Seq2Seq and Teacher Forcing

**What:** Seq2Seq encodes a variable-length source sequence into hidden state(s) and decodes a target sequence autoregressively from those states. Teacher forcing feeds the ground-truth previous token $y_{t-1}$ (instead of the model's own prediction $\hat{y}_{t-1}$) as decoder input at step $t$ during training.

**Why/When:** Classic encoder-decoder blueprint for translation, summarization, and ASR; teacher forcing is the exact same parallel-training trick used in causal Transformer language modeling.

**Key eq:**

$$\mathcal{L}_{\mathrm{TF}} = -\sum_{t=1}^{T_{\mathrm{tgt}}} \log P_\theta\left(y_t \mid y_{\lt t}, c\right), \qquad \text{inference: } \hat{y}_t \sim P_\theta\left(\cdot \mid \hat{y}_{\lt t}, c\right)$$

**Example:**

```python
import torch, torch.nn as nn
torch.manual_seed(0)
d = 4
enc = nn.GRU(3, d, batch_first=True); dec = nn.GRU(3, d, batch_first=True)
src = torch.randn(2, 5, 3); tgt_in = torch.randn(2, 4, 3)
_, h_enc = enc(src)                              # [1, B=2, d=4]
tf_out, _ = dec(tgt_in, h_enc)                   # teacher forcing: parallel over T=4
step_in, h, outs = tgt_in[:, :1, :], h_enc, []
for t in range(4):
    o, h = dec(step_in, h); outs.append(o); step_in = o[..., :3]
ar_out = torch.cat(outs, dim=1)
print(tuple(tf_out.shape), tuple(ar_out.shape), torch.allclose(tf_out[:, 0], ar_out[:, 0])) # (2, 4, 4) (2, 4, 4) True
```

**Gotchas & Edge Cases:**

- **Exposure bias (train-test mismatch):** Teacher forcing conditions only on gold prefixes $y_{\lt t}$, so at inference time one wrong sampled token $\hat{y}_t$ pushes the decoder into states never seen during training, compounding errors rapidly. Mitigations: scheduled sampling (caution: biased objective), DAgger, or RL post-training.
- **Off-by-one `<bos>` / `<eos>` shift bug:** Decoder input must be `[<bos>, y_1, ..., y_T]` and targets `[y_1, ..., y_T, <eos>]`. Accidentally aligning input and target at index `t` lets the model copy the current token and yields artificially near-zero loss!
- **Fixed-vector information bottleneck:** Without attention, compressing a 200-token source into one vector $h_{\mathrm{enc}}$ degrades sharply with source length. Adding cross-attention eliminates this bottleneck.
- **Encoder/decoder dimension & bidirection mismatch:** A bidirectional 2-layer encoder returns `h_enc` of shape `[4, B, H]`, which crashes or mismatches a unidirectional 2-layer decoder expecting `[2, B, H]`. Concatenate `[fwd, bwd]` and linearly project to decoder `H`.
- **Forgetting `<eos>` or max-length cap at inference:** Decoding loops without an explicit `max_new_tokens` cap hang indefinitely if the model never emits `<eos>` (common early in training or under repetition loops).
- **Length bias in raw greedy/beam search:** Unnormalized sum of log-probs favors shorter sequences (fewer negative terms). Use length penalty `(5 + len)^alpha / 6^alpha` or normalized scores during beam search.
- **Padding tokens in target loss:** Always mask `<pad>` targets with `ignore_index=pad_id` (or `-100`); otherwise the model wastes capacity predicting trailing padding.

**See:** [Bahdanau and Luong Attention](#bahdanau-and-luong-attention) · [Encoder-Only, Decoder-Only, and Encoder-Decoder](../03_transformers/transformer_block.md#encoder-only-decoder-only-and-encoder-decoder) · [Language Modeling Head](../03_transformers/prediction_heads.md#language-modeling-head) · **Learn more:** [Wikipedia: Seq2seq](https://en.wikipedia.org/wiki/Seq2seq)

---

### Bahdanau and Luong Attention

**What:** Recurrent attention lets the decoder dynamically query *all* encoder hidden states $h_1, \dots, h_{T_s}$ at each step via softmax weights $\alpha_{tj}$ and form a context vector $c_t = \sum_j \alpha_{tj} h_j$. Bahdanau uses an additive MLP score on $s_{t-1}$; Luong uses multiplicative/dot-product scoring on $s_t$.

**Why/When:** Direct historical precursor to Transformer scaled dot-product cross-attention ([Cross-Attention](../03_transformers/attention.md#cross-attention)); illustrates why dot-product scoring won for hardware efficiency.

**Key eq:**

$$e_{tj}^{\mathrm{Bah}} = v^\top \tanh(W_s s_{t-1} + W_h h_j), \qquad e_{tj}^{\mathrm{Luong}} = s_t^\top W_a h_j \text{ (or } s_t^\top h_j\text{)}, \qquad c_t = \sum_{j=1}^{T_s} \mathrm{softmax}_j(e_t)\, h_j$$

**Example:**

```python
import torch, torch.nn.functional as F
torch.manual_seed(0)
H_enc, s_t = torch.randn(1, 4, 6), torch.randn(1, 6)  # [B=1, T=4, d=6], [B=1, d=6]
# Luong dot-product score: s_t^T h_j
w_l = F.softmax(torch.einsum('bd,btd->bt', s_t, H_enc), dim=-1)
ctx_l = torch.einsum('bt,btd->bd', w_l, H_enc)
# Bahdanau additive score: v^T tanh(W_s s_t + W_h h_j)
Ws, Wh, v = torch.randn(5, 6)*0.3, torch.randn(5, 6)*0.3, torch.randn(5)*0.3
scores_b = torch.tanh((s_t @ Ws.T).unsqueeze(1) + H_enc @ Wh.T) @ v
print([round(x, 4) for x in w_l[0].tolist()], tuple(ctx_l.shape))      # [0.0107, 0.0057, 0.9763, 0.0073] (1, 6)
print([round(x, 4) for x in F.softmax(scores_b, dim=-1)[0].tolist()])  # [0.2296, 0.2948, 0.1965, 0.2791]
```

**Gotchas & Edge Cases:**

- **Missing $1/\sqrt{d}$ scaling saturates dot-product softmax:** Notice in the example above `w_l` produces a sharp `[0.0107, 0.0057, 0.9763, 0.0073]` even at $d=6$. As $d$ grows, variance of $s_t^\top h_j$ scales as $O(d)$, pushing softmax into tiny-gradient saturation unless scaled by $1/\sqrt{d}$ (introduced by Transformers).
- **Bahdanau vs Luong timing difference:** Classic Bahdanau attends using the *previous* decoder state $s_{t-1}$ and concatenates $c_t$ into the decoder *input* for step $t$; Luong attends using the *current* state $s_t$ and combines $c_t$ into the decoder *output* prediction layer.
- **Unmasked source padding leaks attention weight:** Without setting padded source positions to `-inf` *before* `softmax`, decoder steps place nonzero weight on `<pad>` vectors. Always mask padding on raw logits, never after softmax.
- **Memory blowup in Bahdanau additive expansion:** Broadcasting `W_s s_t` `[B, T_tgt, 1, d_a]` + `W_h H_enc` `[B, 1, T_src, d_a]` materializes a 4D tensor of size $B \cdot T_t \cdot T_s \cdot d_a$, far slower and heavier than Luong's GEMM-friendly matmul `Q @ K.T`.
- **No parallelization over decoder steps during input feeding:** When $c_t$ feeds back into the next RNN step $s_{t+1}$ (Bahdanau / Luong input-feeding), decoding cannot run in parallel even under teacher forcing — a major reason Transformers replaced RNN decoders.
- **Attention weights $\neq$ causal explanation:** High $\alpha_{tj}$ shows alignment strength on the encoder state at step $j$, not necessarily that source token $j$ uniquely caused output $y_t$ (encoder hidden states already mix context across the whole source).
- **General vs dot-product Luong requires matching dims:** Plain dot `s_t^T h_j` requires `d_dec == d_enc` (or `2*d_enc` projected down if bidirectional). Use bilinear `s_t^T W_a h_j` (`general`) when encoder and decoder widths differ.

**See:** [Scaled Dot-Product Attention](../03_transformers/attention.md#scaled-dot-product-attention) · [Cross-Attention](../03_transformers/attention.md#cross-attention) · [Seq2Seq and Teacher Forcing](#seq2seq-and-teacher-forcing) · [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · **Learn more:** [Attention Scoring (d2l)](https://d2l.ai/chapter_attention/attention-scoring.html)
