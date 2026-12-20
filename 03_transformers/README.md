# Transformers & LLM Architecture (`03_transformers/`)

> Scope: Tokenization, embeddings & positional encodings (RoPE/ALiBi/YaRN/NoPE), attention variants (MHA/MQA/GQA/MLA), transformer blocks & SwiGLU, prediction heads/MTP, and sparse Mixture of Experts. · **Prereqs:** [00_math/README.md](../00_math/README.md) · [02_deep_learning/README.md](../02_deep_learning/README.md) · **Style Guide:** [STYLE.md](../STYLE.md) · **Source:** HG Part I (pp. 57–109) + broader LLM architecture

## How These Topics Connect

```mermaid
flowchart LR
    DL["02_deep_learning/<br/>Norms, AdamW, Residuals"]
    TOK["tokenization.md<br/>BPE, WordPiece, Unigram"]
    EMB["embeddings_positional.md<br/>Embeddings, RoPE, YaRN"]
    ATT["attention.md<br/>SDPA, Masks, GQA, MLA"]
    BLK["transformer_block.md<br/>Pre-Norm, SwiGLU, FLOPs"]
    HEAD["prediction_heads.md<br/>LM, Value, MTP, Soft-Cap"]
    MOE["moe.md<br/>Sparse Routing, Balance"]

    TOK -->|"Token IDs"| EMB
    EMB -->|"Q/K rotated + stream"| ATT
    DL -->|"RMSNorm / LN"| BLK
    ATT -->|"Self/Cross attn"| BLK
    BLK -->|"Replaces dense FFN"| MOE
    MOE -->|"Sparse blocks"| BLK
    BLK -->|"Final hidden state"| HEAD
```

## Module Index & Locked Anchors

### [tokenization.md](tokenization.md)
[Subword Tokenization Tradeoffs](tokenization.md#subword-tokenization-tradeoffs) · [BPE and Byte-Level BPE](tokenization.md#bpe-and-byte-level-bpe) · [WordPiece](tokenization.md#wordpiece) · [Unigram and SentencePiece](tokenization.md#unigram-and-sentencepiece) · [Special Tokens and Chat Templates](tokenization.md#special-tokens-and-chat-templates) · [Tokenization Failure Modes](tokenization.md#tokenization-failure-modes)

### [embeddings_positional.md](embeddings_positional.md)
[Token Embeddings and Weight Tying](embeddings_positional.md#token-embeddings-and-weight-tying) · [Sinusoidal Positional Encoding](embeddings_positional.md#sinusoidal-positional-encoding) · [Learned Positional Embeddings](embeddings_positional.md#learned-positional-embeddings) · [Rotary Position Embedding](embeddings_positional.md#rotary-position-embedding) · [ALiBi and Relative Position Biases](embeddings_positional.md#alibi-and-relative-position-biases) · [Context Extension with PI, NTK, and YaRN](embeddings_positional.md#context-extension-with-pi-ntk-and-yarn) · [NoPE and Position Implicitness](embeddings_positional.md#nope-and-position-implicitness)

### [attention.md](attention.md)
[Scaled Dot-Product Attention](attention.md#scaled-dot-product-attention) · [Causal and Padding Masks](attention.md#causal-and-padding-masks) · [Multi-Head Attention](attention.md#multi-head-attention) · [MQA and GQA](attention.md#mqa-and-gqa) · [Multi-Head Latent Attention](attention.md#multi-head-latent-attention) · [Cross-Attention](attention.md#cross-attention) · [Attention Sinks and Sliding Window](attention.md#attention-sinks-and-sliding-window) · [Attention Pathologies](attention.md#attention-pathologies)

### [transformer_block.md](transformer_block.md)
[Encoder-Only, Decoder-Only, and Encoder-Decoder](transformer_block.md#encoder-only-decoder-only-and-encoder-decoder) · [Pre-Norm vs Post-Norm](transformer_block.md#pre-norm-vs-post-norm) · [Feed-Forward Networks and SwiGLU](transformer_block.md#feed-forward-networks-and-swiglu) · [Residual Stream and Layer Scaling](transformer_block.md#residual-stream-and-layer-scaling) · [Parameter and FLOP Accounting](transformer_block.md#parameter-and-flop-accounting) · [Long-Context Architecture Tweaks](transformer_block.md#long-context-architecture-tweaks)

### [prediction_heads.md](prediction_heads.md)
[Language Modeling Head](prediction_heads.md#language-modeling-head) · [Conditional and Classification Heads](prediction_heads.md#conditional-and-classification-heads) · [Value and Reward Heads](prediction_heads.md#value-and-reward-heads) · [Multi-Token Prediction Heads](prediction_heads.md#multi-token-prediction-heads) · [Logit Soft-Capping and z-Loss](prediction_heads.md#logit-soft-capping-and-z-loss)

### [moe.md](moe.md)
[Sparse Mixture of Experts](moe.md#sparse-mixture-of-experts) · [Top-K and Noisy Top-K Routing](moe.md#top-k-and-noisy-top-k-routing) · [Load Balancing and Routing Collapse](moe.md#load-balancing-and-routing-collapse) · [Capacity Factor and Token Dropping](moe.md#capacity-factor-and-token-dropping) · [Fine-Grained and Shared Experts](moe.md#fine-grained-and-shared-experts) · [MoE Training Stability and Router Z-Loss](moe.md#moe-training-stability-and-router-z-loss)

---

## Cross-Cutting Transformer & LLM Architecture Gotchas

- **Head-split reshape vs permute bug:** Splitting `[B, T, d]` into heads requires `.view(B, T, H, d_h).transpose(1, 2)` — calling `.view(B, H, T, d_h)` directly scrambles tokens across heads without raising a shape error! Always verify with a tiny `torch.arange` sanity check.
- **Boolean vs additive mask polarity in PyTorch SDPA:** In `F.scaled_dot_product_attention`, a **boolean** `attn_mask` keeps `True` and masks `False`, whereas `nn.MultiheadAttention(key_padding_mask=...)` masks **`True`** and keeps `False` — exact opposite conventions! With float masks, masked entries use `-inf` (never `-1e9` if BF16/FP16 saturation or non-zero softmax leakage matters; avoid all-masked rows which give `NaN`).
- **RoPE pairing convention (interleaved vs rotate-half):** GPT-NeoX / HuggingFace Llama use **split-half** pairing `(x[..., :d/2], x[..., d/2:])`, whereas the original RoFormer paper / GPT-J use **interleaved** pairs `(x[..., 0::2], x[..., 1::2])`. Loading weights across conventions produces garbage attention scores even though every shape matches!
- **Left vs right padding & `position_ids`:** Training uses right-padding; batched autoregressive **generation** requires **left-padding** so the last token aligns at index `-1`. Always pass explicit `position_ids` derived from `attention_mask.cumsum(-1) - 1` (clamped at 0) — otherwise pad tokens shift real RoPE positions!
- **Double-BOS / missing-EOS chat template bug:** Applying `apply_chat_template(..., tokenize=False)` followed by `tokenizer(text)` with `add_special_tokens=True` silently prepends a **second** `<bos>` token, degrading instruction following and stalling generation.
- **Precision-sensitive islands:** Softmax attention scores, `RMSNorm`/`LayerNorm` variance, rotary `cos`/`sin` frequency computation (`10000**(-2j/d)` loses precision in BF16!), LM-head logits/cross-entropy, and MoE router gating should compute in **FP32** even during BF16 training.
- **SwiGLU width factor ($8/3\,d$, not $4d$):** SwiGLU uses **three** projections (`W_gate`, `W_up`, `W_down`) instead of two (`W_1`, `W_2`). Setting hidden width $d_{\mathrm{ff}} = \frac{8}{3}d$ (rounded to a multiple of `64`/`128`/`256` for Tensor Cores) matches the parameter count of a standard $4d$ ReLU/GELU FFN.
- **MoE active FLOPs ≠ VRAM footprint:** A sparse MoE with 8 experts (top-2 active) cuts per-token FLOPs sharply yet still stores **all 8 experts' weights, gradients, and optimizer states** in GPU memory — and suffers token dropping whenever a batch overloads one expert past its capacity factor.
- **Silent tied-embedding double-update / wrong param count:** Tying `lm_head.weight = embed.weight` saves $V \cdot d$ params (`~524M` for $V=128\text{k}, d=4096$!). Summing `p.numel()` via `model.parameters()` deduplicates tied tensors, while naively adding per-module sizes double-counts them; also beware `AdamW` applying weight decay twice or to frozen embeddings if misgrouped.

**Learn more:** [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) · [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/) · [RoPE (EleutherAI)](https://blog.eleuther.ai/rotary-embeddings/) · [Attention? Attention! (Lil'Log)](https://lilianweng.github.io/posts/2018-06-24-attention/) · [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) · [HuggingFace MoE](https://huggingface.co/blog/moe) · [HuggingFace Chat Templates](https://huggingface.co/docs/transformers/chat_templating)
