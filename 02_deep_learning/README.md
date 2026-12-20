# Deep Learning Foundations (`02_deep_learning/`)

> Scope: MLPs, activations, backprop, optimizers (SGD/Adam/AdamW/Muon), normalization & regularization, training dynamics, and recurrent sequence models — with PyTorch training-loop and numerical gotchas. · **Prereqs:** [00_math/README.md](../00_math/README.md) · [01_classic_ml/README.md](../01_classic_ml/README.md) · **Style Guide:** [STYLE.md](../STYLE.md) · **Source:** HG Part I + broader DL

## How These Topics Connect

```mermaid
flowchart LR
    MATH["00_math/<br/>Autodiff, LA, Prob, Info"]
    NN["nn_basics.md<br/>MLP, Activations, Backprop"]
    OPT["optimizers.md<br/>SGD, AdamW, Muon, AMP"]
    NORM["regularization_norm.md<br/>Dropout, BN, LN, RMSNorm"]
    DYN["training_dynamics.md<br/>Init, Residuals, Grokking"]
    RNN["rnn_lstm.md<br/>RNN, LSTM, GRU, Seq2Seq"]
    TRANS["03_transformers/<br/>Attention, Blocks, MoE"]

    MATH -->|"Chain rule & losses"| NN
    NN -->|"Gradients"| OPT
    NN -->|"Hidden activations"| NORM
    NN -->|"Depth & variance"| DYN
    NORM -->|"Stabilizes"| DYN
    OPT -->|"Step & schedule"| DYN
    DYN -->|"Vanishing grads"| RNN
    NORM -->|"LayerNorm / RMSNorm"| TRANS
    OPT -->|"AdamW / Muon / Clip"| TRANS
    RNN -->|"Bahdanau attention"| TRANS
```

## Module Index & Locked Anchors

### [nn_basics.md](nn_basics.md)
[Perceptron and MLP](nn_basics.md#perceptron-and-mlp) · [Activation Functions](nn_basics.md#activation-functions) · [Backpropagation in Neural Nets](nn_basics.md#backpropagation-in-neural-nets) · [Loss Functions in Deep Learning](nn_basics.md#loss-functions-in-deep-learning) · [Universal Approximation and Depth](nn_basics.md#universal-approximation-and-depth) · [Weight Tying and Parameter Sharing](nn_basics.md#weight-tying-and-parameter-sharing)

### [optimizers.md](optimizers.md)
[SGD and Momentum](optimizers.md#sgd-and-momentum) · [AdaGrad and RMSProp](optimizers.md#adagrad-and-rmsprop) · [Adam](optimizers.md#adam) · [AdamW and Decoupled Weight Decay](optimizers.md#adamw-and-decoupled-weight-decay) · [Muon](optimizers.md#muon) · [Learning Rate Warmup and Schedules](optimizers.md#learning-rate-warmup-and-schedules) · [Gradient Clipping and Mixed Precision](optimizers.md#gradient-clipping-and-mixed-precision)

### [regularization_norm.md](regularization_norm.md)
[Dropout and DropPath](regularization_norm.md#dropout-and-droppath) · [Batch Normalization](regularization_norm.md#batch-normalization) · [Layer Normalization](regularization_norm.md#layer-normalization) · [RMSNorm](regularization_norm.md#rmsnorm) · [GroupNorm, InstanceNorm, and Weight Norm](regularization_norm.md#groupnorm-instancenorm-and-weight-norm) · [Label Smoothing and Mixup](regularization_norm.md#label-smoothing-and-mixup) · [Data Augmentation and Early Stopping](regularization_norm.md#data-augmentation-and-early-stopping)

### [training_dynamics.md](training_dynamics.md)
[Xavier and He Initialization](training_dynamics.md#xavier-and-he-initialization) · [Vanishing and Exploding Gradients](training_dynamics.md#vanishing-and-exploding-gradients) · [Residual Connections and Highway Paths](training_dynamics.md#residual-connections-and-highway-paths) · [Batch Size, LR Scaling, and Gradient Accumulation](training_dynamics.md#batch-size-lr-scaling-and-gradient-accumulation) · [Double Descent and Interpolation](training_dynamics.md#double-descent-and-interpolation) · [Grokking and Loss Landscape Geometry](training_dynamics.md#grokking-and-loss-landscape-geometry)

### [rnn_lstm.md](rnn_lstm.md)
[Vanilla RNN and BPTT](rnn_lstm.md#vanilla-rnn-and-bptt) · [LSTM](rnn_lstm.md#lstm) · [GRU](rnn_lstm.md#gru) · [Bidirectional and Multi-Layer RNNs](rnn_lstm.md#bidirectional-and-multi-layer-rnns) · [Seq2Seq and Teacher Forcing](rnn_lstm.md#seq2seq-and-teacher-forcing) · [Bahdanau and Luong Attention](rnn_lstm.md#bahdanau-and-luong-attention)

---

## Cross-Cutting Deep Learning & PyTorch Training Gotchas

- **Forgetting `optimizer.zero_grad()`:** PyTorch **accumulates** gradients into `.grad` by default; omitting `zero_grad(set_to_none=True)` sums gradients across steps until loss oscillates or explodes.
- **Forgetting `model.train()` / `model.eval()`:** Leaving `model.eval()` off during validation keeps `Dropout` active and mutates `BatchNorm` running stats; leaving `model.train()` off after validation silently disables dropout and freezes BN during continued training!
- **`torch.no_grad()` ≠ `model.eval()`:** `no_grad()` disables autograd graph building (saving memory/compute) only; it does **not** disable Dropout or switch BatchNorm to running stats. You almost always need **both** during evaluation.
- **AMP `GradScaler` unscale-before-clip:** Clipping gradients with `clip_grad_norm_` *before* calling `scaler.unscale_(optimizer)` clips **scaled** gradients (e.g., $65536\times$ larger!), freezing updates silently. Always `unscale_` first, then clip, then `scaler.step(opt)` and `scaler.update()`.
- **Weight decay on biases, embeddings, and norms:** Passing `model.parameters()` straight to `AdamW` decays biases, `LayerNorm`/`RMSNorm` $g$ scale weights (pulling scale toward `0`!), and sometimes embeddings. Group 2D+ weight matrices separately with `weight_decay > 0` and 1D/bias/norm params with `weight_decay = 0.0`.
- **Gradient accumulation loss-scaling & BatchNorm mismatch:** Averaging `loss / accum_steps` is exact for mean loss only when every microbatch has the **same number of valid tokens** (otherwise sum and divide by global valid tokens!). Note `BatchNorm` stats still depend on microbatch size, not effective batch size.
- **Silent `batch_first=False` default in RNNs/MHA:** `nn.RNN`, `nn.LSTM`, `nn.GRU`, and `nn.MultiheadAttention` default to `[T, B, d]` rather than `[B, T, d]`; passing `[B, T, d]` with no `batch_first=True` runs without error when `B` and `T` are both accepted, scrambling batch and time axes!
- **In-place ops & detached graph traps:** Ops like `x += y` or `relu_(x)` on tensors needed for backward raise `RuntimeError` (or silently corrupt gradients in older versions); wrapping targets in `.detach()` stops gradients from leaking into EMA/teacher networks, while forgetting `.detach()` on cached hidden states in truncated BPTT backprops through the entire epoch and OOMs.
- **FP16 vs BF16 mixed precision:** FP16 requires `GradScaler` (overflows above `65504`, underflows tiny grads to `0`); BF16 shares FP32's exponent range (rarely needs `GradScaler`) yet loses mantissa precision — always keep **FP32 master weights** and Adam moments (`m`, `v`) so tiny `lr * g` updates don't round away to zero.

**Learn more:** [CS231n Neural Networks 1](https://cs231n.github.io/neural-networks-1/) · [CS231n Neural Networks 2](https://cs231n.github.io/neural-networks-2/) · [PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html) · [Muon](https://kellerjordan.github.io/posts/muon/) · [Understanding LSTMs](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) · [Numerical Stability & Init (d2l)](https://d2l.ai/chapter_multilayer-perceptrons/numerical-stability-and-init.html)
