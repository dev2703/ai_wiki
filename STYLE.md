# Wiki Style Guide
> Scope: card template, authoring rules, GitHub Markdown/LaTeX traps, notation collisions, numerical footguns, canonical homes and the planned file manifest · **Related:** [README.md](README.md)

**Contents:** [Card Template & Rules](#card-template--rules) · [GitHub Markdown + MathJax Traps](#github-markdown--mathjax-traps) · [Notation & Convention Collisions](#notation--convention-collisions) · [Numerical & Implementation Footguns](#numerical--implementation-footguns) · [Wiki Authoring & Multi-Agent Pitfalls](#wiki-authoring--multi-agent-pitfalls) · [Canonical-Home Anti-Duplication Table](#canonical-home-anti-duplication-table) · [Planned Filename Manifest](#planned-filename-manifest) · [Linting](#linting)

---

## Card Template & Rules

Every concept is one `### ` card. Copy this template exactly:

````markdown
### <Canonical Short Name>
**What:** <1–3 crisp sentences, ≤65 words; intuitive + precise, no essay fluff>
**Why/When:** <1–2 sentences on where this shows up in AI/ML>
**Key eq:** <1–3 lines of clean GitHub-safe LaTeX formulas/identities>
**Example:**
```<text|python>
<≤12 lines, concrete worked numbers, tensor shapes, or verified minimal code>
```
**Gotchas & Edge Cases:**
- **<Trap name>:** <Concrete gotcha, edge case, numerical pitfall, degenerate case, or ML footgun>
- *(4–8+ high-signal bullets per concept — include every important trap, exception, sign/base/shape quirk!)*
**See:** [Internal Concept](file.md#anchor) · **Learn more:** [Source Name](https://verified-url)
````

File header (2 lines max, then straight into the first card):

```markdown
# <Subtopic Title>
> Scope: <1-line scope> · **Related:** [links to sibling files] · **Source:** HG Appendix A + broader math
```

**Rules**

- **Blank line between fields when writing real cards:** in repository `.md` files a single newline renders as a space. Consecutive `**What:**` / `**Why/When:**` / `**Key eq:**` lines therefore merge into one paragraph, and a `**See:**` line placed directly under the last gotcha becomes part of that bullet. Separate every field with a blank line, and always leave a blank line before `**See:**`. The template above shows field order, not line spacing.
- **No academic citation lines.** A card never carries a `Ref`-style bibliography field. Attribution goes into a `**Learn more:**` link or nowhere.
- **No narrative between cards.** After the header, the file is only cards. No intro paragraphs, transitions or summaries. Optional `---` rules and `## ` group dividers are fine.
- **What:** 1–3 sentences, ≤65 words. The linter counts each inline `$...$` expression as one word. Lead with intuition, then the precise statement.
- **Why/When:** 1–2 sentences naming the concrete places the concept shows up (models, losses, systems).
- **Key eq:** 1–3 lines, GitHub-safe LaTeX (see the traps below). Write identities rather than derivations.
- **Example:** exactly one fenced block of ≤12 lines with concrete numbers, tensor shapes or runnable code. **Run every number through Python before committing.** Do not restate the definition with symbols.
- **Gotchas & Edge Cases:** at least 3 bullets, aim for 5–8+, **no upper length cap**. Each bullet starts with a bold trap name and states the concrete failure plus the fix. Cover degenerate inputs, sign/base/shape conventions, dtype/precision, library defaults, and the ways the concept gets misused in ML practice.
- **See / Learn more:** dense internal links to built files only (relative path + exact GitHub slug). External links must pass `python3 scripts/lint_wiki.py --check-urls`. Prefer official docs, original project pages, Distill, Lil'Log, and stable university course notes.
- **Unbuilt directories** (any future `XX_future/` directory) are referenced as inline code, e.g. `XX_future/topic.md`, never as Markdown links, until the file exists.
- **Banned filler** (linted, case-insensitive): `In this section`, `It is important to note`, `Essentially`, `Let's explore`. Cut the phrase; the sentence almost always survives without it.
- **Canonical names:** card headings are short, stable, Title Case nouns without math, code or emoji. Anchors are derived from them, so renaming a heading breaks inbound links.

---

## GitHub Markdown + MathJax Traps

GitHub renders math with MathJax **after** the Markdown parser runs. Markdown therefore gets the first pass at every backslash, underscore, asterisk and pipe inside your math.

### Inline and Block Delimiters

- **No inner padding:** `$x^2$` renders; `$ x^2$` and `$x^2 $` print literal dollars. The opening `$` must be followed by a non-space and the closing `$` preceded by a non-space. The linter flags padded spans.
- **Currency triggers math:** `costs $5 and $10` becomes math between the two dollars. Write `\$5` or put the amount in inline code. Two prices on one line is the classic way to break a sentence.
- **Backtick-delimited inline math:** ``$`a_1 * b_1`$`` is GitHub's escape hatch when the content contains Markdown-hostile characters. Use it sparingly, because other renderers ignore it.
- **Block math needs its own lines:** put `$$` on a line by itself with a blank line before and after. Glued to a paragraph it may render inline or not at all. The fenced ` ```math ` block is the most robust alternative.
- **Soft line breaks:** a single newline inside a paragraph renders as a space, so stacked `**Field:**` lines merge into one line. Use a blank line between fields; a trailing backslash or two trailing spaces force a `<br>` but are fragile.
- **Unbalanced dollars poison the rest of the paragraph:** one stray `$` swallows text up to the next `$`, possibly lines later. The linter checks `$` parity per line after removing `\$` and inline code.
- **Math inside headings:** it renders, but the anchor slug keeps only letters, digits, `-` and `_` from the source text. Keep math out of `#` headings.

### Characters Markdown Eats

- **Underscores:** `$a_i + b_j$` is usually safe on GitHub today. Several underscores plus `*` on one line can still be read as emphasis by other renderers (VS Code preview, static-site generators, Obsidian). Prefer `\ast` over `*` inside math and keep subscripts compact.
- **Asterisks:** `$x^*$` next to another `*` on the same line can open italics. Use `x^{\ast}` in prose-heavy lines.
- **Escaped braces:** Markdown treats `\{` as an escaped `{` and may strip the backslash before MathJax sees it, so set braces vanish. Use `\lbrace ... \rbrace`, or `\\{` if you must.
- **Double backslash:** `\\` becomes `\` after Markdown, which kills line breaks inside `aligned`. Use a fenced ` ```math ` block for multi-line environments.
- **Angle brackets:** `$a<b$` is fine, but `<b` followed by letters can be read as an HTML tag. Use `\lt` and `\gt` when a letter follows.
- **Spacing macros (`\,`, `\;`, `\:`, `\!`):** Markdown treats these as backslash escapes of ASCII punctuation and strips the backslash before MathJax sees them, so `\,` renders as a literal comma on GitHub (e.g. `min(a,b)\,c` becomes `min(a,b),c`). Use plain spaces, `\ ` (backslash-space), or a fenced ` ```math ` block.
- **Blocked macros:** GitHub refuses `\operatorname`, `\phantom`, `\colorbox`, `\definecolor`, `\mathchoice` and a few others, and prints an error box instead of the formula. Write `\mathrm{rank}` for named operators.
- **Inline code is not math:** nothing between backticks renders as LaTeX, and that is also the safe way to show a literal `$`.

### Pipes in Tables

- **Raw `|` splits the cell:** inside a table row the GFM parser splits on `|` **before** MathJax sees the math, so `$p(x|y)$` or `$|x|$` breaks the column layout.
- **`\|` is consumed by the table parser:** GFM turns `\|` into a literal `|` cell character, so `\|x\|` renders as single bars, not a norm. In tables write `\Vert x \Vert` for norms, `\mid` for conditioning, and `\lvert x \rvert` for absolute values.
- **Prefer the explicit macros everywhere:** `$D_{\mathrm{KL}}(P\Vert Q)$` and `$p(x \mid y)$` are safe in every context. `\|` and `\{` are both Markdown backslash escapes of ASCII punctuation, so whatever happens to one can happen to the other. The linter accepts `\|` and `\mid` and rejects a raw `|` inside math in a table row.
- **Inline code in tables:** a `|` inside backticks still splits the cell in GFM, so write `a \| b` even inside code in table cells.

### Anchor Slugs (GitHub Algorithm)

GitHub's heading ids follow the github-slugger algorithm:

1. Take the rendered heading text: link syntax becomes its text, and backticks and emphasis `*` are dropped. A literal `_` survives.
2. Lowercase it.
3. Delete every character that is not a Unicode letter, mark, number, space, `-` or `_`. That removes `,` `'` `(` `)` `:` `/` `.` `&` `?` `!` `+` `$` and emoji.
4. Replace **each** space with `-`. Hyphens are **not** collapsed, and leading or trailing hyphens are **not** trimmed.
5. Duplicates get suffixes in document order: first `example`, then `example-1`, `example-2`, …

| Heading | Slug |
| --- | --- |
| `Card Template & Rules` | `card-template--rules` (the `&` is deleted, leaving two spaces, so two hyphens) |
| `Rank, Span, and Null Space` | `rank-span-and-null-space` |
| `Gotchas & Edge Cases` | `gotchas--edge-cases` |
| `` `torch.var` vs `np.var` `` | `torchvar-vs-npvar` (dots dropped) |
| `Jensen's Inequality` | `jensens-inequality` (apostrophe dropped; hence the locked name `Jensens Inequality ...`) |
| `C++ / CUDA Notes` | `c--cuda-notes` |
| second `Example` heading | `example-1` |

- **Duplicate collisions:** a literal heading `Example-1` collides with the auto-suffixed second `Example`. Never end canonical names in `-<digit>`.
- **Case:** links must use the lowercase slug. A link to `#Bayes-Theorem` may jump in a browser via GitHub's JS fallback but fails the linter and most other renderers.
- **`user-content-` prefix:** the real HTML id is `user-content-<slug>`. Always link with the bare `#<slug>`.
- **Renames break links:** a heading rename silently orphans every inbound `#anchor`. Run the linter across the whole repo, not just the edited file.

---

## Notation & Convention Collisions

The same symbol means different things across subfields. Every card **names the meaning locally** the first time it uses an overloaded symbol.

| Symbol / convention | Meanings that collide | Rule for this wiki |
| --- | --- | --- |
| $\beta$ | Adam moments $\beta_1=0.9$, $\beta_2=0.999$ · DPO/RLHF KL strength ($\beta\approx 0.1$) · $\beta$-VAE KL weight ($\beta>1$) · SGD/heavy-ball momentum · diffusion noise schedule $\beta_t$ | Always subscript or qualify: $\beta_{\mathrm{KL}}$, $\beta_t$, "Adam $\beta_2$" |
| $\lambda$ | L2 / weight-decay coefficient · GAE and TD($\lambda$) mixing · eigenvalue · Lagrange multiplier · Poisson rate | Eigenvalues $\lambda_i$; decay "wd"; GAE $\lambda_{\mathrm{GAE}}$ |
| $\alpha$ | Learning rate · LoRA scale (update multiplied by $\alpha/r$) · SAC entropy temperature · label/Laplace smoothing · Dirichlet concentration · significance level | Learning rate is $\eta$; state LoRA $\alpha$ together with $r$ |
| $\gamma$ | RL discount · BatchNorm/LayerNorm scale (PyTorch calls it `weight`) · RBF kernel width $e^{-\gamma\Vert x-x'\Vert^2}$ · focal-loss focusing | $\gamma$ is the discount; norm scale is $g$ or "weight" |
| $\epsilon$ | PPO clip range (0.2) · Adam stability constant (`1e-8`) · $\epsilon$-greedy rate · differential-privacy budget $(\epsilon,\delta)$ · diffusion noise $\epsilon_\theta$ · norm-layer `eps` | Qualify: $\epsilon_{\mathrm{clip}}$, `eps`, $\epsilon_\theta$ |
| $T$, $\tau$ | Sequence length · softmax/distillation temperature · horizon · transpose $^\top$ · trajectory $\tau$ · Polyak target-update rate $\tau=0.005$ · Kendall's $\tau$ | Transpose is $^\top$; temperature $T$; trajectory $\tau$; Polyak rate $\tau_{\mathrm{tgt}}$ |
| $\log$ base | Natural log (nats; `torch.log`, `np.log`, `math.log`) · base 2 (bits; `log2`) · base 10 (decibels, orders of magnitude) | $\log$ means $\ln$ unless stated; 1 nat $=1/\ln 2\approx 1.4427$ bits |
| Derivative layout | Numerator layout: $\partial y/\partial x$ for $y\in\mathbb{R}^m$, $x\in\mathbb{R}^n$ has shape `[m, n]` · denominator layout: shape `[n, m]` (gradient as a column) | Jacobians are numerator layout `[m, n]`, which is what `torch.autograd.functional.jacobian` returns; the gradient of a scalar has the shape of $x$ |
| Vector orientation | Math papers use columns ($Wx$, $W\in\mathbb{R}^{\mathrm{out}\times\mathrm{in}}$) · code uses rows (`x @ W`); `nn.Linear` stores `W` as `[out, in]` and computes `x @ W.T + b` | State shapes explicitly in every Example |
| Variance divisor | Sample, $N-1$ (Bessel): `torch.var` / `torch.std` default `correction=1`, pandas `ddof=1` · population, $N$: `np.var` / `np.std` default `ddof=0`, `nn.LayerNorm`, BatchNorm normalization | `[1,2,3,4]`: torch gives 1.6667, NumPy gives 1.25; always pass the divisor explicitly |
| KL direction | Forward $D_{\mathrm{KL}}(P\Vert Q)$, data $P$: mass-covering, mean-seeking (MLE) · reverse $D_{\mathrm{KL}}(Q\Vert P)$: mode-seeking (variational inference, RLHF KL penalty) | Always write both arguments; `F.kl_div(input, target)` computes $D_{\mathrm{KL}}(\text{target}\Vert\text{input})$ with `input` as **log**-probs |
| Cross-entropy vs NLL | `nn.CrossEntropyLoss` = `log_softmax` + `NLLLoss` on **raw logits** · `NLLLoss` expects log-probs · `BCEWithLogitsLoss` expects logits, `BCELoss` expects probabilities | Never softmax before `CrossEntropyLoss`; the class dimension is dim 1 (`[B, C]` or `[B, C, T]`) |
| `backward()` semantics | `.grad` **accumulates** across `backward()` calls · frameworks like JAX return fresh gradients | Clear with `zero_grad()` per step unless you are deliberately accumulating |
| Attention scale | $1/\sqrt{d_k}$ (standard) · $1/d_k$ (muP-style attention) · no scale (some linear attention) | State the scale; $1/\sqrt{d_k}$ unless a card says otherwise |
| Normalization `eps` | LayerNorm/RMSNorm: $\epsilon$ **inside** the root, $(x-\mu)/\sqrt{\sigma^2+\epsilon}$ · Adam and GRPO advantages: **outside**, $\hat m/(\sqrt{\hat v}+\epsilon)$, $(r-\mu)/(\sigma+\epsilon)$ · GRPO group std: implementations differ in $N$ vs $N-1$ | Write $\epsilon$ placement and divisor explicitly in Key eq |
| $\theta$, $\phi$, $\psi$ | Policy/model params · value-net, critic or encoder params · reference policy $\pi_{\mathrm{ref}}$ vs old policy $\pi_{\theta_{\mathrm{old}}}$ | $\pi_{\theta_{\mathrm{old}}}$ (PPO ratio) and $\pi_{\mathrm{ref}}$ (KL anchor) are different models |
| $\sigma$ | Standard deviation · sigmoid · singular value · noise scale in diffusion | Sigmoid is $\sigma(\cdot)$ with an argument; singular values $\sigma_i$ |
| $Q$ | Q-function · attention queries · approximate distribution in KL/VI | Queries $Q$ live only in attention cards |

---

## Numerical & Implementation Footguns

### Floating-Point Formats

| Format | Exp / mantissa bits | Max finite | Min normal | Machine eps | Integers exact up to |
| --- | --- | --- | --- | --- | --- |
| FP32 | 8 / 23 | $3.40\times10^{38}$ | $1.18\times10^{-38}$ | $2^{-23}\approx1.19\times10^{-7}$ | $2^{24}=16{,}777{,}216$ |
| FP16 | 5 / 10 | $65504$ | $6.10\times10^{-5}$ | $2^{-10}\approx9.77\times10^{-4}$ | $2048$ |
| BF16 | 8 / 7 | $3.39\times10^{38}$ | $1.18\times10^{-38}$ | $2^{-7}=0.0078125$ | $256$ |
| FP8 E4M3 (`float8_e4m3fn`) | 4 / 3 | $448$ (no inf) | $2^{-6}$ | $2^{-3}$ | $16$ |
| FP8 E5M2 | 5 / 2 | $57344$ | $2^{-14}$ | $2^{-2}$ | $8$ |

- **FP16 overflow:** any activation, logit or gradient above 65504 becomes `inf` (`torch.tensor(70000.).half()` gives `inf`). Small gradients underflow below the subnormal floor $\approx5.96\times10^{-8}$. Fix: `torch.amp.GradScaler`, or switch to BF16.
- **BF16 is wide but coarse:** it has the FP32 range, so no scaler is needed, but only about 3 significant decimal digits. In BF16, `256 + 1 == 256`, and in FP16 `2048 + 1 == 2048`. Long sums such as loss accumulation, softmax denominators and optimizer states must use FP32 accumulators.
- **Master weights:** an update of `lr * grad`, for example `1e-3 * 1e-4`, added to a BF16 weight of magnitude 1 is below half an ulp and is silently lost. Keep FP32 master weights and optimizer moments.
- **FP8 needs scaling:** FP8 training and inference keep per-tensor or per-block scale factors. Without them most values flush to zero or saturate at 448.
- **Subnormals are slow or flushed:** many GPU kernels flush subnormals to zero (FTZ), so tiny probabilities become exactly 0 and the next `log` gives `-inf`.
- **Large-magnitude precision loss:** at 1e8, float32 spacing is 8, so `np.float32(1e8) + 1 - 1e8 == 0`. Never accumulate step counters, token counts or timestamps in low precision.

### Catastrophic Cancellation

- **Difference of close roots:** `sqrt(x+eps) - sqrt(x)` loses every digit for large `x`. Rewrite as `eps / (sqrt(x+eps) + sqrt(x))`.
- **Naive variance:** `E[X^2] - E[X]^2` in float32 on `[10000.1, 10000.2, 10000.3]` returns **-8.0**, a negative variance. The true value is 0.00668. Use two-pass `mean((x - mean)**2)`, Welford's online update, or `np.var`.
- **Small angles:** `1 - cos(1e-8)` is `0.0` in float64, while the true value is 5e-17. Use `2 * sin(theta/2)**2`. This bites cosine distance between near-identical embeddings.
- **`log1p` / `expm1`:** `log(1 + 1e-8)` keeps only ~8 correct digits. `math.log1p`, `torch.log1p`, `np.expm1` and `torch.expm1` are exact near 0. They matter in PPO log-ratios, KL estimators and Box-Cox style transforms.
- **Log-ratio before exponentiating:** compute `exp(logp_new - logp_old)` rather than `p_new / p_old`, which turns two underflowed probabilities into `0/0 = NaN`.

### `log(0)`, `inf` and `NaN` Propagation

- **`log(0) = -inf`, and `0 * log(0)` is `0 * -inf = NaN`:** entropy and KL of one-hot or sparse distributions produce NaN. Use `torch.xlogy(p, p)`, `torch.special.entr`, or `scipy.special.xlogy`, which define $0\log 0=0$.
- **`NaN` is contagious:** a single NaN poisons sums, means and every downstream gradient. `NaN == NaN` is `False`, so test with `torch.isnan` / `np.isnan`. `max` and `argmax` behave differently with NaN across libraries.
- **`torch.where` does not stop NaN gradients:** `torch.where(x > 0, torch.log(x), 0)` still back-propagates `NaN` through the unselected branch (verified: the grad is `[nan, 1.]` for `x = [0., 1.]`). Clamp or mask the **input** first: `torch.log(x.clamp_min(1e-12))`.
- **`inf - inf`, `0 * inf` and `inf / inf` are all NaN:** masked attention with every position masked gives `softmax([-inf, -inf]) = NaN`. Guarantee at least one unmasked key per row, or use a large finite negative value of the right dtype (`torch.finfo(dtype).min`).
- **Detect early:** `torch.autograd.set_detect_anomaly(True)` for debugging only, because it is slow. Log `grad_norm` every step: a NaN norm is the first symptom.

### Softmax, Sigmoid and Log-Sum-Exp

- **Overflow without max-shift:** in float32 `exp(89) = inf`, so a hand-written softmax over `[1000, 1001]` gives `NaN`. Subtract the max: $\mathrm{softmax}(z)=\mathrm{softmax}(z-\max z)$. `torch.softmax` and `torch.logsumexp` already do this; hand-rolled code usually does not.
- **Use fused log-space ops:** `log(softmax(z))` underflows to `-inf`, while `log_softmax(z)` stays finite. $\log\sum_i e^{z_i}=m+\log\sum_i e^{z_i-m}$ with $m=\max_i z_i$.
- **Sigmoid saturation:** `torch.log(torch.sigmoid(-200.))` is `-inf`, while `F.logsigmoid(-200.)` returns `-200`. Use `logsigmoid`, `softplus` ($\log(1+e^x)$) and `BCEWithLogitsLoss`, never `BCELoss(sigmoid(x))`.
- **Temperature edge cases:** $T\to0$ approaches argmax and divides by zero at $T=0$, so special-case greedy decoding. Large $T$ flattens toward uniform. Low-precision logits divided by a small $T$ overflow first.

### Linear Algebra

- **Never `inv(A) @ b`:** it is slower, less accurate and breaks on near-singular `A`. Use `np.linalg.solve` / `torch.linalg.solve`, `lstsq` for non-square systems, and Cholesky (`cho_solve`) for SPD matrices.
- **Condition number:** you lose about $\log_{10}\kappa(A)$ significant digits. `[[1, 1], [1, 1+1e-10]]` has $\kappa\approx4\times10^{10}$, which leaves about 5 of the 16 float64 digits and **nothing** in float32. Regularize with ridge or jitter, $A+\lambda I$.
- **Symmetric routines:** use `eigh` rather than `eig` for symmetric or Hermitian matrices. It is faster, returns real sorted eigenvalues, and avoids spurious complex parts.
- **Sign and order ambiguity:** eigenvectors and singular vectors are defined only up to sign (and a rotation within repeated eigenvalues). Never compare them across runs or libraries element-wise.
- **Determinants overflow:** use `slogdet` for log-likelihoods of Gaussians and normalizing flows.

### Shapes, Broadcasting and Dtypes

- **Silent `[N]` vs `[N, 1]` broadcast:** `torch.zeros(3) - torch.zeros(3, 1)` has shape `[3, 3]`, not `[3]`. A loss built this way is wrong but finite. Assert shapes in examples, and `squeeze` / `unsqueeze` deliberately.
- **Reductions over the wrong dim:** `softmax(dim=0)` over the batch instead of `dim=-1` over classes trains, just badly. Always pass `dim=` and `keepdim=`.
- **`view` vs `reshape`:** `view` fails on non-contiguous tensors, for example after `transpose`. `reshape` may silently copy. Neither permutes axes; use `permute` for that.
- **Dtype promotion:** NumPy defaults to float64 and PyTorch to float32. `torch.tensor(np_array)` and `torch.from_numpy` keep float64, which later collides with float32 weights or silently doubles memory.
- **Integer division:** `torch.tensor([1, 2]) / 2` is float `[0.5, 1.0]`, while `//` floors toward negative infinity (`-7 // 2 == -4`). `torch.mean` on an integer tensor raises an error. Labels must be `int64` (`long`) for `CrossEntropyLoss`.
- **Python float defaults:** Python floats are float64. Accumulating a GPU float32 loss with `total += loss` keeps the graph alive and leaks memory; use `loss.item()` or `loss.detach()`.

### Autograd and Training Mode

- **In-place ops:** `x += y`, `relu_()` and slice assignment on tensors that autograd saved raise "modified by an inplace operation", or silently corrupt grads in custom code. In-place modification of a leaf that requires grad is an error.
- **`.detach()` vs `torch.no_grad()` vs `torch.inference_mode()`:** `detach()` cuts one tensor out of the graph and shares storage, so later in-place edits affect both. `no_grad()` disables graph building in a block. `inference_mode()` is faster still, but its tensors can **never** re-enter autograd later.
- **`train()` vs `eval()`:** Dropout is active in `train()`. PyTorch uses inverted dropout, scaling kept activations by $1/(1-p)$ at train time, so eval is the identity. BatchNorm uses batch statistics and updates running stats in `train()`, and uses the frozen running stats in `eval()`. `eval()` does **not** disable gradients, and `no_grad()` does **not** switch modes; you usually need both.
- **Forgotten `zero_grad()`:** gradients sum across steps. That is intended for gradient accumulation, but then divide the loss by the number of accumulation steps. `zero_grad(set_to_none=True)` is the default since PyTorch 2.0, and code that reads `.grad` must handle `None`.
- **BatchNorm with tiny batches:** batch size 1 in `train()` gives zero variance. Variance is very noisy below ~16 samples per device. Use GroupNorm/LayerNorm or SyncBatchNorm.
- **Frozen params in the optimizer:** setting `requires_grad=False` after building the optimizer still lets weight decay touch them if their `.grad` is not `None`. Build the optimizer from trainable params only.

### Determinism and Seeding

- **Seed everything:** `random.seed`, `np.random.seed`, `torch.manual_seed` (CPU and all CUDA devices), plus DataLoader `worker_init_fn` and `generator` so each worker's augmentations are reproducible.
- **GPU non-determinism:** atomics in scatter/index-add, cuBLAS split-K reductions, cuDNN autotuning and FlashAttention backward reorder floating-point sums, and float addition is not associative. Use `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8` and `torch.backends.cudnn.benchmark = False`, and expect a slowdown.
- **Batch-size dependence:** the same prompt can produce different logits at batch size 1 vs 64, because kernels pick different reduction orders. "Temperature 0" serving is therefore not bit-reproducible unless the kernels are batch-invariant.
- **Cross-hardware drift:** different GPU generations, library versions or TF32 settings (`torch.backends.cuda.matmul.allow_tf32`) change results. Pin versions when comparing runs.

---

## Wiki Authoring & Multi-Agent Pitfalls

- **Essay creep:** cards grow paragraphs. Cut until `What` is ≤65 words. If you need more, the concept is two cards or belongs in another file.
- **Tautological examples:** "softmax of z gives the softmax probabilities" teaches nothing. Show `z = [2, 1, 0]` going to `[0.665, 0.245, 0.090]`.
- **Hallucinated arithmetic:** every number in an Example or Gotcha must be computed in Python before commit. Round consistently: the prose must say exactly what the code prints, at the same precision.
- **Silent rounding mismatches:** prose saying `0.67` while the code prints `0.665` reads as an error. Copy printed values or state the rounding.
- **Duplicate canonical cards:** before writing a card, check the [Canonical-Home Anti-Duplication Table](#canonical-home-anti-duplication-table). A non-home file gets a one-line pointer in **See**, not a second full card.
- **Dead external URLs:** many sites return 403 to scripts, move docs, or go behind logins. Run `--check-urls`, prefer stable official docs, and never cite a URL you have not fetched.
- **Links to unbuilt directories:** a Markdown link to `XX_future/topic.md` before it exists is a 404. Use inline code until the file lands, then convert all mentions in one pass.
- **Anchor mismatches between parallel writers:** agent A links `#kl-divergence` while agent B titles the card `KL-Divergence (Relative Entropy)`. Locked H3 names in the manifest below are the contract; do not rename them without updating every inbound link.
- **Git staging races:** `git add -A` or `git commit -a` sweeps up other agents' work in progress. Stage explicit paths only (`git add 00_math/linear_algebra.md`), and review `git diff --cached` before committing.
- **Concurrent edits to shared files:** README.md, STYLE.md and index files are edited by one owner at a time. Others propose changes rather than overwrite them.
- **Stale frontier claims:** "state of the art", "largest" and "latest" rot within months. Put frontier claims only in `17_frontier/`, each with an explicit month and year ("as of 2026-12").
- **Library-default drift:** defaults change between versions (`zero_grad` `set_to_none`, `torch.load` `weights_only`, the `correction=` naming). Name the version when a gotcha depends on a default.
- **Unverified code:** a minimal snippet that does not run is worse than none. Run it, and keep imports inside the 12-line budget.

---

## Canonical-Home Anti-Duplication Table

One full card lives in the **canonical home**. Every other file links there and adds at most a one-line, context-specific note. Unbuilt files are plain text until they exist. `99_cheatsheets/` compiles concise cross-wiki formulas, lookup tables, diagnostics, decision trees, and notation glossaries that link back to the canonical homes below without duplicating full cards.

| Concept | Canonical home | Other files that only link + add context |
| --- | --- | --- |
| Self-attention, MHA, MQA/GQA, MLA | `03_transformers/attention.md` | `05_llm_systems/flashattention.md` (kernels), `05_llm_systems/inference_serving.md` (KV size), `03_transformers/transformer_block.md` |
| Cross-attention | `03_transformers/attention.md` | `14_multimodal_vlm/vlm_architectures.md` (Flamingo gating, visual-token cost) |
| Dynamic resolution, NaViT, 2D RoPE | `12_computer_vision/vision_transformers.md` | `14_multimodal_vlm/vlm_architectures.md` (AnyRes tiling, M-RoPE) |
| Benchmark contamination | `09_evaluation/eval_design.md` | `14_multimodal_vlm/vlm_tasks_eval.md` (multimodal leakage), `17_frontier/reasoning_agents.md` |
| LayerNorm, RMSNorm | `02_deep_learning/regularization_norm.md` | `03_transformers/transformer_block.md` (pre- vs post-norm placement) |
| Adam, AdamW, Muon, LR schedules (warmup, cosine, WSD) | `02_deep_learning/optimizers.md` | `04_llm_training/pretraining_scaling.md`, `05_llm_systems/distributed_training.md` (optimizer-state memory), `17_frontier/architectures_efficiency.md` |
| PPO (clipped surrogate, GAE) | `06_rl/policy_gradients.md` | `07_rl_for_llms/policy_optimization.md` (token-level LLM PPO, GRPO deltas) |
| Diffusion (DDPM/DDIM, score SDEs, CFG) | `11_generative_models/diffusion.md` | `14_multimodal_vlm/vlm_architectures.md` (Transfusion's joint loss), `15_robotics_embodied/policy_architectures.md` (diffusion policy), `16_world_models/video_world_models.md` |
| Score matching foundations, CD | `11_generative_models/flows_ebms.md` | `11_generative_models/diffusion.md` (score SDEs, noise-prediction link) |
| Flow matching / rectified flow | `11_generative_models/flow_matching.md` | `15_robotics_embodied/policy_architectures.md` (few-step action policies), `15_robotics_embodied/vla_models.md` (action experts), `16_world_models/video_world_models.md` |
| Confidence intervals, power, sample size | `09_evaluation/eval_design.md` | `00_math/probability_stats.md` (CLT, Wald vs Wilson), `15_robotics_embodied/embodied_reasoning_eval.md` (robot trials) |
| Behavior cloning | `06_rl/imitation_offline.md` | `15_robotics_embodied/robot_learning.md` (ACT, action chunking) |
| Contrastive learning / InfoNCE | `12_computer_vision/self_supervised.md` | `14_multimodal_vlm/contrastive_vl.md` (CLIP/SigLIP), `00_math/information_theory.md` (MI lower bound) |
| KV cache | `05_llm_systems/inference_serving.md` | `03_transformers/attention.md` (MQA/GQA/MLA savings), `05_llm_systems/speculative_decoding.md`, `17_frontier/architectures_efficiency.md` |
| 4-model RLHF setup (policy, reference, reward, value) | `07_rl_for_llms/rlhf_pipeline.md` | `07_rl_for_llms/rl_training_systems.md` (memory/placement), `07_rl_for_llms/policy_optimization.md` |
| Perplexity | `00_math/information_theory.md` | `09_evaluation/gen_retrieval_metrics.md`, `04_llm_training/pretraining_scaling.md` |
| Knowledge distillation | `04_llm_training/compression.md` | `08_reasoning/reasoning_models.md` (reasoning-trace distillation), `07_rl_for_llms/synthetic_data.md` |
| Best-of-N sampling | `08_reasoning/test_time_scaling.md` | `04_llm_training/decoding.md`, `07_rl_for_llms/reward_models.md` (reward hacking under BoN) |
| Dreamer / RSSM | `16_world_models/latent_world_models.md` | `06_rl/model_based_rl.md` |
| PRM vs ORM | `07_rl_for_llms/reward_models.md` | `08_reasoning/rl_for_reasoning.md`, `08_reasoning/test_time_scaling.md` (PRM-guided search) |
| Bias-variance decomposition | `00_math/probability_stats.md` | `01_classic_ml/ml_fundamentals.md` (CV, capacity, double-descent delta) |
| Ordinary least squares / normal eqs | `00_math/linear_algebra.md` | `01_classic_ml/linear_models.md` (inference, VIF, heteroscedasticity delta) |
| Cross-entropy / log loss | `00_math/information_theory.md` | `01_classic_ml/metrics.md` (clipping `eps`, proper scoring, multiclass delta) |
| PCA / SVD low-rank | `00_math/linear_algebra.md` | `01_classic_ml/dim_reduction.md` (centering, sign flips, whitening, explained var delta) |
| I-JEPA and self-supervised JEPA | `12_computer_vision/self_supervised.md` | `16_world_models/jepa_predictive.md` (world-model JEPA, V-JEPA, action-conditioned planning) |
| MMRV (rank violation) | `15_robotics_embodied/embodied_reasoning_eval.md` | `16_world_models/world_models_for_robotics.md` (synthetic policy evaluation) |
| Motor, transmission, and reflected-inertia physics | `18_physical_foundations/actuators_embedded.md` | `15_robotics_embodied/robotics_basics.md` (joint-space control & safety limits) |
| URDF/SDF/MJCF and inertia tensors | `18_physical_foundations/robot_models_urdf_mjcf.md` | `15_robotics_embodied/sim2real_data.md` (engine soft-contact tuning & digital twins) |
| Newton-Euler, Lagrangian, and complementarity physics | `18_physical_foundations/rigid_body_physics.md` | `15_robotics_embodied/sim2real_data.md` (MuJoCo/PhysX engine approximations) |
| Symplectic and stiff ODE integrators | `18_physical_foundations/rigid_body_physics.md` | `15_robotics_embodied/sim2real_data.md` (contact-step stability) |
| PINNs, neural operators, and differentiable physics | `18_physical_foundations/physics_based_ml.md` | `16_world_models/latent_world_models.md` (learned RL dynamics) |

---

## Planned Filename Manifest

Plain-text paths only. A path becomes a Markdown link the moment its file is committed and passes the linter.

**`00_math/` — ACTIVE NOW.** Files `README.md` (module index) plus four topic files with **locked H3 card names** (anchors derive from these; do not rename):

- `00_math/linear_algebra.md`: `Vectors and Norms` · `Dot Product and Cosine Similarity` · `Matrix Multiplication and Transpose` · `Special Matrices` · `Rank, Span, and Null Space` · `Trace, Determinant, and Invertibility` · `Eigenvalues and Eigendecomposition` · `SVD and Low-Rank Approximation` · `Linear Systems, Least Squares, and Pseudoinverse` · `Orthogonal Projections` · `Tensors, Broadcasting, and Einsum`
- `00_math/calculus_autodiff.md`: `Derivatives and Gradients` · `Directional Derivatives` · `Jacobian and Matrix Calculus` · `Chain Rule and Computation Graphs` · `Forward vs Reverse-Mode Autodiff` · `Hessian, Curvature, and Saddle Points` · `Convexity and Global Optima` · `Taylor Expansion and Lipschitz Smoothness` · `Lagrange Multipliers and KKT` · `Log-Space Arithmetic and Log-Sum-Exp` · `Log-Derivative Trick`
- `00_math/probability_stats.md`: `PMF, PDF, and CDF` · `Conditional Probability and Independence` · `Bayes Theorem` · `Expectation, Variance, and Covariance` · `Core ML Distributions` · `Softmax and Temperature` · `MLE and MAP` · `Monte Carlo and Importance Sampling` · `LLN, CLT, and Confidence Intervals` · `Jensens Inequality and Concentration Bounds` · `Bias-Variance Tradeoff`
- `00_math/information_theory.md`: `Surprisal and Bits vs Nats` · `Shannon Entropy` · `Differential Entropy` · `Cross-Entropy` · `KL Divergence` · `JS Divergence, TV, and Wasserstein` · `Joint and Conditional Entropy` · `Mutual Information and PMI` · `Data Processing and Pinskers Inequalities` · `Perplexity` · `Fisher Information`

Resulting slugs, for example: `rank-span-and-null-space`, `forward-vs-reverse-mode-autodiff`, `pmf-pdf-and-cdf`, `js-divergence-tv-and-wasserstein`, `data-processing-and-pinskers-inequalities`.

**`01_classic_ml/` — ACTIVE NOW.** Files `README.md` (module index) plus eight topic files with **locked H3 card names** (anchors derive from these; do not rename):

- `01_classic_ml/ml_fundamentals.md`: `Bias-Variance and Model Complexity` · `Overfitting, Underfitting, and Capacity` · `Train, Validation, and Test Splits` · `Cross-Validation Strategies` · `Regularization and L1 vs L2` · `Data Leakage` · `Feature Scaling and Encoding` · `Class Imbalance`
- `01_classic_ml/metrics.md`: `Confusion Matrix and Accuracy` · `Precision, Recall, and F1` · `ROC-AUC` · `PR-AUC and Average Precision` · `Calibration, Brier Score, and ECE` · `Log Loss and Multi-Class Scoring` · `Regression Metrics` · `Threshold Selection and Cost Matrices`
- `01_classic_ml/linear_models.md`: `Ordinary Least Squares` · `Ridge Regression` · `Lasso and Elastic Net` · `Logistic Regression` · `Softmax Regression` · `Generalized Linear Models` · `Robust Regression` · `Polynomial and Basis Expansions`
- `01_classic_ml/trees_ensembles.md`: `Decision Trees and CART` · `Split Criteria and Impurity` · `Bagging and Out-of-Bag Error` · `Random Forest and Extra-Trees` · `AdaBoost` · `Gradient Boosting` · `XGBoost, LightGBM, and CatBoost` · `Feature Importance and SHAP`
- `01_classic_ml/svm_kernels.md`: `Hard-Margin SVM` · `Soft-Margin SVM and Hinge Loss` · `Dual Formulation and Support Vectors` · `The Kernel Trick and Mercer Condition` · `Common Kernels and RBF` · `Support Vector Regression and Kernel Ridge`
- `01_classic_ml/instance_bayes.md`: `k-Nearest Neighbors` · `Distance Metrics` · `Curse of Dimensionality` · `Naive Bayes` · `Generative vs Discriminative Classifiers` · `Kernel Density Estimation`
- `01_classic_ml/clustering_mixtures.md`: `k-Means and Initialization` · `Gaussian Mixture Models and EM` · `Hierarchical Clustering` · `DBSCAN and HDBSCAN` · `Spectral Clustering` · `Clustering Evaluation Metrics`
- `01_classic_ml/dim_reduction.md`: `PCA` · `Kernel PCA and Incremental SVD` · `Linear Discriminant Analysis` · `t-SNE` · `UMAP` · `Random Projections and Johnson-Lindenstrauss`

**`02_deep_learning/` — ACTIVE NOW.** Files `README.md` (module index) plus five topic files with **locked H3 card names**:

- `02_deep_learning/nn_basics.md`: `Perceptron and MLP` · `Activation Functions` · `Backpropagation in Neural Nets` · `Loss Functions in Deep Learning` · `Universal Approximation and Depth` · `Weight Tying and Parameter Sharing`
- `02_deep_learning/optimizers.md`: `SGD and Momentum` · `AdaGrad and RMSProp` · `Adam` · `AdamW and Decoupled Weight Decay` · `Muon` · `Learning Rate Warmup and Schedules` · `Gradient Clipping and Mixed Precision`
- `02_deep_learning/regularization_norm.md`: `Dropout and DropPath` · `Batch Normalization` · `Layer Normalization` · `RMSNorm` · `GroupNorm, InstanceNorm, and Weight Norm` · `Label Smoothing and Mixup` · `Data Augmentation and Early Stopping`
- `02_deep_learning/training_dynamics.md`: `Xavier and He Initialization` · `Vanishing and Exploding Gradients` · `Residual Connections and Highway Paths` · `Batch Size, LR Scaling, and Gradient Accumulation` · `Double Descent and Interpolation` · `Grokking and Loss Landscape Geometry`
- `02_deep_learning/rnn_lstm.md`: `Vanilla RNN and BPTT` · `LSTM` · `GRU` · `Bidirectional and Multi-Layer RNNs` · `Seq2Seq and Teacher Forcing` · `Bahdanau and Luong Attention`

**`03_transformers/` — ACTIVE NOW.** Files `README.md` (module index) plus six topic files with **locked H3 card names**:

- `03_transformers/tokenization.md`: `Subword Tokenization Tradeoffs` · `BPE and Byte-Level BPE` · `WordPiece` · `Unigram and SentencePiece` · `Special Tokens and Chat Templates` · `Tokenization Failure Modes`
- `03_transformers/embeddings_positional.md`: `Token Embeddings and Weight Tying` · `Sinusoidal Positional Encoding` · `Learned Positional Embeddings` · `Rotary Position Embedding` · `ALiBi and Relative Position Biases` · `Context Extension with PI, NTK, and YaRN` · `NoPE and Position Implicitness`
- `03_transformers/attention.md`: `Scaled Dot-Product Attention` · `Causal and Padding Masks` · `Multi-Head Attention` · `MQA and GQA` · `Multi-Head Latent Attention` · `Cross-Attention` · `Attention Sinks and Sliding Window` · `Attention Pathologies`
- `03_transformers/transformer_block.md`: `Encoder-Only, Decoder-Only, and Encoder-Decoder` · `Pre-Norm vs Post-Norm` · `Feed-Forward Networks and SwiGLU` · `Residual Stream and Layer Scaling` · `Parameter and FLOP Accounting` · `Long-Context Architecture Tweaks`
- `03_transformers/prediction_heads.md`: `Language Modeling Head` · `Conditional and Classification Heads` · `Value and Reward Heads` · `Multi-Token Prediction Heads` · `Logit Soft-Capping and z-Loss`
- `03_transformers/moe.md`: `Sparse Mixture of Experts` · `Top-K and Noisy Top-K Routing` · `Load Balancing and Routing Collapse` · `Capacity Factor and Token Dropping` · `Fine-Grained and Shared Experts` · `MoE Training Stability and Router Z-Loss`

**`04_llm_training/` — ACTIVE NOW.** Files `README.md` (module index) plus seven topic files with **locked H3 card names**:

- `04_llm_training/pretraining_scaling.md`: `Next-Token Pretraining and Data Pipelines` · `Neural Scaling Laws and Chinchilla` · `Data Mixing, Curricula, and Annealing` · `Mid-Training and Long-Context Adaptation` · `Pretraining Instabilities and Loss Spikes` · `Hyperparameter Transfer and muP`
- `04_llm_training/sft.md`: `SFT Objective and Completion-Only Masking` · `Data Quality and the LIMA Principle` · `Sequence Packing and Attention Masking` · `Multi-Task SFT Data Mixing` · `Catastrophic Forgetting and Alignment Tax` · `SFT as RL Ceiling and Format Priming`
- `04_llm_training/peft.md`: `LoRA Formulation and Scaling` · `LoRA Rank, Target Modules, and Capacity` · `QLoRA and Quantized Fine-Tuning` · `rsLoRA, LoRA+, DoRA, and AdaLoRA` · `Prefix Tuning, Prompt Tuning, and IA3` · `Adapter Serving and Merging`
- `04_llm_training/prompting.md`: `In-Context Learning and Few-Shot Prompting` · `System Prompts and Instruction Hierarchy` · `Structured Output Prompting` · `Chain-of-Thought and Self-Consistency` · `Prompt Sensitivity and Injection Risks`
- `04_llm_training/decoding.md`: `Greedy Decoding and Beam Search` · `Temperature Scaling and Stochastic Sampling` · `Top-k, Top-p, and Min-p Sampling` · `Repetition Penalties and Contrastive Decoding` · `Constrained and Grammar-Guided Decoding` · `Sampling Diversity and Best-of-N Link`
- `04_llm_training/compression.md`: `Quantization Fundamentals` · `LLM Weight and Activation Quantization` · `Structured and Unstructured Pruning` · `Knowledge Distillation` · `Low-Rank Factorization and SVD Compression` · `Compression Evaluation and Failure Modes`
- `04_llm_training/hallucination_safety.md`: `Hallucination Taxonomy and Causes` · `Model-Level Hallucination Detection` · `LLM Threat Taxonomy` · `Safety Training and Guardrail Layers` · `Helpfulness-Safety Tradeoff and Over-Refusal`

**`05_llm_systems/` — ACTIVE NOW.** Files `README.md` (module index) plus five topic files with **locked H3 card names**:

- `05_llm_systems/gpu_fundamentals.md`: `GPU Architecture and Execution Model` · `GPU Memory Hierarchy and Bandwidth` · `Arithmetic Intensity and Roofline Model` · `Tensor Cores and Low-Precision MMA` · `GPU Interconnects and Topology`
- `05_llm_systems/flashattention.md`: `Standard Attention HBM Bottleneck` · `Tiling and Online Softmax` · `FlashAttention Forward and Recomputation Backward` · `FlashAttention-2, 3, and 4 Evolution` · `FlexAttention, Paged, and Sparse Kernels`
- `05_llm_systems/inference_serving.md`: `KV Cache Mechanics and Memory Sizing` · `Prefill vs Decode Compute Characteristics` · `PagedAttention and Virtual KV Blocks` · `Continuous Batching and Chunked Prefill` · `Prefix Caching and RadixAttention` · `Disaggregated Serving and Latency SLAs`
- `05_llm_systems/speculative_decoding.md`: `Lossless Speculative Decoding and Rejection Sampling` · `Acceptance Rate and Speedup Analysis` · `Draft Models, Medusa, EAGLE, and MTP` · `N-Gram, Prompt Lookup, and Tree Verification` · `Speculative Decoding in Production Serving`
- `05_llm_systems/distributed_training.md`: `Collective Communication Primitives` · `Data Parallelism and DDP` · `ZeRO and FSDP Sharding` · `Tensor Parallelism and Sequence Parallelism` · `Pipeline Parallelism and Bubble Schedules` · `Context, Ring, and Expert Parallelism` · `3D-to-5D Parallelism Composition` · `MFU, Activation Checkpointing, and Fault Tolerance`

**`06_rl/` — ACTIVE NOW.** Files `README.md` (module index) plus six topic files with **locked H3 card names**:

- `06_rl/mdp_foundations.md`: `Markov Decision Processes and Returns` · `Policies, Value Functions, and Advantage` · `Bellman Expectation and Optimality Equations` · `Dynamic Programming and Policy Iteration` · `Monte Carlo Prediction and Control` · `On-Policy vs Off-Policy Learning`
- `06_rl/value_based.md`: `Temporal Difference Learning and Bootstrapping` · `SARSA and Q-Learning` · `Deep Q-Networks and Replay Buffers` · `Double DQN and Overestimation Bias` · `Dueling, Prioritized, and Distributional DQN` · `Deadly Triad and Function Approximation Instability`
- `06_rl/policy_gradients.md`: `Policy Gradient Theorem and REINFORCE` · `Baselines and Variance Reduction` · `Actor-Critic Methods and A2C` · `Generalized Advantage Estimation` · `TRPO and Proximal Policy Optimization` · `Continuous Control with DDPG, TD3, and SAC`
- `06_rl/exploration_rewards.md`: `Exploration vs Exploitation and Multi-Armed Bandits` · `Epsilon-Greedy, UCB, and Thompson Sampling` · `Intrinsic Motivation and Curiosity Bonuses` · `Sparse Rewards and Hindsight Experience Replay` · `Potential-Based Reward Shaping` · `Reward Hacking and Specification Gaming`
- `06_rl/imitation_offline.md`: `Behavior Cloning and Covariate Shift` · `DAgger and Interactive Imitation Learning` · `Inverse Reinforcement Learning and GAIL` · `Offline RL and Distribution Shift` · `Conservative Q-Learning and Implicit Q-Learning` · `Decision Transformer and Return-Conditioned Policies`
- `06_rl/model_based_rl.md`: `Model-Based vs Model-Free Tradeoffs` · `Dyna Architecture and Learned Dynamics Models` · `Compounding Model Error and Short-Horizon Rollouts` · `MPC and Cross-Entropy Method Planning` · `Monte Carlo Tree Search and MuZero` · `Latent Dynamics Planning and World-Model Link`

**`07_rl_for_llms/` — ACTIVE NOW.** Files `README.md` (module index) plus seven topic files with **locked H3 card names**:

- `07_rl_for_llms/rlhf_pipeline.md`: `Text Generation as a Token-Level MDP` · `Four-Model RLHF Pipeline` · `KL-Regularized Objective and Optimal Policy` · `RLHF vs RLVR Paradigms` · `Alignment Tax, Mode Collapse, and Theoretical Limits`
- `07_rl_for_llms/reward_models.md`: `Bradley-Terry Pairwise Preference Modeling` · `Reward Model Architectures and Training Tricks` · `Outcome vs Process Reward Models` · `Rule-Based Verifiers for RLVR` · `Multi-Objective and Listwise Reward Aggregation` · `Reward Overoptimization and Goodhart Dynamics`
- `07_rl_for_llms/policy_optimization.md`: `Token-Level LLM PPO and KL Penalty Variants` · `Group Relative Policy Optimization` · `DAPO and Dr GRPO Fixes` · `RLOO and REINFORCE++ Baselines` · `Sequence-Level and Clipped Importance Ratios` · `LLM RL Optimizer Settings and Training Diagnostics`
- `07_rl_for_llms/preference_optimization.md`: `Direct Preference Optimization` · `DPO Gradient Mechanics and Implicit Reward` · `Online and Iterative DPO` · `IPO and SimPO Objectives` · `KTO and Unpaired Preference Learning` · `ORPO and DPO Failure Modes`
- `07_rl_for_llms/rl_training_systems.md`: `Four-Model Memory Footprint and Placement` · `Colocated vs Disaggregated RL Architectures` · `Rollout Generation Bottleneck and Stragglers` · `Weight Synchronization and Sleep-Mode Offloading` · `Async RL, Off-Policy Staleness, and DualKV` · `Hybrid RL Engines and Fault-Tolerant Checkpointing`
- `07_rl_for_llms/agentic_rl.md`: `Multi-Turn Tool-Use MDP and Trajectory Buffers` · `Environment Output Masking in Agentic RL` · `Long-Horizon Credit Assignment and Step Rewards` · `Sandboxed Execution Environments and Determinism` · `Harness Distillation and Multi-Harness RL` · `Agentic RL Failure Modes and Reward Gaming`
- `07_rl_for_llms/synthetic_data.md`: `Synthetic Task and Environment Generation` · `Programmatic Verifier Co-Generation` · `Rejection Sampling Fine-Tuning and STaR` · `Difficulty Calibration and Failure-Driven Curricula` · `Self-Play Proposer-Solver Loops and Collapse Prevention`

**`08_reasoning/` — ACTIVE NOW.** Files `README.md` (module index) plus three topic files with **locked H3 card names**:

- `08_reasoning/reasoning_models.md`: `Reasoning Model Paradigm and Thinking Tokens` · `DeepSeek R1 and R1-Zero Training Pipeline` · `OpenAI o1, o3, and QwQ Families` · `Reasoning-Trace Distillation and On-Policy Self-Distillation` · `Overthinking, Faithfulness, and Reasoning Failure Modes`
- `08_reasoning/rl_for_reasoning.md`: `Cold-Start SFT vs Pure RL Emergence` · `Long-CoT RLVR Training Dynamics` · `Data Quality and Outcome-Based Reasoning RL` · `Training-Time Reasoning Scaling Laws` · `Test-Time Adaptation and Harness Learning`
- `08_reasoning/test_time_scaling.md`: `Parallel vs Sequential Test-Time Compute` · `Best-of-N Sampling and Majority Voting` · `PRM-Guided Beam Search and MCTS` · `Iterative Self-Refinement and Verifier Loops` · `Inference-Time Compute Scaling Laws and Allocation`

**`09_evaluation/` — ACTIVE NOW.** Files `README.md` (module index) plus four topic files with **locked H3 card names**:

- `09_evaluation/eval_design.md`: `Evaluation Scheme Design and Capability Taxonomies` · `Benchmark Contamination and Data Leakage` · `Statistical Power, Sample Sizing, and Confidence Intervals` · `Synthetic Evaluation Data and Dynamic Benchmarks` · `Evaluation Pitfalls and Goodhart Failure Modes`
- `09_evaluation/gen_retrieval_metrics.md`: `Exact Match, Normalization, and N-Gram Metrics` · `Semantic Similarity and Embedding Metrics` · `Ranking and Retrieval Metrics` · `RAG Evaluation and Faithfulness Metrics` · `Calibration, Perplexity, and Distribution Metrics`
- `09_evaluation/agentic_metrics.md`: `Task Completion and Outcome Verification` · `Pass@k vs Pass^k Reliability Metrics` · `Trajectory Efficiency and Tool-Use Accuracy` · `Cost, Latency, and Token-Budget Metrics` · `Evaluating Non-Deterministic Agents at Scale`
- `09_evaluation/llm_as_judge.md`: `Pointwise, Pairwise, and Reference-Guided Judging` · `Rubric Design and Structured Scorecards` · `Judge Biases and Debiasing Protocols` · `Inter-Rater Agreement and Judge Calibration` · `Arena Leaderboards and Bradley-Terry Elo Ratings`

**`10_agentic_ai/` — ACTIVE NOW.** Files `README.md` (module index) plus twelve topic files with **locked H3 card names**:

- `10_agentic_ai/rag.md`: `Core RAG Architecture and Failure Points` · `Chunking Strategies and Document Parsing` · `Dense, Sparse, and Hybrid Retrieval` · `Cross-Encoder Reranking and Query Rewriting` · `Efficient RAG Decoding and RAG vs Fine-Tuning`
- `10_agentic_ai/agentic_rag.md`: `Agentic RAG vs Static Retrieval Pipelines` · `Iterative Multi-Hop Retrieval and Decomposition` · `Self-RAG, CRAG, and Corrective Verification` · `GraphRAG and Structured Knowledge Retrieval`
- `10_agentic_ai/memory.md`: `Taxonomy of Agentic Memory` · `Memory Storage Architectures and Indexing` · `Memory Operations and Consolidation` · `Multi-Turn and Multi-Agent Shared Memory` · `Proactive Memory, RL-Trained Memory, and Evaluation`
- `10_agentic_ai/context_engineering.md`: `Context Assembly as an Engineered Pipeline` · `Context Rot, Lost-in-the-Middle, and Token Budgets` · `Semantic Layers and Governed Enterprise Metrics` · `Ontologies, Knowledge Graphs, and Shared World Models` · `Context Quality Governance and Anti-Patterns`
- `10_agentic_ai/harness_loops.md`: `Agent Harness Architecture and Minimalism` · `Context Window Management and Compaction` · `Tool Integration, Schemas, and Error Recovery` · `Production Agent Loops and Verification Engineering` · `Termination Engineering, Escalation, and Loop Economics`
- `10_agentic_ai/graph_orchestration.md`: `Graph Primitives and Execution Semantics` · `Core Graph Topologies and Fan-Out Fan-In` · `Graph State Management, Reducers, and Checkpointing` · `Graph Engineering vs Loop Engineering` · `Graph Failure Modes and Anti-Patterns`
- `10_agentic_ai/protocols.md`: `Model Context Protocol Architecture and Primitives` · `MCP Tool Discovery, Transports, and Security` · `Agent Skills Architecture and Lifecycle` · `Agent-to-Agent Protocol and Discovery` · `MCP vs A2A Composition and Interoperability`
- `10_agentic_ai/multi_agent.md`: `Multi-Agent Architectures and Topologies` · `Role Specialization and Context Isolation` · `Coordination Mechanisms and Handoff Protocols` · `Multi-Agent Failure Modes and Coordination Tax` · `Multi-Agent RL and Process-Centric Teams`
- `10_agentic_ai/patterns_security.md`: `Deterministic Workflows vs Autonomous Agent Patterns` · `Prompt Injection and Indirect Data-Instruction Mixing` · `Least-Privilege Tool Sandboxing and Human Approvals` · `Agent Gateways, Guardrails, and Supply-Chain Risks` · `Adversarial Red Teaming for Tool-Using Agents`
- `10_agentic_ai/environments_benchmarks.md`: `Agentic Environment Design and OpenEnv Interfaces` · `Coding, Web, OS, and Tool-Use Benchmarks` · `Evaluation Harnesses and Contamination Controls` · `Agent Framework Landscape and Tradeoffs` · `Legal, Compliance, and Audit Trails for Agents`
- `10_agentic_ai/production_agentops.md`: `Failure Models of Long-Running Agents` · `Durable Execution and Replay-Safe Checkpointing` · `Chaos Engineering and Fault Injection for Agents` · `Release Engineering for Coupled Agent Changes` · `Agent FinOps, Caching, SLOs, and Observability`
- `10_agentic_ai/agentic_ui.md`: `Agentic UI Paradigms Beyond Chat` · `Streaming Protocols and Real-Time Execution State` · `Generative UI and Structured Component Rendering` · `Human-in-the-Loop Approvals, Trust, and Accessibility`

**`11_generative_models/` — ACTIVE NOW.** Files `README.md` (module index) plus five topic files with **locked H3 card names**:

- `11_generative_models/autoencoders_vae.md`: `Autoencoders and Bottleneck Representations` · `Variational Autoencoders and the ELBO` · `Reparameterization Trick and Posterior Collapse` · `Beta-VAE and Disentangled Representations` · `VQ-VAE and Discrete Codebook Collapse` · `Latent Spaces for Modern Generative Pipelines`
- `11_generative_models/gans.md`: `GAN Minimax Objective and JS Divergence` · `Non-Saturating Loss and Mode Collapse` · `Wasserstein GAN and Gradient Penalty` · `Spectral Normalization and GAN Stabilization` · `Conditional GANs, StyleGAN, and PatchGAN`
- `11_generative_models/flows_ebms.md`: `Change of Variables and Normalizing Flows` · `Coupling Layers, RealNVP, and Glow` · `Continuous Normalizing Flows and Hutchinson Trace` · `Energy-Based Models and Partition Functions` · `Contrastive Divergence and Score Matching Foundations`
- `11_generative_models/diffusion.md`: `Forward Noising and DDPM Reverse Process` · `Epsilon, x0, and v-Prediction Parameterizations` · `Score-Based SDEs and Probability Flow ODE` · `DDIM and High-Order Diffusion Samplers` · `Classifier-Free Guidance and Guidance Schedules` · `Latent Diffusion, DiT, and Noise Schedules`
- `11_generative_models/flow_matching.md`: `Conditional Flow Matching Objective` · `Optimal Transport Paths and Rectified Flow` · `Flow Matching vs Diffusion Equivalence` · `Time Sampling, Logit-Normal Weighting, and Shifting` · `Distillation, Consistency Models, and Reflow` · `Discrete Flow Matching and Masked Diffusion`

**`12_computer_vision/` — ACTIVE NOW.** Files `README.md` (module index) plus six topic files with **locked H3 card names**:

- `12_computer_vision/cnns.md`: `2D Convolutions, Stride, Padding, and Receptive Field` · `Depthwise Separable, Dilated, and Grouped Convolutions` · `Pooling, Transposed Convolutions, and Checkerboard Artifacts` · `ResNet, Bottlenecks, and Inductive Biases` · `Modern ConvNets and ConvNeXt Design` · `CNN Feature Pyramids and Multi-Scale Representations`
- `12_computer_vision/vision_transformers.md`: `Patch Embeddings and Standard ViT Architecture` · `2D Positional Embeddings, Interpolation, and 2D RoPE` · `Hierarchical Vision Transformers and Window Attention` · `Dynamic Resolution, NaViT, and Register Tokens` · `Hybrid Conv-Transformer Backbones and Attention Pooling`
- `12_computer_vision/detection.md`: `Bounding Boxes, IoU, GIoU, and CIoU Losses` · `Non-Maximum Suppression and Box Decoding` · `Two-Stage vs One-Stage Detectors` · `DETR, Hungarian Matching, and Deformable Attention` · `Open-Vocabulary Detection and Detection Metrics`
- `12_computer_vision/segmentation.md`: `Semantic, Instance, and Panoptic Segmentation` · `U-Net, Skip Connections, and Dense Decoders` · `Segmentation Losses and Class Imbalance` · `Mask R-CNN, Mask2Former, and Query-Based Masks` · `Promptable Segmentation and SAM Architecture`
- `12_computer_vision/self_supervised.md`: `Contrastive Learning and InfoNCE Loss` · `SimCLR, MoCo, and Augmentation Invariance` · `Non-Contrastive Self-Distillation with BYOL and DINO` · `Masked Image Modeling and MAE` · `Joint-Embedding Predictive Architectures and I-JEPA` · `Representation Collapse, Linear Probing, and kNN Eval`
- `12_computer_vision/geometry_3d.md`: `Pinhole Camera Model, Intrinsics, and Extrinsics` · `Epipolar Geometry, Triangulation, and PnP` · `Monocular Depth Estimation and Point Clouds` · `Neural Radiance Fields and Volume Rendering` · `3D Gaussian Splatting and Differentiable Rasterization`

**`13_state_space_models/` — ACTIVE NOW.** Files `README.md` (module index) plus three topic files with **locked H3 card names**:

- `13_state_space_models/ssm_foundations.md`: `Continuous-Time Linear State Space Models` · `Discretization with Zero-Order Hold and Bilinear Transform` · `Recurrent vs Convolutional Duality` · `HiPPO Matrix and Long-Range Memory Initialization` · `Structured State Spaces with S4 and S4D`
- `13_state_space_models/mamba.md`: `Input-Dependent Selection in Mamba` · `Hardware-Aware Parallel Associative Scan` · `Mamba Block Architecture and Constant-Memory Inference` · `Mamba-2 and State Space Duality` · `State Capacity, Recall Limits, and Associative Memory` · `Mamba Training Stability, Initialization, and Discretization Tricks`
- `13_state_space_models/linear_rnns_hybrids.md`: `Linear Attention and Kernel Feature Maps` · `Gated Linear Attention, DeltaNet, and Gated DeltaNet` · `RWKV, RetNet, and Modern Parallelizable RNNs` · `Hybrid Transformer-SSM Architectures` · `Choosing Between Full Attention, SSMs, and Hybrids`

**`14_multimodal_vlm/` — ACTIVE NOW.** Files `README.md` (module index) plus three topic files with **locked H3 card names**:

- `14_multimodal_vlm/contrastive_vl.md`: `CLIP Dual-Encoder Contrastive Pretraining` · `SigLIP Sigmoid Pairwise Contrastive Loss` · `Zero-Shot Classification, Prompt Ensembling, and Modality Gap` · `Image-Text Retrieval, Hard Negatives, and Compositional Limits` · `Web-Scale Caption Data Curation and Scaling Laws`
- `14_multimodal_vlm/vlm_architectures.md`: `Vision-Language Connectors and Projector Designs` · `High-Resolution Tiling, AnyRes, and Native-Resolution VLMs` · `Cross-Attention vs Decoder-Only Early Fusion VLMs` · `Video Tokenization, Frame Sampling, and Temporal Encoding` · `Unified Multimodal Understanding and Generation` · `VLM Training Stages and Multimodal Data Mixing`
- `14_multimodal_vlm/vlm_tasks_eval.md`: `Visual Grounding, Referring Expressions, and GUI Agents` · `Document OCR, Charts, and Structured Visual Parsing` · `Multimodal Hallucination and Language-Prior Dominance` · `Spatial Reasoning and Compositional Vision Blind Spots` · `VLM Benchmark Design, Contamination, and Evaluation Hygiene`

**`15_robotics_embodied/` — ACTIVE NOW.** Files `README.md` (module index) plus six topic files with **locked H3 card names**:

- `15_robotics_embodied/robotics_basics.md`: `Coordinate Frames, SE3 Transforms, and Rotations` · `Forward and Inverse Kinematics and Jacobians` · `Control Loops, PID, Impedance, and Whole-Body Control` · `Action Spaces, Proprioception, and State Representations` · `State Estimation, Contact Dynamics, and Safety Limits`
- `15_robotics_embodied/robot_learning.md`: `Teleoperation, Demonstrations, and Imitation in Robotics` · `Action Chunking and Temporal Ensembling` · `Multimodal Action Distributions and Mode Averaging` · `Interactive Corrections, HG-DAgger, and Online RL Fine-Tuning` · `Offline-to-Online Robot RL and Visual Reward Learning`
- `15_robotics_embodied/policy_architectures.md`: `Diffusion Policy for Visuomotor Control` · `Flow-Matching and Consistency Action Policies` · `Autoregressive Action Tokenization and FAST` · `3D Point-Cloud and Equivariant Visuomotor Policies` · `Observation Conditioning, History Windows, and Real-Time Latency`
- `15_robotics_embodied/vla_models.md`: `Vision-Language-Action Model Paradigm` · `Discrete Action Tokens vs Continuous Action Experts` · `Cross-Embodiment Action Spaces and Morphology Alignment` · `VLA Pretraining, Co-Training, and Post-Training Recipes` · `Hierarchical Dual-System Control for Fast and Slow VLAs` · `VLA Generalization, OOD Failure Modes, and Inference Deployment`
- `15_robotics_embodied/sim2real_data.md`: `Physics Simulation Engines and Contact Fidelity` · `Domain Randomization and System Identification` · `Real-to-Sim Reconstruction and Digital Twins` · `Robot Datasets, OXE, and Scaling Data Collection` · `Data Quality, Action Normalization, and Leakage in Robot Learning`
- `15_robotics_embodied/embodied_reasoning_eval.md`: `Task Planning, Affordances, and SayCan Grounding` · `Embodied Chain-of-Thought and Subtask Decomposition` · `Closed-Loop Failure Detection and Recovery` · `Simulation Benchmarks and SIMPLER Evaluation` · `Real-World Robot Evaluation Protocols and Statistical Rigor`

**`16_world_models/` — ACTIVE NOW.** Files `README.md` (module index) plus four topic files with **locked H3 card names**:

- `16_world_models/latent_world_models.md`: `Recurrent State-Space Models and Stochastic Latents` · `Dreamer Imagination Rollouts and Actor-Critic Learning` · `TD-MPC and Implicit Latent Dynamics Planning` · `Discrete Token World Models and Transformer Dynamics` · `Latent Representation Collapse and Reconstruction Tradeoffs`
- `16_world_models/video_world_models.md`: `Spatiotemporal Compression and Causal Video VAEs` · `DiT Video Architectures and Spatiotemporal Attention` · `Action-Conditioned and Interactive Video World Models` · `Long-Horizon Drift, Exposure Bias, and Error Accumulation` · `Physical Plausibility vs Visual Fidelity in Video Models`
- `16_world_models/jepa_predictive.md`: `Joint-Embedding Predictive Architecture Foundations` · `V-JEPA and Spatiotemporal Masking in Video` · `Action-Conditioned JEPA and Latent Planning` · `Handling Stochasticity and Multimodal Futures in JEPA` · `JEPA vs Generative Reconstruction World Models`
- `16_world_models/world_models_for_robotics.md`: `Model-Predictive Planning in Learned World Models` · `Synthetic Policy Evaluation with World Models` · `World Models for Data Augmentation and Counterfactual Rollouts` · `Inverse Dynamics Models and Video-to-Action Pretraining` · `Deployment Limits, Latency, and Safety of Embodied World Models`

**`17_frontier/` — ACTIVE NOW.** Files `README.md` (module index) plus four dated snapshot files (as of 2026-12) with **locked H3 card names**:

- `17_frontier/reasoning_agents.md`: `Long-Horizon Autonomous Software and Computer-Use Agents` · `Agentic RL Scaling, Online Self-Play, and Verifiable Environments` · `Recursive Test-Time Scaling, Latent Reasoning, and Meta-Search` · `Continual Learning, Persistent Memory, and Test-Time Adaptation` · `Frontier Agent Evaluation, Contamination, and Security Arms Race`
- `17_frontier/robotics_vla.md`: `Generalist VLA Scaling and Open-World Zero-Shot Control` · `Post-Training VLAs with Online RL and Preference Feedback` · `Humanoid Whole-Body Locomotion and Dexterous Manipulation` · `Tactile, Force, and Audio Multimodal Embodied Foundation Models` · `Robot Data Scaling Laws, Human Video Transfer, and Real-World Bottlenecks`
- `17_frontier/world_models.md`: `Real-Time Interactive Video World Models and Autoregressive Diffusion` · `World Action Models and Unified Video-Policy Foundation Models` · `3D-Consistent and Physics-Grounded Generative Simulators` · `Scaling Predictive Latent World Models and Action-Conditioned JEPAs` · `Closing the Sim-to-Real Verification Gap with Learned Evaluators`
- `17_frontier/architectures_efficiency.md`: `Native Sparse Attention and Sub-Quadratic Long-Context Backbones` · `Ultra-Sparse Fine-Grained MoE and Auxiliary-Loss-Free Routing` · `FP8, FP4, and Sub-4-Bit Native Training and Inference` · `Diffusion Language Models and Non-Autoregressive Parallel Decoding` · `Next-Generation Optimizers, Scaling Laws, and Disaggregated Inference Systems`

**`18_physical_foundations/` — ACTIVE NOW.** Files `README.md` (module index) plus six topic files with **locked H3 card names**:

- `18_physical_foundations/basic_electronics.md`: `Ohms Law, Kirchhoffs Laws, and Resistive Dividers` · `Capacitors, Inductors, and RC RLC Filters` · `Diodes, MOSFETs, and H-Bridge Switching` · `Op-Amps, ADCs, and Sensor Signal Conditioning` · `Power Rails, Regulators, Batteries, and Grounding`
- `18_physical_foundations/actuators_embedded.md`: `Brushed DC, BLDC, and Stepper Motor Physics` · `Gearboxes, Transmissions, and Reflected Inertia` · `PWM, Motor Drivers, and Current Sensing Loops` · `Encoders, IMUs, Load Cells, and Tactile Transducers` · `UART, I2C, SPI, CAN, and Real-Time Embedded Buses`
- `18_physical_foundations/cad_mechanical_design.md`: `Parametric B-Rep Modeling, Constraints, and Design Intent` · `Assemblies, Kinematic Mates, and Interference Checks` · `Engineering Tolerances, Fits, and Geometric Dimensioning` · `Structural Sizing, Beams, Buckling, and Fatigue` · `DFM for 3D Printing, CNC Machining, and Fasteners`
- `18_physical_foundations/robot_models_urdf_mjcf.md`: `URDF, Xacro, SDF, and MJCF Format Tradeoffs` · `Mass, Center of Mass, and Inertia Tensors in Robot Models` · `Joint Definitions, Limits, Mimic Joints, and Closed Loops` · `Visual Meshes, Convex Decomposition, and Collision Primitives` · `Actuator Models, Transmission Tags, and Calibration Validation`
- `18_physical_foundations/rigid_body_physics.md`: `Newton-Euler Equations and Spatial Rigid-Body Dynamics` · `Lagrangian Mechanics and the Manipulator Equation` · `Friction, Restitution, and Complementarity Contact Models` · `ODE Integrators, Symplectic Methods, and Stiff Systems` · `Continuum, Soft-Body, and Fluid Physics Basics`
- `18_physical_foundations/physics_based_ml.md`: `Differentiable Physics Engines and Analytical Gradients` · `Physics-Informed Neural Networks and PDE Residuals` · `Neural Operators, FNO, and MeshGraphNets` · `Hamiltonian, Lagrangian, and Structure-Preserving Networks` · `Symmetries, Equivariance, and Conservation Inductive Biases`

**`99_cheatsheets/` — ACTIVE NOW.** Files `README.md` (module index) plus six compiled cross-wiki cheatsheet files with **locked H3 card names**:

- `99_cheatsheets/equations.md`: `Math, Probability, and Information Theory Equations` · `Optimization, Normalization, and Sequence Backbone Equations` · `RL, Alignment, and Preference Optimization Equations` · `Generative Modeling, Vision, and World Model Equations` · `Robotics Kinematics, Control, and Evaluation Statistics Equations`
- `99_cheatsheets/decoding_table.md`: `Decoding Methods Comparison Matrix` · `Task-Specific Sampling Presets and Parameter Interactions` · `Structured and Grammar-Guided Decoding Tradeoffs` · `Speculative, Tree, and Parallel Non-Autoregressive Decoding` · `Test-Time Search, Voting, and Diversity Budgets`
- `99_cheatsheets/memory_parallelism_formulas.md`: `Transformer Parameter, FLOP, and MFU Accounting` · `Training Memory Breakdown, ZeRO, and FSDP Sharding` · `KV Cache Sizing, Roofline Intensity, and Serving Throughput` · `Collective Communication Volume and Parallelism Tradeoffs` · `3D-to-5D Parallelism Topology and Fault-Tolerance Sizing`
- `99_cheatsheets/failure_modes_fixes.md`: `Numerical, Gradient, and Pretraining Instabilities` · `Classic ML, Optimization, and Generalization Failures` · `RL, Alignment, and Reasoning Failure Modes` · `RAG, Agentic Systems, and Evaluation Failures` · `Generative, Vision, Robotics, and World-Model Failures`
- `99_cheatsheets/decision_trees.md`: `Choosing Model Families Across Tabular, Vision, and Sequences` · `Choosing Adaptation Strategy Across Prompting, RAG, SFT, and RL` · `Choosing Agentic Architecture Across Workflows, Loops, and Graphs` · `Choosing Generative, Vision, and World-Model Paradigms` · `Choosing Robotics Policy, Serving, and Evaluation Pipelines`
- `99_cheatsheets/notation_glossary.md`: `Greek Letter Collisions Across AI and ML Subfields` · `Latin Symbols, Operators, and Tensor Shape Conventions` · `Sign, Base, Direction, and Divisor Conventions` · `PyTorch, NumPy, and Systems API Traps` · `Cross-Wiki Acronym Glossary and Acronym Collisions`

All planned modules (`00_math/` through `18_physical_foundations/` and `99_cheatsheets/`) are now live.

---

## Linting

```bash
python3 scripts/lint_wiki.py                      # whole repo
python3 scripts/lint_wiki.py 00_math/linear_algebra.md
python3 scripts/lint_wiki.py --check-urls         # also HTTP-verify external links
```

- **Index/meta files** (`README.md`, `STYLE.md`, any `*/README.md`) are checked for links and anchors, citation lines, `$` hygiene and filler phrases.
- **Topic files** also get the card checks: `What` ≤65 words, an `Example` fence ≤12 lines, ≥3 gotcha bullets, no prose between cards, and a header of 2 lines or fewer.
- Everything inside fenced code blocks and inline code is ignored, which is why the template above does not trip the checks.

**Learn more:** [GitHub: writing math](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/writing-mathematical-expressions) · [GFM spec](https://github.github.com/gfm/) · [github-slugger](https://github.com/Flet/github-slugger) · [PyTorch reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html) · [PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html) · [PyTorch broadcasting](https://docs.pytorch.org/docs/stable/notes/broadcasting.html) · [PyTorch autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html) · [torch.var](https://docs.pytorch.org/docs/stable/generated/torch.var.html) · [numpy.var](https://numpy.org/doc/stable/reference/generated/numpy.var.html) · [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) · [F.kl_div](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.kl_div.html) · [Python floating point](https://docs.python.org/3/tutorial/floatingpoint.html) · [bfloat16 format](https://en.wikipedia.org/wiki/Bfloat16_floating-point_format)
