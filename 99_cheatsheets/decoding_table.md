# Decoding, Sampling, and Test-Time Search Cheatsheet
> Scope: method comparison, task presets and sampler order, grammar masks, speculative, tree and diffusion decoding, and test-time search budgets · **Related:** [README.md](README.md) · [memory_parallelism_formulas.md](memory_parallelism_formulas.md) · [equations.md](equations.md) · [failure_modes_fixes.md](failure_modes_fixes.md) · [decision_trees.md](decision_trees.md) · [notation_glossary.md](notation_glossary.md) · **Source:** compiled from the canonical cards linked under See, with frontier rows as of 2026-12

### Decoding Methods Comparison Matrix

**What:** Every decoding method picks the next token from some edit of the model's distribution $P_\theta$: its mode (greedy, beam), a reweighted or truncated version (temperature, top-k, top-p, min-p, penalties, grammar masks), or $P_\theta$ itself (ancestral, speculative). That edit sets likelihood, diversity, cost and whether a run can be replayed.

**Why/When:** Choosing a default for a new endpoint, or finding out why two engines serving the same weights differ in text, cost or eval score.

**Quick Reference:** Compute is relative to one greedy stream. Lossless means that outputs follow $P_\theta$ exactly, and $Z$ is the probability mass a filter keeps:

| Method | Rule | Random? | Compute | Quality | Diversity | Replayable? | Lossless vs $P_\theta$? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Greedy | $\arg\max_v P_\theta(v \mid x_{\lt t})$ | No | 1x | Strong on short single-answer tasks, loops on long text | None | Yes, except near-ties | No, takes the likeliest token |
| Beam, width $B$ of 4–8 | Top $B$ prefixes by length-normalized log-prob | No | $B$ times the decode and KV | Strong on translation, generic in open-ended text | Near-duplicate beams | Yes, except near-ties | No, approximate sequence mode |
| Ancestral | Sample $P_\theta$ at $T = 1$ | Yes | 1x | Faithful, including the incoherent tail | Full | Needs seed, same batch and same kernels | Yes |
| Temperature | $q \propto P_\theta^{1/T}$ | Yes for $T \gt 0$ | 1x | Conservative below 1, less coherent above 1 | Rises with $T$ | As ancestral | Only at $T = 1$ |
| Top-k | Keep the $k$ most likely tokens | Yes | 1x plus a partial sort | One $k$ misfits both peaked and flat steps | At most $k$ options | As ancestral | No, error $1 - Z$ |
| Top-p | Smallest set with mass at least $p_{\mathrm{top}}$ | Yes | 1x plus a sort | Common chat default | Adapts to entropy | As ancestral | No, error at most $1 - p_{\mathrm{top}}$ |
| Min-p | Keep $P_\theta(v) \ge p_{\mathrm{min}} P_{\max}$ | Yes | 1x, no sort | Coherent at higher $T$ (authors' claim) | Adapts to confidence | As ancestral | No, error $1 - Z$ |
| Repetition, frequency and presence penalties | Lower the logits of seen tokens | Modifier | 1x | Breaks loops, damages code and JSON | More distinct tokens | As the base method | No |
| Contrastive decoding | $\arg\max$ of expert minus amateur log-prob in a plausible set | No | About 2x, two models | Less generic long-form text | None | As greedy | No |
| Grammar mask | Set illegal logits to $-\infty$ | Modifier | 1x plus a mask lookup | Valid syntax, not valid content | Limited to the language | As the base method | No, renormalizes at every step |
| Speculative | Accept with $\min(1, p/q)$, else sample the residual | As the target | One target pass per 1 to $K + 1$ tokens | Same as the target | Same as the target | In distribution, not bitwise | Yes, for the target's final sampler |
| Best-of-N, voting | $N$ samples plus a selector | Yes, needs $T \gt 0$ | $N$ times the decode, prefill shared | Rises with selector quality | Needs distinct samples | No | No, drifts by up to $\ln N - \frac{N-1}{N}$ nats |
| Block diffusion (DiffusionGemma, vendor report, as of 2026-12) | Denoise 256 tokens in parallel | Yes | About 12 passes per block | Below its autoregressive twin | Set by the denoising sampler | As ancestral | A different model |

**Key eq:** Logits $z_v$, penalty or bias $b_v$, and the set $S_t$ that survives the grammar and the filters. The second line holds for any filter at $T = 1$ and $b = 0$:

$$
q(v) = \frac{\mathbf{1}[v \in S_t] \ e^{(z_v + b_v)/T}}{\sum_{u \in S_t} e^{(z_u + b_u)/T}}, \qquad \mathrm{TV}(q, P_\theta) = \frac{1}{2} \sum_v \lvert q(v) - P_\theta(v) \rvert
$$

$$
\mathrm{TV}(q, P_\theta) = 1 - Z, \qquad Z = \sum_{v \in S_t} P_\theta(v)
$$

**Example:**

```python
import numpy as np
p = np.array([.42, .28, .15, .09, .04, .02]); n = lambda q: q / q.sum()    # the model's next-token probabilities, sorted
nucleus = lambda t: n(p * (np.cumsum(p) - p < t))                          # keep a token if the mass before it is below t
d = n(p ** 0.5)                                                            # a flatter draft model for the speculative entry
q = {"T=0.7": n(p ** (1 / .7)), "top-k 3": n(p * (np.arange(6) < 3)), "top-p .9": nucleus(.9),
     "greedy": np.eye(6)[0], "speculative": np.minimum(p, d) + np.maximum(p - d, 0)}
def row(v):                                                                # tokens kept, entropy in nats, TV distance to p
    s = v[v > 0]; return len(s), round(float(-(s * np.log(s)).sum()) + 0.0, 2), round(float(abs(v - p).sum() / 2), 2)
print(row(p))                                                              # (6, 1.43, 0.0)
print({k: row(v) for k, v in q.items()})
# {'T=0.7': (6, 1.22, 0.1), 'top-k 3': (3, 1.02, 0.15), 'top-p .9': (4, 1.24, 0.06), 'greedy': (1, 0.0, 0.58), 'speculative': (6, 1.43, 0.0)}
```

**Gotchas & Edge Cases:**

- **Filter error equals the discarded mass:** at $T = 1$ a filter moves the output by exactly $1 - Z$, here 0.15 for top-k 3 and 0.06 for top-p 0.9. The log-probs of such samples are no longer the model's, so RL needs filters off or the same mask in the trainer ([LLM RL Optimizer Settings and Training Diagnostics](../07_rl_for_llms/policy_optimization.md#llm-rl-optimizer-settings-and-training-diagnostics)).
- **Likelier text is not better text:** wider beams find more probable but blander sequences, and repetition scores a low perplexity. Judge open-ended decoding on sets of samples, for example with MAUVE or distinct-n ([Calibration, Perplexity, and Distribution Metrics](../09_evaluation/gen_retrieval_metrics.md#calibration-perplexity-and-distribution-metrics)).
- **Deterministic is not reproducible:** greedy near-ties flip when the batch size or kernel changes the order of float additions, and continuous batching changes the batch at every step ([Continuous Batching and Chunked Prefill](../05_llm_systems/inference_serving.md#continuous-batching-and-chunked-prefill)). Exact replay needs batch-invariant kernels.
- **Greedy loops on long reasoning traces:** the QwQ-32B model card asks for $T = 0.6$ with top-p 0.95 instead ([Reasoning Model Paradigm and Thinking Tokens](../08_reasoning/reasoning_models.md#reasoning-model-paradigm-and-thinking-tokens)).
- **Lossless means faithful to the configured target:** speculative decoding matches the target after temperature, filters, penalties and grammar, so it can neither fix nor harm quality. Lossy verifiers, such as Medusa's typical acceptance, are different samplers.
- **Two methods share the word contrastive:** contrastive decoding subtracts an amateur model's log-probs and needs a shared tokenizer. Hugging Face `penalty_alpha` with `top_k` is contrastive search, which uses one model and a hidden-state similarity penalty.
- **One seed gives N copies:** $N$ requests with the same seed return the same text, so Best-of-N, voting and pass@k all measure a single sample. Use `n=` or one seed per sample, then deduplicate.
- **Multipliers stack:** 16 parallel samples with $K = 4$ drafts verify 80 tokens per pass, so about four such requests fill the H100 ridge of 295.5 tokens, and the gain shrinks from there ([Speculative Decoding in Production Serving](../05_llm_systems/speculative_decoding.md#speculative-decoding-in-production-serving)).
- **Block diffusion changes the model, not only the sampler:** DiffusionGemma (vendor report, July 2026) scores 69.1% on AIME 2026 in diffusion mode and 84.2% when the same weights write one token at a time ([Diffusion Language Models and Non-Autoregressive Parallel Decoding](../17_frontier/architectures_efficiency.md#diffusion-language-models-and-non-autoregressive-parallel-decoding), as of 2026-12).

**See:** [Greedy Decoding and Beam Search](../04_llm_training/decoding.md#greedy-decoding-and-beam-search) · [Temperature Scaling and Stochastic Sampling](../04_llm_training/decoding.md#temperature-scaling-and-stochastic-sampling) · [Repetition Penalties and Contrastive Decoding](../04_llm_training/decoding.md#repetition-penalties-and-contrastive-decoding) · [Lossless Speculative Decoding and Rejection Sampling](../05_llm_systems/speculative_decoding.md#lossless-speculative-decoding-and-rejection-sampling) · [Softmax and Temperature](../00_math/probability_stats.md#softmax-and-temperature) · [JS Divergence, TV, and Wasserstein](../00_math/information_theory.md#js-divergence-tv-and-wasserstein) · [RL, Alignment, and Reasoning Failure Modes](failure_modes_fixes.md#rl-alignment-and-reasoning-failure-modes) · **Learn more:** [Neural Text Degeneration (Holtzman et al.)](https://arxiv.org/abs/1904.09751) · [Contrastive Decoding (Li et al.)](https://arxiv.org/abs/2210.15097) · [HF generation strategies](https://huggingface.co/docs/transformers/en/generation_strategies)

---

### Task-Specific Sampling Presets and Parameter Interactions

**What:** A sampler preset fixes a temperature, truncation filters, penalties and a sample count for one task. The same numbers mean different things across engines, because each engine runs the stages in its own order and fills unset fields with its own defaults.

**Why/When:** Configuring chat, extraction, code, reasoning, RL rollouts or evals, and moving a config between Hugging Face, vLLM and llama.cpp.

**Quick Reference:** Starting points to tune on your own eval:

| Task | $T$ | Filters | Penalties | Samples | Reason |
| --- | --- | --- | --- | --- | --- |
| Extraction, closed QA, classification | 0 | Off | None | 1 | Sampling can only add wrong answers |
| Short code or math, no thinking | 0 | Off | None | 1 | One right answer, short output |
| Long-CoT reasoning model | 0.6 | Top-p 0.95, top-k 20–40 | Presence only if it loops | 1 | Greedy repeats itself (QwQ-32B card) |
| Tool calls, JSON, SQL | 0 | Grammar mask, filters off | None | 1, retry on wrong values | Mask gives syntax, model gives values |
| General chat | 0.7–1.0 | Top-p 0.9–0.95 | None or mild | 1 | Cuts the incoherent tail |
| Creative writing | 1.0–1.2 | Min-p 0.05–0.1 | Mild presence | 1 or more | Cutoff follows confidence at high $T$ |
| Translation, single-reference summary | Beam of 4–8 | None | Length exponent 0.6–1.0 | 1 | High-likelihood text is wanted |
| Self-consistency vote | 0.6–0.8 | Top-p 0.95 | None | Odd, up to about 40 | Paths must differ, and odd counts avoid two-way ties |
| Best-of-N, pass@k | 0.2 at $k = 1$, 0.8 at $k = 100$ (Codex 679M) | Off | None | $N \ge k$ | Coverage needs spread |
| RL rollouts | Same as the trainer, often 1 | Off | None | 16 per prompt in R1 | Log-probs must match the loss |
| Regression evals | As in production | As in production | As in production | More trials than $k$ | Test the sampler you ship |

**Stage order:** Read from each engine's source code (as of 2026-12), leaving out stages that are off by default. Unset is what applies when you send no value:

| Engine | Order of stages | Unset | Off switch |
| --- | --- | --- | --- |
| Hugging Face `generate` | Penalties, constraints, $T$, top-k, top-p, min-p | Greedy; with `do_sample=True`, top-k 50 unless the checkpoint sets it | `top_k=0`, `top_p=1.0`, `min_p=0.0` |
| vLLM 0.36 | Grammar mask, logit bias, penalties, $T$, min-p, top-k, top-p | The server reads the checkpoint's `generation_config.json` | `top_k=0` or `-1`, `top_p=1.0`, `min_p=0.0` |
| llama.cpp | Penalties, top-k, top-p, min-p, $T$, then a grammar check with a masked redraw | $T$ 0.8, top-k 40, top-p 0.95, min-p 0.05, unless the GGUF file sets them | `top_k<=0`, `top_p=1.0`, `min_p=0.0` |

**Interactions:** Which settings change each other:

| Pair | Effect | Rule |
| --- | --- | --- |
| $T$ before top-p or min-p | Higher $T$ lets more tokens through | Fix $T$ first, then tune the filter |
| $T$ after the filters (llama.cpp) | The set is chosen at $T = 1$, and $T$ only reweights it | High $T$ is less risky, but not comparable |
| Top-k with top-p or min-p | A token must pass every filter | Ablate one at a time |
| Min-p before top-p (vLLM) or after (HF) | Dropping the tail first renormalizes upward, so top-p keeps fewer | Re-tune when changing engine |
| Penalty before $T$ | A logit cut of $\beta$ becomes $\beta / T$ | Lower the penalty together with $T$ |
| $T = 0$ with filters | Filters are ignored; penalties, bias and grammar still apply | Switch penalties off for greedy evals |

**Key eq:** Repetition factor $\theta_{\mathrm{rep}} \gt 1$ first, then the additive penalties, then $T$. A presence penalty $\beta_{\mathrm{pres}}$ multiplies a seen token's odds by the last term:

$$
r(z) = \frac{z}{\theta_{\mathrm{rep}}} \ (z \gt 0) \quad \mathrm{or} \quad z \theta_{\mathrm{rep}} \ (z \le 0), \qquad z'_v = \frac{r(z_v) - \alpha_{\mathrm{freq}} \mathrm{count}(v) - \beta_{\mathrm{pres}} \mathbf{1}[v \in \mathrm{output}]}{T}, \qquad e^{-\beta_{\mathrm{pres}}/T}
$$

**Example:**

```python
import numpy as np
n = lambda p: p / p.sum(); T, K, TOP_P, MIN_P = 0.7, 40, 0.9, 0.1          # one request sent to three engines
p0 = np.array([.40, .22, .13, .08, .06, .045, .03, .02, .01, .005])        # next-token probabilities, sorted
F = {"T": lambda p: n(p ** (1 / T)), "k": lambda p: n(p * (np.arange(len(p)) < K)),
     "p": lambda p: n(p * (np.cumsum(p) - p < TOP_P)), "m": lambda p: n(p * (p >= MIN_P * p[0]))}
def run(order, p=p0):                                                      # tokens left, probability of the top token
    for s in order: p = F[s](p)
    return int((p > 0).sum()), round(float(p[0]), 3)
print({"HF": run("Tkpm"), "vLLM": run("Tmkp"), "llama.cpp": run("kpmT")})  # {'HF': (4, 0.579), 'vLLM': (3, 0.615), 'llama.cpp': (6, 0.544)}
print([round(float(np.exp(-1.0 / t)), 3) for t in (1.0, 0.5)])             # [0.368, 0.135]
```

**Gotchas & Edge Cases:**

- **Same settings, three candidate sets:** one request keeps 4 tokens in the Hugging Face order, 3 in vLLM's and 6 in llama.cpp's. Log the engine, its version and the full sampler stack with every eval ([Top-k, Top-p, and Min-p Sampling](../04_llm_training/decoding.md#top-k-top-p-and-min-p-sampling)).
- **Unset is not off:** Hugging Face cuts at top-k 50 as soon as it samples, llama.cpp ships with four active settings, and all three engines let the checkpoint supply its own defaults. Send every field explicitly.
- **Low temperature multiplies penalties:** a presence penalty of 1.0 cuts a token's odds to 0.368 at $T = 1$ and to 0.135 at $T = 0.5$. A penalty tuned for chat is far stronger in a low-temperature extraction call.
- **Zero temperature still runs the penalties:** at $T = 0$ the filters drop out but logit edits stay, so a benchmark with `repetition_penalty=1.1` is not greedy. vLLM 0.36 also raises any $T$ between 0 and 0.01 to 0.01, so only an exact 0 means greedy.
- **Penalty fields differ by engine:** Hugging Face `generate` has no native presence/frequency penalty arguments; its repetition penalty can include prompt tokens, while vLLM's presence/frequency penalties count generated output. This can suppress RAG citations when repetition penalty is enabled ([RAG Evaluation and Faithfulness Metrics](../09_evaluation/gen_retrieval_metrics.md#rag-evaluation-and-faithfulness-metrics)).
- **Rollouts and trainer must share one sampler:** sampling at $T = 0.7$ and scoring at $T = 1$ clips 56% of tokens before the first update ([LLM RL Optimizer Settings and Training Diagnostics](../07_rl_for_llms/policy_optimization.md#llm-rl-optimizer-settings-and-training-diagnostics)).
- **The best temperature depends on k:** a chat preset is tuned for one answer. The Codex paper found 0.2 best for pass@1 and 0.8 for pass@100 with its 679M model, so sweep $T$ at the $N$ you will run.
- **Sampling temperature is not calibration temperature:** the first trades variety for safety, the second is fitted on validation loss to fix overconfidence ([Calibration, Brier Score, and ECE](../01_classic_ml/metrics.md#calibration-brier-score-and-ece)). Changing one does not set the other.

**See:** [Top-k, Top-p, and Min-p Sampling](../04_llm_training/decoding.md#top-k-top-p-and-min-p-sampling) · [Repetition Penalties and Contrastive Decoding](../04_llm_training/decoding.md#repetition-penalties-and-contrastive-decoding) · [Chain-of-Thought and Self-Consistency](../04_llm_training/prompting.md#chain-of-thought-and-self-consistency) · [Reasoning Model Paradigm and Thinking Tokens](../08_reasoning/reasoning_models.md#reasoning-model-paradigm-and-thinking-tokens) · [Hallucination Taxonomy and Causes](../04_llm_training/hallucination_safety.md#hallucination-taxonomy-and-causes) · [PyTorch, NumPy, and Systems API Traps](notation_glossary.md#pytorch-numpy-and-systems-api-traps) · **Learn more:** [Min-p sampling](https://arxiv.org/abs/2407.01082) · [QwQ-32B model card](https://huggingface.co/Qwen/QwQ-32B) · [Codex and HumanEval](https://arxiv.org/abs/2107.03374) · [HF generation strategies](https://huggingface.co/docs/transformers/en/generation_strategies)

---

### Structured and Grammar-Guided Decoding Tradeoffs

**What:** Structured decoding keeps output inside a formal language by setting the logits of illegal tokens to $-\infty$ at every step. A finite-state machine covers flat patterns, a pushdown parser covers nested grammars, and JSON Schema compiles to either. Finished outputs are guaranteed to parse, not to be true.

**Why/When:** Tool calls, extraction, API responses, SQL and anything else a program parses. Skip it when a person is the only reader.

**Quick Reference:** From no guarantee to full schema adherence:

| Approach | Guarantee | Covers | Cost per step | Setup | Typical failure |
| --- | --- | --- | --- | --- | --- |
| Prompt plus parser | None | Anything | None | None | Code fences, preambles, missing fields |
| JSON mode | Valid JSON, not your schema | JSON | Small | None | Wrong keys or types |
| Validate and retry | Checked result or an error | Any rule you can code, including meaning | None | None | Expected $1/p$ calls at pass rate $p$ |
| Forced choice | One of the listed labels | Enums | Mask over a label trie | None | Favours labels with a likely first token |
| Regex to finite-state index (Outlines) | Regular language | Flat JSON, dates, IDs | Table lookup | Walk of states times vocabulary | Cannot count nested brackets |
| Grammar to context-free parser (XGrammar, llguidance) | Context-free language | Nested JSON, SQL-like code | Mask that depends on the stack | Grammar compile | Rules about meaning, such as declared names |
| JSON Schema, strict mode | Keys, types, enums, required fields | A supported subset | As the grammar | About 1–5 s on first use, cache by schema hash | Unsupported keywords rejected or ignored |

**Token traps:** The model emits tokens, the grammar speaks characters:

| Trap | Example | Fix |
| --- | --- | --- |
| One token, several symbols | `"},` ends a string, closes an object and adds a comma | Walk every character of the token through the automaton |
| Legal start, illegal rest | `07` begins like the valid number `0` | Precompute the legal tokens for each state |
| Byte-level pieces | A token holds half of a UTF-8 character | Run the automaton on bytes |
| Prompt seam | A prompt ending in `{` blocks the usual merged token `{"` | End the prompt before the merge point |
| End token | EOS inside an open object, or never allowed | Allow EOS in accepting states only |
| Free whitespace | Endless spaces between fields | Bound it, for example `disable_any_whitespace` in vLLM |
| Thinking block | The mask forbids `<think>` | Start the grammar after the reasoning ends |

**Engine notes:** Behaviour that changes results, as of 2026-12:

| Engine | Where the mask acts | Watch for |
| --- | --- | --- |
| vLLM 0.36 | Before penalties, $T$ and filters | `structured_outputs` replaced `guided_json`, which was removed in 0.12; with a reasoning parser, thinking stays unconstrained by default |
| llama.cpp | After the draw: an illegal token triggers a masked redraw | Equals masking first unless truncation filters are on |
| OpenAI strict mode | Server side | Needs `additionalProperties: false` and every field listed as required |

**Key eq:** Legal tokens $M_t$, retained mass $Z_t$, valid strings $\mathcal{L}$. Masking step by step favours strings that passed through low $Z_t$, and the product of the $Z_t$ is the weight that undoes it:

$$
q(v \mid x_{\lt t}) = \frac{P_\theta(v \mid x_{\lt t}) \ \mathbf{1}[v \in M_t]}{Z_t}, \qquad Z_t = \sum_{u \in M_t} P_\theta(u \mid x_{\lt t}), \qquad \frac{P_\theta(y \mid y \in \mathcal{L})}{q(y)} = \frac{\prod_t Z_t(y)}{P_\theta(\mathcal{L})}
$$

**Example:**

```python
D = {0: {"-": 1, "0": 2}, 1: {"0": 2}, 2: {}, 3: {"0": 3}}                 # integers without leading zeros: start, sign, zero, digits
for s in (0, 1, 3): D[s] |= {c: 3 for c in "123456789"}
def walk(s, token):                                                        # follow every character of a multi-character token
    for c in token: s = D[s].get(c) if s is not None else None
    return s
vocab = ["-", "0", "7", "07", "70", "-4", "4-"]
print({s: [t for t in vocab if walk(s, t) is not None] + ["EOS"] * (s in (2, 3)) for s in D})
# {0: ['-', '0', '7', '70', '-4'], 1: ['0', '7', '70'], 2: ['EOS'], 3: ['0', '7', '07', '70', 'EOS']}
P = {"a": (0.9, 0.1), "b": (0.1, 1.0)}                                     # P(first token), P(the rest is valid given it)
Z = sum(p * ok for p, ok in P.values())                                    # masking keeps a at 0.9, exact conditioning does not
print(round(Z, 2), {k: round(p * ok / Z, 3) for k, (p, ok) in P.items()})  # 0.19 {'a': 0.474, 'b': 0.526}
```

**Gotchas & Edge Cases:**

- **Mask first, truncate second:** if top-p runs before the mask, every legal token can already be gone, and a row of $-\infty$ becomes NaN after the softmax ([Constrained and Grammar-Guided Decoding](../04_llm_training/decoding.md#constrained-and-grammar-guided-decoding)).
- **Masking is not conditioning:** the example picks `a` 90% of the time, although only 47.4% of the model's valid mass starts with it. To correct for this, draw several outputs and reweight each by $\prod_t Z_t$, or let a verifier choose.
- **Low retained mass is an alarm:** a small $Z_t$ means the model wanted to write something else. Log it, put the schema in the prompt, and prefer key names the model would choose itself ([Structured Output Prompting](../04_llm_training/prompting.md#structured-output-prompting)).
- **Answer-first schemas remove the reasoning:** if `answer` is the first field, the model commits before it has computed anything. Put a reasoning field first, or let the model think before the grammar starts.
- **Valid is not correct:** a mask accepts the well-formed ID of the wrong customer. Check ranges, ownership and references in code ([Tool Integration, Schemas, and Error Recovery](../10_agentic_ai/harness_loops.md#tool-integration-schemas-and-error-recovery)), and note that `isinstance(True, int)` is `True` in Python.
- **The length limit still breaks JSON:** a reply cut at `max_tokens` is an open object. Check the finish reason before parsing and reserve tokens for the closing brackets.
- **Drafts and beams need their own parser state:** every draft position needs its own mask, and the parser must roll back to the last accepted token after a rejection ([Speculative Decoding in Production Serving](../05_llm_systems/speculative_decoding.md#speculative-decoding-in-production-serving)).
- **Penalties fight the grammar:** quotes, braces and keys repeat by design, so a penalty makes closing an object less likely than adding one more field. Set `repetition_penalty=1.0` and both additive penalties to 0.
- **Tool-call scores hide the mask:** a model that is strict-decoded in one harness and free-running in another gets different scores. Report whether arguments were constrained ([Trajectory Efficiency and Tool-Use Accuracy](../09_evaluation/agentic_metrics.md#trajectory-efficiency-and-tool-use-accuracy)).

**See:** [Constrained and Grammar-Guided Decoding](../04_llm_training/decoding.md#constrained-and-grammar-guided-decoding) · [Structured Output Prompting](../04_llm_training/prompting.md#structured-output-prompting) · [Tokenization Failure Modes](../03_transformers/tokenization.md#tokenization-failure-modes) · [Special Tokens and Chat Templates](../03_transformers/tokenization.md#special-tokens-and-chat-templates) · [Conditional Probability and Independence](../00_math/probability_stats.md#conditional-probability-and-independence) · [RAG, Agentic Systems, and Evaluation Failures](failure_modes_fixes.md#rag-agentic-systems-and-evaluation-failures) · **Learn more:** [Outlines](https://github.com/dottxt-ai/outlines) · [OpenAI Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs) · [Finite-state machine](https://en.wikipedia.org/wiki/Finite-state_machine)

---

### Speculative, Tree, and Parallel Non-Autoregressive Decoding

**What:** Speculative decoding drafts $K$ tokens cheaply and checks them in one target pass, which keeps the target's distribution exactly. Drafts come from a small model, extra heads, repeated n-grams or a small diffusion model. Full diffusion language models instead denoise whole blocks and sample from a different model.

**Why/When:** Cutting latency while the target is limited by memory bandwidth, as in chat, agents and small batches. Under heavy load, shorten the drafts or switch them off.

**Quick Reference:** Where drafts come from. $c$ is the cost of one draft step relative to a target pass, and HG marks figures from the wiki's source book:

| Method | Draft source | Extra memory | Reported gain | Lossless? | Best for | Breaks when |
| --- | --- | --- | --- | --- | --- | --- |
| Draft model | Small LM with the same tokenizer | 16 GB for 8B in BF16, plus its own KV | Depends on the pair | Yes | A small sibling exists | Second prefill delays the first token |
| Medusa | Independent heads on $h_t$ | 131M parameters per head at $d = 4096$, $V = 32000$ | About 0.6 acceptance (HG) | Greedy yes, typical acceptance no | Retrofit on a frozen model | Later heads cannot see earlier drafts |
| EAGLE | Small autoregressive decoder on hidden states | Small, reuses the LM head | About 0.8 acceptance (HG) | Yes | General chat | Large trees under load: EAGLE-3 with 60 draft tokens runs at 0.5–0.6x at 32 users (Llama-3.1-8B, per the DFlash paper) |
| MTP | Modules trained with the model | Ships in the checkpoint | 85–90% on the second token (DeepSeek-V3, vendor report, 2024) | Yes | Models that include it | Heads left behind by fine-tuning |
| N-gram, prompt lookup | Earlier text with the same last tokens | None | $c \approx 0$; 1.5–2x on repetitive output (HG) | Yes | Code edits, RAG, extraction | Open-ended text |
| Tree verification | Several branches, ancestor-only mask | KV slot per node | More accepted tokens per pass | Greedy, or with recursive rejection | Uncertain next tokens | Nodes push the pass over the ridge |
| DFlash (ICML 2026, as of 2026-12) | Small diffusion model, up to 16 tokens per pass | Drafter plus its KV | 4.86x average, 2.75x on chat (Qwen3-8B) | Yes | Long drafts | Contexts beyond its training length |

**Diffusion language models:** Snapshot as of 2026-12:

| System | Status | Decoding | Speed | Quality | Limit |
| --- | --- | --- | --- | --- | --- |
| DiffusionGemma | Vendor report, July 2026 | 256-token blocks, about 12 passes each, finished blocks cached | 1,456 tokens/s on one H100, 7.1x its AR twin and 4.8x the twin with MTP | AIME 2026: 69.1%, against 84.2% for the same weights in AR mode | Lead over AR with MTP falls from 4.11x at 1 user to 1.35x at 16 |
| LLaDA 8B | Peer-reviewed, NeurIPS 2025 (arXiv v3, October 2025) | Iterative whole-sequence denoising with bidirectional context | No KV cache | Competitive with LLaMA3 8B Base (authors' claim) | Reply length fixed in advance; revealed tokens final |
| DFlash as drafter | Peer-reviewed, ICML 2026 (arXiv v2, May 2026) | Diffusion drafts; AR target verifies | Qwen3-8B MATH-500 on SGLang/FA4, one B200: 5.1x at concurrency 1 and 2.8x at 32 | Same output distribution as target | Base Qwen3.5-27B DFlash drafter on HotpotQA: accepted length falls from 4.91 at 4K to 3.61 at 16K context |

**Key eq:** Target $p$, draft $q$, acceptance $\alpha_{\mathrm{acc}}$, batch $B$, parameters $\Psi$ in BF16, bandwidth $\mathrm{BW}$, peak $F$. A diffusion reply of $n$ tokens in $m$ blocks with $S_j$ passes each yields TPF tokens per pass:

$$
\alpha_{\mathrm{acc}} = \sum_x \min(p(x), q(x)), \qquad \mathbb{E}[\mathrm{tokens}] = \sum_{i=0}^{K} \alpha_{\mathrm{acc}}^i = \frac{1 - \alpha_{\mathrm{acc}}^{K+1}}{1 - \alpha_{\mathrm{acc}}} \ (\text{or } K + 1 \text{ at } \alpha_{\mathrm{acc}} = 1), \qquad p_{\mathrm{res}}(x) \propto \max(0, p(x) - q(x))
$$

$$
\mathrm{speedup}(B) = \frac{\mathbb{E}[\mathrm{tokens}] \ t(B)}{t(B(K+1)) + K c \ t(B)}, \qquad t(n) = \max\left( \frac{2\Psi}{\mathrm{BW}}, \frac{2 \Psi n}{F} \right), \qquad \mathrm{TPF} = \frac{n}{\sum_{j=1}^{m} S_j + m - 1}
$$

**Example:**

```python
a, c, psi, BW, F = 0.8, 0.05, 70e9, 3.35e12, 990e12                        # acceptance, draft cost, parameters, H100 bandwidth and peak
tok = lambda K: (1 - a ** (K + 1)) / (1 - a)                               # expected tokens per target pass
t = lambda n: max(2 * psi / BW, 2 * psi * n / F)                           # a pass over n tokens: read the weights or do the FLOPs
speed = lambda K, B: tok(K) * t(B) / (t(B * (K + 1)) + K * c * t(B))       # printed next as batch: (best speedup, its K)
print({B: max((round(speed(K, B), 2), K) for K in range(13)) for B in (1, 64, 128, 256, 512)})
# {1: (3.09, 8), 64: (2.62, 4), 128: (1.74, 2), 256: (1.01, 1), 512: (1.0, 0)}
ridge = F / BW                                                             # tokens per pass, then the batch that fills it
print(round(ridge, 1), [round(ridge / width, 1) for width in (5, 22)])     # 295.5 [59.1, 13.4]
p, q = [.6, .3, .1], [.5, .2, .3]                                          # acceptance when the draft is sampled, then when it is greedy
print(round(sum(map(min, p, q)), 2), p[q.index(max(q))])                   # 0.8 0.6
```

**Gotchas & Edge Cases:**

- **Tune the draft length to load:** in the roofline model above, the best $K$ falls from 8 at batch 1 to 4, 2, 1 and finally 0 at batch 512. A fixed $K = 4$ already loses speed at batch 256 (0.742x in [Speculative Decoding in Production Serving](../05_llm_systems/speculative_decoding.md#speculative-decoding-in-production-serving)).
- **Trees hit the ridge early:** a $K = 4$ chain fills the H100 ridge near batch 59, but a top-[3, 2, 2] tree with 21 nodes plus the current token does so near batch 13. Position ids must follow depth, not the flattened index ([N-Gram, Prompt Lookup, and Tree Verification](../05_llm_systems/speculative_decoding.md#n-gram-prompt-lookup-and-tree-verification)).
- **Compare final distributions:** $p$ and $q$ must be taken after temperature, filters, penalties and grammar masks. Resampling a rejected token from $p$ instead of the residual also breaks exactness.
- **Greedy drafts are lossless but accepted less:** when the draft is an argmax, acceptance is the target's probability of that token, 0.6 here instead of 0.8. vLLM drafts greedily by default (as of 2026-12), so the gain shrinks as the request's temperature rises.
- **A lossy verifier hides behind the same flag:** Medusa's typical acceptance and vLLM's `fly` verifier (as of 2026-12) trade exactness for speed. Rerun evals before enabling them, and keep them out of RL rollouts.
- **Rejected tokens must be undone:** a KV cache can be cut back, but a recurrent state has already absorbed them. Kimi K3 (vendor report, July 2026) stores each draft token's projected input and rebuilds the state from the accepted ones ([Native Sparse Attention and Sub-Quadratic Long-Context Backbones](../17_frontier/architectures_efficiency.md#native-sparse-attention-and-sub-quadratic-long-context-backbones), as of 2026-12).
- **Drafters go stale silently:** fine-tuning, quantization or an RL weight sync moves the target away from its drafter, and vLLM's level-2 sleep discards draft weights unless they are preserved by name ([Weight Synchronization and Sleep-Mode Offloading](../07_rl_for_llms/rl_training_systems.md#weight-synchronization-and-sleep-mode-offloading)). Alert on acceptance.
- **Tokens revealed together ignore each other:** a masked diffusion model predicts each position separately. Two tokens that must match, with two equally likely values, disagree half of the time when revealed in one step, even with perfect predictions ([Discrete Flow Matching and Masked Diffusion](../11_generative_models/flow_matching.md#discrete-flow-matching-and-masked-diffusion)).
- **Sparse and quantized targets shift the ridge:** 4-bit weights are read four times faster but need the same FLOPs, so the decline for $K = 4$ starts near batch 15 instead of 59. In an MoE, a wide pass also wakes more experts: about 84 per layer for 256 tokens in DiffusionGemma (vendor report, July 2026, as of 2026-12), against 8 for one.

**See:** [Lossless Speculative Decoding and Rejection Sampling](../05_llm_systems/speculative_decoding.md#lossless-speculative-decoding-and-rejection-sampling) · [Acceptance Rate and Speedup Analysis](../05_llm_systems/speculative_decoding.md#acceptance-rate-and-speedup-analysis) · [Draft Models, Medusa, EAGLE, and MTP](../05_llm_systems/speculative_decoding.md#draft-models-medusa-eagle-and-mtp) · [Multi-Token Prediction Heads](../03_transformers/prediction_heads.md#multi-token-prediction-heads) · [Diffusion Language Models and Non-Autoregressive Parallel Decoding](../17_frontier/architectures_efficiency.md#diffusion-language-models-and-non-autoregressive-parallel-decoding) · [KV Cache Sizing, Roofline Intensity, and Serving Throughput](memory_parallelism_formulas.md#kv-cache-sizing-roofline-intensity-and-serving-throughput) · **Learn more:** [Speculative decoding (Leviathan et al.)](https://arxiv.org/abs/2211.17192) · [Medusa](https://arxiv.org/abs/2401.10774) · [EAGLE](https://arxiv.org/abs/2401.15077) · [vLLM speculative decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/) · [DiffusionGemma](https://arxiv.org/abs/2608.00146) · [LLaDA](https://arxiv.org/abs/2502.09992) · [DFlash](https://arxiv.org/abs/2602.06036)

---

### Test-Time Search, Voting, and Diversity Budgets

**What:** Test-time search spends extra tokens on several attempts, steps or revisions, and a selector keeps one. The chance that some attempt is right rises as $1 - (1 - p)^N$. The accuracy you return is capped by the selector, so verifier quality and sample diversity matter more than $N$.

**Why/When:** Math, code and agent tasks where checking is cheaper than solving, and any choice of $N$, beam width or thinking budget under a token or latency limit.

**Quick Reference:** Solve rate $p$, samples $N$, beam width $k$, branching $b$, depth $d$:

| Method | Selector | Compute | Latency | Works when | Fails when |
| --- | --- | --- | --- | --- | --- |
| Best-of-N | Verifier or reward model | $N$ samples, $N$ scores | Parallel | The check is exact | A learned scorer is searched for its errors |
| Weighted Best-of-N | Scores summed per answer | As Best-of-N | Parallel | Scores are calibrated and non-negative | Raw logits below 0 punish extra votes |
| Majority vote | Most common final answer | $N$ samples | Parallel | The right answer is the most common one | The model shares one misconception |
| PRM-guided beam | Top $k$ prefixes per step | $2 k b d$ calls | One round per depth | Bad steps show early | The step scorer is noisy or off-domain |
| MCTS, tree of thoughts | Visit counts and backed-up values | Many expansions | One round per depth | Formal moves with an exact end check | Free text with unbounded branching |
| Self-refinement | The model's own critique | 2 calls per round | Sequential | Constrained writing | It approves its own wrong math |
| Verifier loop | Tests, compiler, proof checker | 1 rewrite and 1 check per round | Sequential | Errors can be observed | Visible tests get special-cased |
| Longer thinking | None, one chain | More output tokens | Sequential | One attempt needs more steps | Overthinking, or truncation before the answer |
| Recursive reading, RLM (preprint, as of 2026-12) | Code over the input, optional sub-calls | Low median, long tail | Sequential | Input exceeds the window | Input fits, where the plain model often wins |

**Budget formulas:** Values use $p = 0.3$ unless noted, with $n$ trials, $c$ successes and token budget $M$ at decode speed $v$:

| Quantity | Formula | Example |
| --- | --- | --- |
| `pass@k`, at least one of $k$ | $1 - \binom{n-c}{k} / \binom{n}{k}$ | 0.9996 for 14 of 20 at $k = 5$ |
| `pass^k`, all $k$ | $\binom{c}{k} / \binom{n}{k}$ | 0.129 for the same 14 of 20 |
| Samples for 95% coverage | $\lceil \ln 0.05 / \ln(1 - p) \rceil$ | 9, or 299 at $p = 0.01$ |
| Accuracy cap $A_{\mathrm{pass}}$ of a verifier | $p \mathrm{TPR} / (p \mathrm{TPR} + (1 - p) \mathrm{FPR})$ | 0.891 at TPR 0.95, FPR 0.05 |
| Drift of Best-of-N | $\ln N - \frac{N-1}{N}$ nats without ties | 1.835 at $N = 16$; a pass/fail check stops at $\ln(1/p) = 1.204$ |
| Latency of $N$ chains | $M / (N v)$ | 655 s for 1 chain, 41 s for 16, at 32,768 tokens and 50 tokens/s |
| KV held over time | About $M^2 / (2N)$ token-steps | 16 chains need 1/16 of one long chain |
| Blind revision, long run | $f / (f + b_r)$ | 0.345 at fix rate $f = 0.2$, break rate $b_r = 0.38$ |
| Cost per success | $C / p$, if failures are detected | 0.40 at 0.20 per run and 50%; 0.33 at 0.30 per run and 90% |

**Budget playbook:** What to buy first:

| Extra compute | Exact checker | No checker |
| --- | --- | --- |
| 2–4x | Resample until the first pass | 2–4 short samples, escalate only on disagreement |
| 8–64x | Best-of-N with higher $T$, stop early | Vote on normalized answers, odd $N$ |
| Above 100x | Coverage still grows, slowly | Votes and learned scorers have flattened, so improve the selector |

**Key eq:** Draws are independent, and the verifier passes right answers at rate TPR and wrong ones at rate FPR. $A_{\mathrm{pass}}$ is the accuracy of a random passing sample, and $P_{\mathrm{maj}}$ assumes that all wrong answers agree:

$$
P(\mathrm{any \ right}) = 1 - (1 - p)^N, \qquad A_{\mathrm{pass}} = \frac{p \ \mathrm{TPR}}{p \ \mathrm{TPR} + (1 - p) \ \mathrm{FPR}}, \qquad P_{\mathrm{maj}} = \sum_{m \gt N/2} \binom{N}{m} p^m (1 - p)^{N - m}
$$

**Example:**

```python
from math import ceil, comb, log
p, tpr, fpr = 0.3, 0.95, 0.05                                              # solve rate, verifier pass rate on right and on wrong answers
def select(N):                                                             # coverage, verifier pick, strict majority (all errors agree)
    right, wrong = p * tpr, (1 - p) * fpr; none = (1 - right - wrong) ** N
    pick = (1 - none) * right / (right + wrong) + none * p * (1 - tpr) / (1 - right - wrong)
    vote = sum(comb(N, m) * p**m * (1 - p)**(N - m) for m in range(N // 2 + 1, N + 1))
    return tuple(round(x, 3) for x in (1 - (1 - p)**N, pick, vote))
print({N: select(N) for N in (1, 5, 25)})                                  # {1: (0.3, 0.3, 0.3), 5: (0.832, 0.764, 0.163), 25: (1.0, 0.891, 0.017)}
print([ceil(log(0.05) / log(1 - rate)) for rate in (0.3, 0.01)])           # [9, 299]
n, c, k = 20, 14, 5
print(round(1 - comb(n - c, k) / comb(n, k), 4), round(comb(c, k) / comb(n, k), 3))    # 0.9996 0.129
```

**Gotchas & Edge Cases:**

- **Coverage is not accuracy:** with 25 samples a right answer is almost always among them, yet the noisy verifier returns it 89.1% of the time and the vote 1.7%. Report the accuracy of what you ship, not the chance that a right answer exists.
- **A small false-pass rate sets the ceiling:** $A_{\mathrm{pass}}$ does not depend on $N$. At a solve rate of 1%, even a verifier that passes only 2% of wrong answers is right just 33.6% of the time ([Best-of-N Sampling and Majority Voting](../08_reasoning/test_time_scaling.md#best-of-n-sampling-and-majority-voting)).
- **`pass@k` and `pass^k` point in opposite directions:** 14 of 20 successes give 0.9996 and 0.129 at $k = 5$. Use the first when a checker picks the winner, and the second when every user gets one try ([Pass@k vs Pass^k Reliability Metrics](../09_evaluation/agentic_metrics.md#passk-vs-passk-reliability-metrics)).
- **Voting can get worse with N:** if all wrong samples agree and $p \lt 0.5$, each extra vote lowers accuracy. Normalize answers first, so that `1/2` and `0.5` count as one, and treat low agreement as a reason to escalate.
- **Learned scorers peak, then reverse:** larger $N$ searches for reward-model errors, so the proxy score rises while true quality falls ([Reward Overoptimization and Goodhart Dynamics](../07_rl_for_llms/reward_models.md#reward-overoptimization-and-goodhart-dynamics)). Hold out a second judge to find the peak.
- **Low diversity wastes the budget:** the formulas assume independent draws. Zero temperature, a shared seed or a mode-collapsed RLHF model returns near-copies, so count distinct final answers, not distinct strings.
- **Search inherits the scorer's noise:** with the same 48 generated steps, a simulated beam solves 0.99 with a perfect step scorer and 0.22 with a very noisy one ([PRM-Guided Beam Search and MCTS](../08_reasoning/test_time_scaling.md#prm-guided-beam-search-and-mcts)). Measure step accuracy before building the search.
- **Blind revision erases right answers:** with a 20% fix rate and a 38% break rate, accuracy drifts to 0.345 from any start. Keep every draft and stop at the first verified pass.
- **Share the prefill, budget the KV:** $N$ samples can reuse one cached prompt, but each keeps its own decode cache, and appending to a shared block needs copy-on-write ([PagedAttention and Virtual KV Blocks](../05_llm_systems/inference_serving.md#pagedattention-and-virtual-kv-blocks)). Compare methods at equal tokens, not at equal wall-clock time.

**See:** [Parallel vs Sequential Test-Time Compute](../08_reasoning/test_time_scaling.md#parallel-vs-sequential-test-time-compute) · [Iterative Self-Refinement and Verifier Loops](../08_reasoning/test_time_scaling.md#iterative-self-refinement-and-verifier-loops) · [Inference-Time Compute Scaling Laws and Allocation](../08_reasoning/test_time_scaling.md#inference-time-compute-scaling-laws-and-allocation) · [Sampling Diversity and Best-of-N Link](../04_llm_training/decoding.md#sampling-diversity-and-best-of-n-link) · [Recursive Test-Time Scaling, Latent Reasoning, and Meta-Search](../17_frontier/reasoning_agents.md#recursive-test-time-scaling-latent-reasoning-and-meta-search) · [RL, Alignment, and Preference Optimization Equations](equations.md#rl-alignment-and-preference-optimization-equations) · **Learn more:** [Large Language Monkeys](https://arxiv.org/abs/2407.21787) · [Scaling LLM Test-Time Compute Optimally](https://arxiv.org/abs/2408.03314) · [Self-Consistency](https://arxiv.org/abs/2203.11171) · [Tree of Thoughts](https://arxiv.org/abs/2305.10601) · [Recursive Language Models](https://arxiv.org/abs/2512.24601)
