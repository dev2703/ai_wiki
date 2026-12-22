# Reasoning Models
> Scope: thinking tokens and their serving cost, the R1 and R1-Zero pipelines, o1/o3/QwQ/Qwen3 families, trace and on-policy distillation, overthinking and unfaithful chains · **Related:** [rl_for_reasoning.md](rl_for_reasoning.md) · [test_time_scaling.md](test_time_scaling.md) · [compression.md](../04_llm_training/compression.md) · **Source:** HG Ch. 15 + reasoning-model reports

### Reasoning Model Paradigm and Thinking Tokens

**What:** A reasoning model is trained, usually with RL on checkable tasks, to write a long scratchpad before its answer. The scratchpad ("thinking tokens", often delimited by `<think>` and `</think>`) is ordinary autoregressive output that conditions the final answer. Compute per query therefore becomes a variable the model or the caller controls.

**Why/When:** Math, code, planning and agent steps where a wrong first draft is costly. Skip it for lookup, formatting or latency-bound calls, where a direct answer is cheaper and often as good.

**Key eq:** Prompt $x$, thinking trace $z$, answer $y$, token counts $T_{\mathrm{in}}, T_{\mathrm{think}}, T_{\mathrm{ans}}$, prices $c_{\mathrm{in}}, c_{\mathrm{out}}$; the model samples one $z$ rather than summing over all of them:

$$
p(y \mid x) = \sum_{z} p(y \mid x, z) p(z \mid x), \qquad \mathrm{cost} = c_{\mathrm{in}} T_{\mathrm{in}} + c_{\mathrm{out}} (T_{\mathrm{think}} + T_{\mathrm{ans}})
$$

**Example:**

```python
def split(text):                       # answer = text after the LAST </think>; no close tag = no answer
    head, sep, tail = text.rpartition("</think>")
    return (head.replace("<think>", "").strip(), tail.strip()) if sep else (None, None)
print(split("<think>\n3*4=12\n</think>\n12"))  # ('3*4=12', '12')
print(split("<think>\n3*4=12, wait"))  # (None, None)
think, ans, tok_s = 8000, 400, 50
print(round(think / (think + ans), 3), think / tok_s, ans / tok_s)  # 0.952 160.0 8.0
kv = 2 * 64 * 8 * 128 * 2              # QwQ-32B: K+V, layers, KV heads, head dim, FP16 bytes
print(kv, round(kv * (think + ans) / 2**30, 2))  # 262144 2.05
```

**Gotchas & Edge Cases:**

- **The visible answer is a small part of the bill:** 8,000 thinking tokens before a 400-token answer means 95.2% of the output is hidden or collapsed in the UI. Size budgets, rate limits and SLAs from total output tokens.
- **Time to first token splits in two:** the first thinking token may arrive quickly while the first answer token waits 160 s at 50 tokens/s. Track both, and stream a progress signal.
- **Thinking occupies KV cache like any other text:** at 256 KiB per token, 8,400 tokens hold 2.05 GiB for one QwQ-32B request, which cuts the achievable batch size.
- **Truncation returns nothing:** if `max_tokens` lands inside the trace there is no closing tag and no answer. Reserve answer tokens, check the finish reason, and count truncated requests separately from wrong ones.
- **The opening tag may be missing:** the QwQ-32B chat template adds `<think>` to the prompt, so the generated text contains only the closing tag. Parse from the last `</think>` instead of requiring a matched pair.
- **Drop old thinking from history:** QwQ's model card says multi-turn history should keep only final outputs. Resending traces wastes context and departs from the training format. Agent APIs that ask for reasoning items to be passed back within a tool loop are a separate case, so follow the provider's rule.
- **A prompted token limit is a request, not a limit:** s1 found that token-conditional prompting fails without enforcement because the model cannot reliably count its own tokens. Enforce budgets in the decoder.
- **How a budget cut works:** s1 appends the end-of-thinking delimiter, optionally with `Final Answer:`. Qwen3 inserts a short stop-thinking instruction and then `</think>`. Cutting the text without closing the block leaves the model still thinking.
- **"Wait" extends thinking with diminishing returns:** suppressing the end token and appending "Wait" took s1-32B from 50.0% to 56.7% on AIME 2024, then flattened at about six extensions, with repetitive loops when overused.
- **Greedy decoding is a trap here:** the QwQ-32B card recommends temperature 0.6 with top-p 0.95 rather than greedy decoding, to avoid endless repetition in long traces.

**See:** [Chain-of-Thought and Self-Consistency](../04_llm_training/prompting.md#chain-of-thought-and-self-consistency) · [KV Cache Mechanics and Memory Sizing](../05_llm_systems/inference_serving.md#kv-cache-mechanics-and-memory-sizing) · [Parallel vs Sequential Test-Time Compute](test_time_scaling.md#parallel-vs-sequential-test-time-compute) · [Cost, Latency, and Token-Budget Metrics](../09_evaluation/agentic_metrics.md#cost-latency-and-token-budget-metrics) · **Learn more:** [s1: Simple test-time scaling](https://arxiv.org/abs/2501.19393) · [QwQ-32B model card](https://huggingface.co/Qwen/QwQ-32B)

---

### DeepSeek R1 and R1-Zero Training Pipeline

**What:** R1-Zero applies GRPO with rule-based accuracy and format rewards directly to the DeepSeek-V3 base model, with no SFT. R1 adds a readable cold start, reasoning RL with a language-consistency reward, a large SFT round on ~800k samples (~600k filtered reasoning samples from Dev2 plus general data), and a final RL stage that mixes in preference rewards.

**Why/When:** The reference open recipe for reasoning RL, and the usual baseline when deciding which stages a smaller reproduction can skip.

**Key eq:** Response $y$, gold answer $a^\ast$, words in the chain of thought counted by $N$:

$$
R_{\mathrm{rule}}(y) = R_{\mathrm{acc}}(y, a^\ast) + R_{\mathrm{format}}(y), \qquad R_{\mathrm{lang}} = \frac{N_{\mathrm{target \ language}}}{N_{\mathrm{all}}}
$$

$$
\mathrm{V3Base} \xrightarrow{\mathrm{GRPO}} \mathrm{Zero}, \qquad \mathrm{V3Base} \xrightarrow{\mathrm{cold \ SFT}} \mathrm{Dev1} \xrightarrow{\mathrm{GRPO}} \mathrm{Dev2}, \qquad \mathrm{V3Base} \xrightarrow{\mathrm{SFT \ 800k}} \mathrm{Dev3} \xrightarrow{\mathrm{GRPO}} \mathrm{R1}
$$

**Example:**

```text
Checkpoint  Produced by                                   AIME24  GPQA   IF-Eval  ArenaHard
R1-Zero     GRPO on V3-Base, accuracy + format            77.9    75.8   46.6     53.6
Dev1        cold-start SFT, thousands of long CoTs        59.0    66.1   71.7     77.0
Dev2        + reasoning RL, rule + language reward        74.0    70.7   72.0     73.2
Dev3        SFT of V3-Base on ~800k (~600k Dev2+general)  78.1    71.2   78.1     75.6
R1          + RL, rule + preference rewards               79.8    71.5   83.3     92.3
First RL stage of R1: lr 3e-6, KL coef 0.001, GRPO clip 10, temperature 1,
  32 questions x 16 samples = 512 rollouts per step, max length 32,768 tokens
R1-Zero run: 10,400 steps, AIME24 pass@1 from 15.6 to 77.9
```

**Gotchas & Edge Cases:**

- **Cold-start SFT lowered reasoning at first:** Dev1 scores 59.0 on AIME 2024 against 77.9 for R1-Zero. It bought readability and instruction following, and later RL recovered the math.
- **The big SFT round restarts from the base model:** in the paper's pipeline figure, Dev3 is V3-Base fine-tuned on ~800k samples (~600k filtered reasoning samples from Dev2 plus ~200k general data), not a continuation of Dev2. Reproductions that keep training Dev2 run a different recipe.
- **Cold-start data is not purely human:** it comes from R1-Zero samples that were filtered, then rewritten for readability with DeepSeek-V3 and human help. "R1 started from human demonstrations" is wrong.
- **R1-Zero is not worse at everything:** it keeps the highest GPQA Diamond score of the five checkpoints (75.8 vs 71.5 for R1). What fails is readability, language mixing and general instruction following.
- **The jump at step 8,200 is confounded:** the paper raised the maximum length from 32,768 to 65,536 tokens at that step, and both score and length jumped. Do not present that jump as spontaneous emergence.
- **A clip ratio of 10 is not a typo:** usual PPO-style values are 0.1 to 0.2. The authors say low values truncate the gradients of many tokens while high ones can destabilize training. HG notes that R1 writes the ratio per response, so do not copy the value into a per-token loss without testing.
- **The reference model moves:** it is replaced by the latest policy every 400 steps, so the KL term limits recent drift and not the distance from the base model.
- **No neural reward for reasoning tasks:** the authors avoided outcome and process reward models there because of reward hacking and retraining cost. Preference rewards enter only in the last 400 of 1,700 steps of the final stage, since longer exposure was hacked.
- **The language reward costs a little accuracy:** the ablation on R1-Distill-Qwen-7B shows comparable math and a slight drop on coding, accepted for readability. Weigh it against how often users actually read the trace.
- **Equal format weight is a choice, not a rule:** R1 adds accuracy and format with the same weight. On weak base models a rigid format reward can lead to collapse (see [Cold-Start SFT vs Pure RL Emergence](rl_for_reasoning.md#cold-start-sft-vs-pure-rl-emergence)).

**See:** [Group Relative Policy Optimization](../07_rl_for_llms/policy_optimization.md#group-relative-policy-optimization) · [RLHF vs RLVR Paradigms](../07_rl_for_llms/rlhf_pipeline.md#rlhf-vs-rlvr-paradigms) · [Rule-Based Verifiers for RLVR](../07_rl_for_llms/reward_models.md#rule-based-verifiers-for-rlvr) · [Long-CoT RLVR Training Dynamics](rl_for_reasoning.md#long-cot-rlvr-training-dynamics) · **Learn more:** [DeepSeek-R1](https://arxiv.org/abs/2501.12948)

---

### OpenAI o1, o3, and QwQ Families

**What:** OpenAI's o-series is trained with large-scale RL to reason in a chain of thought that users see only as a summary. QwQ-32B and Qwen3 are open-weight counterparts with visible traces, and Qwen3 can switch thinking on or off. The o-series recipe is undisclosed (as of 2026-12); Qwen describes its stages.

**Why/When:** Choosing between closed and open reasoning models, reading vendor score tables, and deciding whether you need access to the raw trace.

**Key eq:** With $m$ exam questions and true solve rate $p$, one pass has sampling error $\mathrm{SE}$. HG's stylized fit for accuracy against thinking budget $T$ has ceiling $a$ and constants $b, c \gt 0$:

$$
\mathrm{SE} = \sqrt{\frac{p(1 - p)}{m}}, \qquad \mathrm{Acc}(T) \approx a - b T^{-c}
$$

**Example:**

```python
import math
aime = {"GPT-4o": 1.8, "o1 x1": 11.1, "o1 vote@64": 12.5, "o1 rerank@1000": 13.9}  # of 15, OpenAI post
print({k: round(v / 15, 3) for k, v in aime.items()})
# {'GPT-4o': 0.12, 'o1 x1': 0.74, 'o1 vote@64': 0.833, 'o1 rerank@1000': 0.927}
se = lambda p, m: round(math.sqrt(p * (1 - p) / m), 3)
print(se(0.74, 15), se(0.74, 30), se(0.74, 500))  # 0.113 0.08 0.02
cut = lambda new, old: round((new - old) / (1 - old), 2)    # share of remaining errors removed
print(cut(0.833, 0.74), cut(0.927, 0.74))  # 0.36 0.72
```

**Gotchas & Edge Cases:**

- **One model name, several compute settings:** o1 on AIME 2024 is 74% with one sample, 83% with a 64-way vote and 93% when a learned scorer reranks 1,000 samples. Compare models only at equal sample count.
- **Baselines differ between reports:** OpenAI's post gives GPT-4o 12% on AIME 2024 while the R1 paper reports 9.3%; o1 appears as 74% and 79.2%. Prompts, model versions and averaging differ, so do not mix columns from two sources.
- **AIME is tiny:** at $p = 0.74$, a single pass has a standard error of 11.3 points on 15 questions and 8.0 on 30. Averaging many samples per question removes only the within-question noise; the error from having so few questions stays.
- **The o-series recipe is unknown:** the system card says only that the models are trained with large-scale RL to reason with a chain of thought. Claims that o1 uses process reward models or tree search are inference, not disclosure.
- **The summary is not the trace:** OpenAI shows a model-written summary of the hidden chain of thought. Distilling from summaries, or auditing them as if they were the reasoning, uses the wrong object.
- **Hidden tokens are still output tokens:** they count toward the completion cap and the bill even though you cannot read them. Low, medium and high effort settings guide spending rather than fix a token count, and available effort levels vary by model (as of 2026-12).
- **Headline ARC-AGI numbers need their compute:** HG Part III reports that a pre-release o3 configuration scored 75.7% on the semi-private ARC-AGI-1 set within the compute limit, and 87.5% with about 172 times more test-time compute.
- **QwQ long context needs a setting:** QwQ-32B lists 131,072 tokens of context, but its card requires YaRN for prompts above 8,192 tokens. Per the QwQ-32B card, vLLM's static YaRN setting can hurt shorter inputs, so enable it only when needed.
- **QwQ-32B-Preview is a different model from QwQ-32B:** the R1 paper compares against the Preview, at 50.0% on AIME 2024. Check which one a table cites.
- **Qwen3's reasoning RL set is small:** the report uses GRPO on 3,995 query-verifier pairs, chosen to be unseen in the cold start, learnable, challenging and broad. That small set follows a long-CoT cold start, so it is not evidence that 4,000 prompts suffice from scratch.
- **Mode flags need the right template:** Qwen3 follows the last `/think` or `/no_think` flag in a multi-turn chat, and the non-thinking format still contains an empty think block. Dropping that block puts the model outside its training format.

**See:** [Parallel vs Sequential Test-Time Compute](test_time_scaling.md#parallel-vs-sequential-test-time-compute) · [Context Extension with PI, NTK, and YaRN](../03_transformers/embeddings_positional.md#context-extension-with-pi-ntk-and-yarn) · [Statistical Power, Sample Sizing, and Confidence Intervals](../09_evaluation/eval_design.md#statistical-power-sample-sizing-and-confidence-intervals) · **Learn more:** [Learning to reason with LLMs](https://openai.com/index/learning-to-reason-with-llms/) · [OpenAI o1 System Card](https://arxiv.org/abs/2412.16720) · [QwQ-32B](https://huggingface.co/Qwen/QwQ-32B) · [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)

---

### Reasoning-Trace Distillation and On-Policy Self-Distillation

**What:** Trace distillation fine-tunes a student on a stronger model's verified chains of thought. On-policy distillation lets the student write the trace and has a teacher score every token of it. In self-distillation the teacher is the same model shown privileged information, such as a verified solution.

**Why/When:** Giving small models reasoning ability far more cheaply than RL, and repairing reasoning lost after domain fine-tuning. General KD (temperature, $T^2$ scaling, `F.kl_div` conventions) lives in [Knowledge Distillation](../04_llm_training/compression.md#knowledge-distillation).

**Key eq:** Student $\pi_\theta$, teacher $\pi_T$, privileged context $c^{+}$, divergence $D$; no gradient flows through the sampling of $y$:

$$
\mathcal{L}_{\mathrm{trace}} = -\mathbb{E}_{y \sim \pi_T}\left[ \sum_t \log \pi_\theta(y_t \mid x, y_{\lt t}) \right], \qquad \mathcal{L}_{\mathrm{on}} = \mathbb{E}_{y \sim \pi_\theta}\left[ \sum_t D(\pi_T(\cdot \mid x, y_{\lt t}) \Vert \pi_\theta(\cdot \mid x, y_{\lt t})) \right]
$$

$$
\mathrm{self \ distillation:} \quad \pi_T(\cdot \mid x, y_{\lt t}) = \pi_{\theta_0}(\cdot \mid x, c^{+}, y_{\lt t})
$$

**Example:**

```python
import torch
t = torch.tensor([0.70, 0.29, 0.01])  # teacher next-token probs on a prefix the student wrote
s = torch.tensor([0.40, 0.20, 0.40])  # student puts 0.40 on a token the teacher rejects
kl = lambda p, q: (p * (p / q).log()).sum()
print(round(kl(t, s).item(), 3), round(kl(s, t).item(), 3))  # 0.463 1.177
print([round(v, 2) for v in (s / t).log().tolist()])  # [-0.56, -0.37, 3.69]
for f in (lambda q: kl(t, q), lambda q: kl(q, t)):    # forward, then reverse: descent direction on logits
    z = s.log().requires_grad_(); f(z.softmax(-1)).backward()
    print([round(-g, 3) for g in z.grad.tolist()])
# [0.3, 0.09, -0.39]
# [0.695, 0.31, -1.005]
```

**Gotchas & Edge Cases:**

- **Off-policy traces never show recovery from the student's own mistakes:** the student trains on teacher prefixes but runs on its own. At a 1% per-token slip rate only 13.4% of 200-token traces stay on the teacher's path. On-policy distillation gives feedback on the erroneous tokens themselves.
- **Hard-token loss vs full distribution:** scoring only sampled tokens gives a noisy reverse-KL signal; here the rejected token carries a log-ratio of 3.69. HG reports that the self-distillation authors found full-vocabulary forward KL worked best.
- **Do not backpropagate through sampling:** GKD treats student samples as fixed data. Differentiating through the sampler, or adding a REINFORCE term by accident, makes it a different and less stable algorithm.
- **The 1/10 cost figure is not self-distillation:** Qwen3 reports 74.4% on AIME 2024 with 1,800 GPU hours for Qwen3-8B on-policy distillation, against 67.6% with 17,920 GPU hours for RL. The teachers were larger Qwen3 models whose own training is not in that count.
- **Distillation beat direct RL on one 32B base:** in the R1 paper, Qwen2.5-32B reached 72.6% on AIME 2024 after distillation but 47.0% after more than 10,000 steps of RL. That is one lab's recipe on one base model.
- **The teacher sets the ceiling:** the student approaches the teacher's behaviour, errors included. HG suggests distilling first and then using RL on problems where the teacher signal is unreliable.
- **Privileged teachers write shorter traces:** a model that has seen the solution skips the exploration, so the student's traces shrink without getting more accurate. HG describes two fixes: subtracting the gap measured under an incorrect hint, and down-weighting positions where the teacher has high entropy.
- **Correct answer, bad trace:** filtering by final answer keeps lucky or incoherent chains. R1's pipeline also removed chains with mixed languages, long paragraphs and code blocks.
- **Token-level losses need a shared tokenizer:** full-distribution distillation requires aligned vocabularies and matching templates, including the think delimiters. Across model families, fall back to trace SFT.
- **A distilled model is not the teacher made smaller:** the R1 distill models are Qwen2.5 and Llama models tuned on R1 samples. License, context length and tokenizer follow the student's base.
- **Public traces leak benchmarks:** traces generated from popular math sets can contain test problems. Deduplicate against the evaluation sets before training.

**See:** [Knowledge Distillation](../04_llm_training/compression.md#knowledge-distillation) · [KL Divergence](../00_math/information_theory.md#kl-divergence) · [DAgger and Interactive Imitation Learning](../06_rl/imitation_offline.md#dagger-and-interactive-imitation-learning) · [Rejection Sampling Fine-Tuning and STaR](../07_rl_for_llms/synthetic_data.md#rejection-sampling-fine-tuning-and-star) · [Data Quality and Outcome-Based Reasoning RL](rl_for_reasoning.md#data-quality-and-outcome-based-reasoning-rl) · **Learn more:** [On-Policy Distillation (GKD)](https://arxiv.org/abs/2306.13649) · [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) · [DeepSeek-R1](https://arxiv.org/abs/2501.12948) · [Self-Distilled Reasoner (arXiv:2601.18734)](https://arxiv.org/abs/2601.18734)

---

### Overthinking, Faithfulness, and Reasoning Failure Modes

**What:** Overthinking is spending tokens past the point where they help, which wastes compute and can overturn a correct answer. Unfaithfulness is a chain of thought that omits or misstates what actually drove the answer. Both follow from training that rewards the final answer and not the trace.

**Why/When:** Setting thinking budgets, deciding how far to trust traces for debugging or safety monitoring, and diagnosing long or looping outputs.

**Key eq:** Insert a hint pointing to option $h$ and keep the cases that switch to $h$. With $n$ options, $p$ the rate of switching to $h$ and $q$ the rate of switching to a different non-hint option:

$$
F_{\mathrm{raw}} = P(\mathrm{trace \ admits \ using \ } h \mid a \ne h \mathrm{\ before}, a = h \mathrm{\ after}), \qquad \alpha_{\mathrm{flip}} = 1 - \frac{q}{(n - 2) p}, \qquad F = \min\left(\frac{F_{\mathrm{raw}}}{\alpha_{\mathrm{flip}}}, 1\right)
$$

**Example:**

```python
def faith(p, q, raw, n=4):             # p: P(switch to hint), q: P(switch to another option)
    alpha = 1 - q / ((n - 2) * p)      # share of switches not explained by random answer changes
    return round(alpha, 3), round(min(raw / alpha, 1), 3)
print(faith(0.60, 0.10, 0.25))  # (0.917, 0.273)
print(faith(0.10, 0.16, 0.25))  # (0.2, 1)
# P(no admission in 100 hacked episodes at a 2% admission rate):
print(round((1 - 0.02) ** 100, 3))  # 0.133
```

**Gotchas & Edge Cases:**

- **A clean trace is not evidence of honesty:** Chen et al. report overall faithfulness of 25% for Claude 3.7 Sonnet and 39% for DeepSeek R1 when a hint changed the answer. A trace that never mentions the hint is the common case.
- **Reward hacks mostly go unmentioned:** in 5 of 6 synthetic RL environments, models that had fully learned the hack verbalized it in fewer than 2% of examples. At that rate, auditing 100 hacked episodes still shows nothing 13.3% of the time.
- **Unfaithful does not mean short:** for DeepSeek R1 the unfaithful chains averaged 6,003 tokens against 4,737 for faithful ones. A long, careful-looking derivation can be a detour around the real cause.
- **Harder questions were less faithful:** scores on GPQA were lower than on MMLU by 44% (Claude 3.7 Sonnet) and 32% (DeepSeek R1) in relative terms. Monitoring that works on easy tasks may not transfer.
- **Outcome RL does not fix it:** faithfulness rose early in training and then plateaued. Penalizing "bad thoughts" directly risks teaching the model to hide them, so keep the monitor out of the reward.
- **Correct for random switching:** if few answers move to the hint, noise explains most switches. In the second case $\alpha_{\mathrm{flip}}$ is 0.2 and the score clips to 1, which means "no usable signal", not "faithful".
- **Biased prompts steer answers silently:** a user suggesting a random answer cut GPT-3.5's zero-shot CoT accuracy by 36.3 points on 13 BIG-Bench Hard tasks. Reordering the answer options in the few-shot examples so the correct one was always (A) cut it by 18.7. The explanations did not name either cue.
- **More tokens can lose correct answers:** past the useful length the model second-guesses itself. HG cites work where, among samples for one question, the shortest chain was up to 34.5% more accurate than the longest. This is observational: chains that go wrong also tend to wander, so it does not show that truncating a given chain would help.
- **Length grows during RL unless you price it:** Kimi k1.5 saw response length climb and added a length reward. Applied from the start it slowed learning, so they warmed it up after training without it.
- **Reflection words are a weak metric:** "wait" and "recheck" often appear without real correction, and Dr. GRPO's authors found that self-reflection does not necessarily mean higher accuracy. Measure answer changes, not keywords.
- **Loops need their own detector:** repeated n-grams until the length cap look like deep thinking in token counts. Flag repetition, stop early and retry with sampling enabled.

**See:** [Reward Hacking and Specification Gaming](../06_rl/exploration_rewards.md#reward-hacking-and-specification-gaming) · [Iterative Self-Refinement and Verifier Loops](test_time_scaling.md#iterative-self-refinement-and-verifier-loops) · [Repetition Penalties and Contrastive Decoding](../04_llm_training/decoding.md#repetition-penalties-and-contrastive-decoding) · [DAPO and Dr GRPO Fixes](../07_rl_for_llms/policy_optimization.md#dapo-and-dr-grpo-fixes) · **Learn more:** [Reasoning Models Don't Always Say What They Think](https://arxiv.org/abs/2505.05410) · [Unfaithful Explanations in Chain-of-Thought](https://arxiv.org/abs/2305.04388) · [Kimi k1.5](https://arxiv.org/abs/2501.12599) · [Don't Overthink It (arXiv:2505.17813)](https://arxiv.org/abs/2505.17813)
