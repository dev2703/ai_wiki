# RL for Reasoning
> Scope: cold start vs zero RL, training dynamics on long chains, data difficulty and verifiability, training-compute vs test-compute trade-offs, harness learning at test time · **Related:** [reasoning_models.md](reasoning_models.md) · [test_time_scaling.md](test_time_scaling.md) · [policy_optimization.md](../07_rl_for_llms/policy_optimization.md) · **Source:** HG Ch. 15 + zero-RL literature

### Cold-Start SFT vs Pure RL Emergence

**What:** Pure (zero) RL starts from a base model and lets reward alone shape the reasoning. A cold start first fine-tunes on a small set of long, well-formatted chains so that early rollouts are parsable and sometimes correct. The choice trades readability and early signal against freedom to explore.

**Why/When:** Planning a reasoning RL run, especially below frontier scale, where a base model may earn almost no reward in its first thousand steps.

**Key eq:** A rollout is rewarded only if it is both parsable (probability $p_{\mathrm{fmt}}$) and correct (probability $p_{\mathrm{ok}}$), assumed independent; $G$ rollouts per prompt:

$$
p = p_{\mathrm{fmt}} \cdot p_{\mathrm{ok}}, \qquad P(\mathrm{group \ has \ a \ success}) = 1 - (1 - p)^{G}
$$

**Example:**

```python
def stats(p_fmt, p_ok, G=16, prompts=32):
    p = p_fmt * p_ok                            # reward 1 needs a parsable AND correct answer
    any_hit = 1 - (1 - p) ** G                  # the group contains at least one success
    return round(p, 4), round(any_hit, 3), round(prompts * any_hit, 1)
# base model that ignores the format; same skill after a cold start; good format but far too hard
print(stats(0.05, 0.10))  # (0.005, 0.077, 2.5)
print(stats(0.98, 0.10))  # (0.098, 0.808, 25.9)
print(stats(0.98, 0.001))  # (0.001, 0.016, 0.5)
```

**Gotchas & Edge Cases:**

- **Format alone can hide the signal:** at equal skill, moving the parse rate from 5% to 98% raises useful groups from 2.5 to 25.9 of 32 prompts. Check the parse rate before concluding that the model cannot reason.
- **A cold start cannot fix difficulty:** with 98% parsable output but 0.1% solve rate, only 0.5 of 32 groups carry any signal. Change the prompts, not the SFT data.
- **"Emergence" depends on the base model:** Dr. GRPO's authors found self-reflection in nearly all base models they tested, DeepSeek-V3-Base included. RL may amplify a behaviour that pretraining already supplied, so measure it at step 0.
- **Longer is not the same as reflective:** SimpleRL-Zoo saw length grow for 9 of 10 base models, yet most Qwen2.5 models showed no rise in self-reflection. Length curves do not demonstrate an "aha moment".
- **The template changes the starting policy:** Qwen2.5-Math-7B scored 69.0% on MATH500 with no template at all, and a mismatched template can destroy that skill before RL rebuilds it. Evaluate base models under several templates or you will credit RL with undoing prompt damage.
- **Rigid format rewards can collapse weak models:** in SimpleRL-Zoo, requiring `\boxed{}` on models that follow instructions poorly made outputs longer without better accuracy. They used +1 for correct and 0 otherwise, with no format term.
- **Conventional SFT can cap exploration:** the same study found that starting from ordinary SFT data gave quick gains but worse results after RL, with fewer reasoning behaviours. A cold start should be short and made of long exploratory chains, not polished short solutions.
- **R1 also paid for its cold start:** the first checkpoint after cold-start SFT dropped well below R1-Zero on AIME 2024 before RL recovered it (numbers in [DeepSeek R1 and R1-Zero Training Pipeline](reasoning_models.md#deepseek-r1-and-r1-zero-training-pipeline)).
- **Pure RL optimizes only what is scored:** unreadable or mixed-language chains still earn full reward. If people read the trace, add a language or style term, and expect a small domain-dependent cost (R1's ablation on R1-Distill-Qwen-7B kept math comparable with a slight drop on coding).
- **Small models may do better with distillation:** when a strong teacher exists, trace SFT or on-policy distillation usually reaches a given score sooner than zero RL on a small base.

**See:** [SFT as RL Ceiling and Format Priming](../04_llm_training/sft.md#sft-as-rl-ceiling-and-format-priming) · [Reasoning-Trace Distillation and On-Policy Self-Distillation](reasoning_models.md#reasoning-trace-distillation-and-on-policy-self-distillation) · [Rule-Based Verifiers for RLVR](../07_rl_for_llms/reward_models.md#rule-based-verifiers-for-rlvr) · **Learn more:** [SimpleRL-Zoo](https://arxiv.org/abs/2503.18892) · [Understanding R1-Zero-Like Training](https://arxiv.org/abs/2503.20783) · [Open-R1](https://huggingface.co/blog/open-r1)

---

### Long-CoT RLVR Training Dynamics

**What:** When rollouts run to tens of thousands of tokens, response length becomes a state variable of training. Length tends to grow, truncation turns correct reasoning into zero reward, entropy can collapse, and the token cap silently decides which strategies can be learned.

**Why/When:** Any GRPO, DAPO or PPO run with verifiable rewards on math, code or logic, once responses exceed a few thousand tokens.

**Key eq:** True solve rate $p$, length CDF $F_L$ and cap $L_{\mathrm{max}}$, assuming length independent of correctness; lognormal lengths with median $m_L$ and log-scale spread $s_L$, and $\Phi$ the standard normal CDF:

$$
\mathbb{E}[R] = p \cdot F_L(L_{\mathrm{max}}), \qquad F_L(\ell) = \Phi\left(\frac{\ln(\ell / m_L)}{s_L}\right)
$$

**Example:**

```python
import math
cdf = lambda L, med, s=0.8: 0.5 * (1 + math.erf(math.log(L / med) / (s * math.sqrt(2))))
for med in (2000, 6000, 12000):     # median CoT length grows during RL; true solve rate fixed at 0.6
    fits = [cdf(L, med) for L in (8192, 32768, 65536)]
    print(med, [round(f, 3) for f in fits], [round(0.6 * f, 3) for f in fits])
# 2000 [0.961, 1.0, 1.0] [0.577, 0.6, 0.6]
# 6000 [0.651, 0.983, 0.999] [0.391, 0.59, 0.599]
# 12000 [0.317, 0.895, 0.983] [0.19, 0.537, 0.59]
```

**Gotchas & Edge Cases:**

- **A falling reward can be a length problem:** at an 8,192-token cap, moving the median from 2,000 to 12,000 tokens cuts observed reward from 0.577 to 0.19 with no loss of skill. Plot the truncation rate next to the reward.
- **Truncation is label noise:** a sound chain cut off at the cap scores the same as a wrong one. DAPO stabilized training by masking truncated samples, and then with a soft penalty that starts before the cap.
- **Train and eval caps must match:** a policy trained at 32k and evaluated at 8k looks broken. In the Dr. GRPO comparison, R1-Distill-Qwen-7B scores 10.0% on AIME 2024 at 3k tokens and 33.3% at 8k.
- **Length growth has two causes:** some is useful reasoning, and some is GRPO's per-response length normalization, which under-penalizes long wrong answers. Plot correct and incorrect lengths separately (see [DAPO and Dr GRPO Fixes](../07_rl_for_llms/policy_optimization.md#dapo-and-dr-grpo-fixes)).
- **Entropy collapse comes before the plateau:** DAPO saw entropy fall quickly under naive GRPO until samples in a group were nearly identical, which leaves zero advantage. The upper clip bound was their fix, so alert on entropy as well as reward.
- **A KL anchor fights the goal:** DAPO removed the KL term because long-CoT policies are meant to move far from the initial model. R1 kept a small coefficient (0.001) and refreshed the reference every 400 steps. A frozen SFT anchor at RLHF strength holds back the change you want.
- **Raising the cap mid-run creates a step change:** it shifts the reward distribution, KV memory and step time at once. Log it as an intervention, or it will be read as an emergent jump.
- **Length penalties hurt early:** Kimi k1.5 trained without one first, then switched on a constant penalty. From step 0, shorter guesses win before the model has learned to reason.
- **One long rollout stalls the batch:** synchronous steps wait for the longest chain. Kimi's partial rollouts save unfinished trajectories and continue them in a later iteration, at the price of prefixes sampled by an older policy.
- **Training accuracy rises while coverage may not:** pass@1 can improve as pass@256 falls. Track both on a fixed held-out set.

**See:** [Group Relative Policy Optimization](../07_rl_for_llms/policy_optimization.md#group-relative-policy-optimization) · [DAPO and Dr GRPO Fixes](../07_rl_for_llms/policy_optimization.md#dapo-and-dr-grpo-fixes) · [Rollout Generation Bottleneck and Stragglers](../07_rl_for_llms/rl_training_systems.md#rollout-generation-bottleneck-and-stragglers) · [Overthinking, Faithfulness, and Reasoning Failure Modes](reasoning_models.md#overthinking-faithfulness-and-reasoning-failure-modes) · **Learn more:** [DAPO](https://arxiv.org/abs/2503.14476) · [Understanding R1-Zero-Like Training](https://arxiv.org/abs/2503.20783) · [DeepSeekMath (GRPO)](https://arxiv.org/abs/2402.03300)

---

### Data Quality and Outcome-Based Reasoning RL

**What:** With outcome rewards a prompt teaches only if the policy sometimes solves it and a reward of 1 really implies sound reasoning. Useful data therefore spans difficulties around the current policy and has answers that are easy to check but hard to guess. Size matters less than these two properties.

**Why/When:** Building or filtering an RL prompt set, choosing SFT traces, and diagnosing an RLVR run whose reward stays flat.

**Key eq:** Solve rate $s$ and guess rate $g$; $S_k$ is HG's simplicity mass, the share of instances solvable in at most $k$ reasoning steps:

$$
P(\mathrm{guessed} \mid R = 1) = \frac{(1 - s) g}{s + (1 - s) g}, \qquad S_k = P_{x \sim \mathcal{D}}(\mathrm{steps}(x) \le k)
$$

**Example:**

```python
def lucky(solve, guess):       # share of reward-1 rollouts that were guesses
    return round((1 - solve) * guess / (solve + (1 - solve) * guess), 3)
for name, g in (("true/false", 1/2), ("4-way choice", 1/4), ("AIME integer", 1/1000)):
    removed = 1 - (1 - g) ** 8  # P(a no-CoT guesser hits within 8 tries, so the prompt is dropped)
    print(name, [lucky(s, g) for s in (0.05, 0.3, 0.8)], round(removed, 3))
# true/false [0.905, 0.538, 0.111] 0.996
# 4-way choice [0.826, 0.368, 0.059] 0.9
# AIME integer [0.019, 0.002, 0.0] 0.008
```

**Gotchas & Edge Cases:**

- **Guessable answers poison early training:** at a 5% solve rate, 82.6% of the rewarded rollouts on a 4-way question are guesses, against 1.9% for AIME-style integers. The damage is largest when the policy is weakest.
- **Filter by attempted guessing:** Kimi k1.5 dropped multiple-choice, true/false and proof questions, and any prompt a model could answer within 8 tries without a chain of thought. The same filter removes a 1-in-1,000 integer answer only 0.8% of the time.
- **Do not keep only the hardest problems:** HG Part III reports theory and Qwen2.5-3B experiments where outcome RL fails if every instance needs many steps, while a mix that includes easy instances generalizes to harder ones. Trivial-only data also fails.
- **Difficulty is relative to the model:** in SimpleRL-Zoo, training data that suited Qwen2.5-7B sent Mistral-7B into collapse, with longer outputs and no accuracy gain. Bin prompts by your own policy's pass rate, not by dataset level labels.
- **Rewriting answers changes the task:** DAPO converts answers to integers so that rules can parse them, for example asking for $a + b + c$ instead of a surd. An LLM does the rewriting, so verify that the new question still has the stated answer.
- **"Less is more" is about elicitation:** LIMO reached 63.3% on AIME 2024 and 95.6% on MATH500 with 800 curated SFT samples on Qwen2.5-32B-Instruct. The authors tie this to knowledge already present from pretraining, so do not expect it from a weak base.
- **800 examples of SFT is not 800 prompts of RL:** LIMO and s1 are supervised results. RL consumes prompts many times over, and a small prompt set invites memorized final answers.
- **Wrong gold labels are worse than hard prompts:** a mislabeled item punishes every correct rollout and rewards the matching error. Prompts stuck at zero across checkpoints and strong external models should be audited, not kept as "hard".
- **Imitating traces can teach unsupported skills:** STaR-style filtering keeps chains that reach the right answer for the wrong reason. Outcome checks select on answers only.
- **Contamination looks like fast learning:** reasoning benchmarks are reused heavily as training data. Deduplicate prompts by content rather than by dataset name, and report on problems published after the data cutoff.

**See:** [Difficulty Calibration and Failure-Driven Curricula](../07_rl_for_llms/synthetic_data.md#difficulty-calibration-and-failure-driven-curricula) · [Rejection Sampling Fine-Tuning and STaR](../07_rl_for_llms/synthetic_data.md#rejection-sampling-fine-tuning-and-star) · [Data Quality and the LIMA Principle](../04_llm_training/sft.md#data-quality-and-the-lima-principle) · [Outcome vs Process Reward Models](../07_rl_for_llms/reward_models.md#outcome-vs-process-reward-models) · [Benchmark Contamination and Data Leakage](../09_evaluation/eval_design.md#benchmark-contamination-and-data-leakage) · **Learn more:** [LIMO](https://arxiv.org/abs/2502.03387) · [SimpleRL-Zoo](https://arxiv.org/abs/2503.18892) · [STaR](https://arxiv.org/abs/2203.14465) · [Kimi k1.5](https://arxiv.org/abs/2501.12599) · [Outcome-Based RL and Simplicity Mass (arXiv:2601.15158)](https://arxiv.org/abs/2601.15158)

---

### Training-Time Reasoning Scaling Laws

**What:** Reasoning accuracy rises with training compute and with inference compute, so a fixed budget has to be split between them. Training cost is paid once and shared by all queries, while thinking cost is paid per query. No fitted law with the status of Chinchilla exists for this trade-off (as of 2026-12); the common formulas are stylized.

**Why/When:** Deciding whether to buy more RL, a bigger base or longer thinking, and judging whether RL added ability or only made existing ability easier to sample.

**Key eq:** HG's stylized model with training compute $C_{\mathrm{tr}}$, per-query test compute $C_{\mathrm{te}}$, $N$ queries and exponents $\alpha_{\mathrm{tr}}, \beta_{\mathrm{te}}$:

$$
A \approx 1 - \exp(-a C_{\mathrm{tr}}^{\alpha_{\mathrm{tr}}} C_{\mathrm{te}}^{\beta_{\mathrm{te}}}), \quad C_{\mathrm{tot}} = C_{\mathrm{tr}} + N C_{\mathrm{te}} \quad \Rightarrow \quad \frac{C_{\mathrm{tr}}^{\ast}}{C_{\mathrm{tot}}} = \frac{\alpha_{\mathrm{tr}}}{\alpha_{\mathrm{tr}} + \beta_{\mathrm{te}}}
$$

**Example:**

```python
import numpy as np
def best_split(alpha, beta, N, C=1.0, a=1.0):
    f = np.linspace(0.001, 0.999, 999)          # fraction of the total budget spent on training
    train, test = f * C, (1 - f) * C / N        # test compute is per query
    A = 1 - np.exp(-a * train**alpha * test**beta)
    i = int(A.argmax()); return round(float(f[i]), 3), float(round(test[i], 6))
print(best_split(0.3, 0.1, 1), best_split(0.3, 0.1, 1000))  # (0.75, 0.25) (0.75, 0.00025)
print(best_split(0.1, 0.3, 1), best_split(0.1, 0.3, 1000))  # (0.25, 0.75) (0.25, 0.00075)
```

**Gotchas & Edge Cases:**

- **The optimal share ignores traffic, the per-query budget does not:** going from 1 to 1,000 queries leaves the training share at 0.75 but cuts compute per query 1,000 times. Advice to train more for high-volume products comes from effects outside this formula.
- **The multiplicative form is an assumption:** it has no ceiling from the verifier, the data or the base model, and the exponents vary by task. Use it to reason about direction, not to set a budget.
- **pass@1 gains are not capability gains by default:** Yue et al. compared base and RLVR models at large $k$ and found that base models caught up and then passed them, for example by about 9% at $k = 128$ on Minerva with a 32B model.
- **The evidence is mixed:** SimpleRL-Zoo reports pass@k gains of 10 to 30 absolute points, shown for example at pass@8 on Mistral-Small-24B. Small $k$ and different base models can give the opposite conclusion, so state $k$ and the model.
- **Large-$k$ comparisons need checked chains:** with enough samples a model can guess an integer answer. Yue et al. inspected chains by hand to confirm that correct answers had valid reasoning.
- **A narrower policy is not always worse:** if you deploy one sample, higher pass@1 is the product metric even when pass@256 falls. If you deploy best-of-N with an exact verifier, coverage matters more.
- **Distillation behaves differently from RL:** Yue et al. find that distillation can add reasoning patterns absent from the base, while RLVR mostly re-weights existing ones. Plan the two stages for different goals.
- **Steps are a poor x-axis:** RL cost depends on rollouts, tokens per rollout and update epochs. As chains lengthen, one step can cost several times more, so plot accuracy against generated tokens or GPU hours.
- **OpenAI's curve has no units:** its post shows o1 improving smoothly with train-time and test-time compute, on a log axis without public values. It supports a trend and cannot be used to fit exponents.
- **Rate comparisons across labs rarely match:** base model, verifier, token cap and evaluation sample count all differ. Hold these fixed before attributing a slope to an algorithm.

**See:** [Neural Scaling Laws and Chinchilla](../04_llm_training/pretraining_scaling.md#neural-scaling-laws-and-chinchilla) · [Inference-Time Compute Scaling Laws and Allocation](test_time_scaling.md#inference-time-compute-scaling-laws-and-allocation) · [Lagrange Multipliers and KKT](../00_math/calculus_autodiff.md#lagrange-multipliers-and-kkt) · [Pass@k vs Pass^k Reliability Metrics](../09_evaluation/agentic_metrics.md#passk-vs-passk-reliability-metrics) · **Learn more:** [Does RL Really Incentivize Reasoning Capacity?](https://arxiv.org/abs/2504.13837) · [SimpleRL-Zoo](https://arxiv.org/abs/2503.18892) · [Learning to reason with LLMs](https://openai.com/index/learning-to-reason-with-llms/)

---

### Test-Time Adaptation and Harness Learning

**What:** Test-time adaptation changes something for the task at hand after deployment: the context, the weights, or the program around the model. Harness learning trains a small proposer to rewrite that program (prompts, tools, control flow) from execution feedback, while the solver's weights stay frozen.

**Why/When:** New task families where more thinking tokens do not help because the model lacks the right tool, context or decomposition.

**Key eq:** Task $x$, harness $h \in \mathcal{H}$, solver trajectory $\tau$, execution report $e$, proposer $q_\phi$ trained with RL on the revised harness's score $R$:

$$
h^{\ast}(x) = \arg\max_{h \in \mathcal{H}} \mathbb{E}_{\tau \sim \pi^{h}}[R(\tau, x)], \qquad J(\phi) = \mathbb{E}_{(x, h, e)} \mathbb{E}_{h' \sim q_\phi(\cdot \mid x, h, e)}[R(h', x)]
$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(0)
def reported_best(n_q, K=8, true=0.50, trials=20000):   # K revisions, all truly as good as the seed
    score = rng.binomial(n_q, true, (trials, K)) / n_q  # each scored on n_q questions
    return round(float(score.max(axis=1).mean()), 3)
print([reported_best(n) for n in (10, 50, 500)])  # [0.721, 0.6, 0.532]
```

**Gotchas & Edge Cases:**

- **Picking the best revision inflates its score:** eight harnesses with a true score of 0.50 yield a "best" of 0.721 on 10 questions and still 0.532 on 500. Re-score the winner on fresh questions before claiming progress.
- **Oracle selection is not deployable:** best-of-eight picked with ground truth is an upper bound. HG Part III reports that a 35B teacher still wins under that rule, although the trained 4B proposer wins on mean single-revision score.
- **Read the reported gain precisely:** HG gives a mean single-revision score on 21 held-out Reasoning Gym families of 0.32 for the base 4B proposer, 0.56 for the 35B teacher and 0.62 after SFT and RL. These are harness scores with a frozen solver, not solver improvements.
- **One revision may do little:** on MuSiQue, HG reports 0.15 exact match on average for independent single revisions, barely above the seed harness, against 0.27 after ten sequential rounds. Budget for iteration, and keep the best version seen.
- **It cannot exceed the solver:** a harness removes obstacles such as missing tools, bad decomposition or lost context. If the solver fails with an ideal harness, change the weights.
- **Feedback leaks the test:** if the execution report contains gold answers, the proposer can hard-code them into the harness. Separate the questions used for feedback from those used for scoring, and scan revisions for literals.
- **Revised harnesses are untrusted code:** a proposer that edits programs can remove limits, spend more tokens or call new tools. Run them in a sandbox with a fixed budget and compare at equal cost.
- **Adaptation is per task, so its cost must be spread:** ten revision rounds for one query rarely pay off, while ten rounds for a family of 10,000 queries can. Cache harnesses by task family.
- **Weight updates at test time are riskier:** adapting parameters on a few unlabeled examples can degrade other tasks and breaks shared serving. Context or harness changes are easy to revert.
- **Do not confuse it with harness distillation:** distillation moves behaviour from a rich harness into the weights. Harness learning does the reverse and moves task knowledge into the program.

**See:** [Harness Distillation and Multi-Harness RL](../07_rl_for_llms/agentic_rl.md#harness-distillation-and-multi-harness-rl) · [Sandboxed Execution Environments and Determinism](../07_rl_for_llms/agentic_rl.md#sandboxed-execution-environments-and-determinism) · [Agent Harness Architecture and Minimalism](../10_agentic_ai/harness_loops.md#agent-harness-architecture-and-minimalism) · [Parallel vs Sequential Test-Time Compute](test_time_scaling.md#parallel-vs-sequential-test-time-compute) · **Learn more:** [SWE-agent: interface design](https://arxiv.org/abs/2405.15793) · [Harness Learning Enables Generalizable Test-Time Adaptation (arXiv:2609.35738)](https://arxiv.org/abs/2609.35738) · [Harness-Zero (harness distillation, arXiv:2609.24974)](https://arxiv.org/abs/2609.24974)
