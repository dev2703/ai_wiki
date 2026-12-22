# Test-Time Scaling
> Scope: parallel vs sequential compute, best-of-N (canonical) and voting, PRM-guided beam search and MCTS, self-refinement with verifiers, inference scaling laws and budget allocation · **Related:** [reasoning_models.md](reasoning_models.md) · [rl_for_reasoning.md](rl_for_reasoning.md) · [reward_models.md](../07_rl_for_llms/reward_models.md) · [decoding.md](../04_llm_training/decoding.md) · **Source:** HG §15.2, 15.6, 15.9 + test-time compute literature

### Parallel vs Sequential Test-Time Compute

**What:** Parallel compute draws $N$ independent attempts and then selects or votes. Sequential compute extends one attempt, through longer thinking or repeated revision, so later tokens can use earlier ones. The same token budget gives different latency, memory use and failure modes in each shape.

**Why/When:** Every decision on how to spend extra inference tokens: self-consistency, best-of-N, thinking budgets, revision loops, or a mix of them.

**Key eq:** Token budget $B$ split over $N$ chains of length $L = B / N$ at decode speed $v$, with per-attempt solve rate $p$ and prefill ignored:

$$
\mathrm{latency} = \frac{B}{N v}, \qquad \mathrm{KV \ token \ steps} = N \cdot \frac{L(L + 1)}{2} \approx \frac{B^2}{2N}, \qquad P(\mathrm{any \ correct}) = 1 - (1 - p)^{N}
$$

**Example:**

```python
B, tok_s = 32768, 50                      # one thinking budget, three shapes
for N in (1, 4, 16):                      # prints chains, tokens per chain, seconds, KV token-steps
    L = B // N
    print(N, L, round(L / tok_s), N * L * (L + 1) // 2)
# 1 32768 655 536887296
# 4 8192 164 134234112
# 16 2048 41 33570816
any_ok = lambda p, N: round(1 - (1 - p) ** N, 3)
print(any_ok(0.3, 16), any_ok(0.001, 16))  # 0.997 0.016
```

**Gotchas & Edge Cases:**

- **Equal tokens, very different latency:** 32,768 tokens take 655 s as one chain and 41 s as 16 chains. If the product has a deadline, parallel may be the only way to spend the budget.
- **Long chains cost more than their token count:** attention reads the whole cache at every step, so one long chain does 16 times the KV token-steps of 16 short ones. Peak KV size is the same, but the long chain holds it far longer.
- **Parallel needs a selector:** 0.997 is the chance that some sample is correct, not that you return it. Without an exact verifier the gap between coverage and selected accuracy can be large.
- **Parallel cannot reach what one attempt never does:** at $p = 0.001$, 16 samples give 1.6%. Problems that need more reasoning than $L$ tokens allow have $p$ near 0 at any $N$.
- **Sequential errors are correlated:** a wrong early assumption is carried forward and rationalized. Independent restarts escape it, while extra thinking in the same context often does not.
- **For revisions, easy questions favour sequential:** Snell et al. found easy questions did best with fully sequential revisions, while hard ones did best at some mix of sequential and parallel. "Hard means sequential" is the wrong summary of that paper.
- **Results depend on a trained revision model:** those revisions came from a model fine-tuned to correct its own answers. Prompting an ordinary model to "try again" does not reproduce the curves.
- **Thinking length and sample count do not substitute cleanly:** s1 classes budget forcing as sequential and voting as parallel, and its sequential gains flatten after about six forced extensions. Sweep both axes.
- **Reasoning models already work sequentially inside one sample:** wrapping R1-style models in heavy external search repeats work. Voting still added value for R1: AIME 2024 rose from 79.8% to 86.7% with 64 samples.
- **Share the prefill:** $N$ requests that each reprocess a long prompt waste compute. Use the server's `n` parameter or prefix caching, with a different seed per sample.

**See:** [Prefix Caching and RadixAttention](../05_llm_systems/inference_serving.md#prefix-caching-and-radixattention) · [Reasoning Model Paradigm and Thinking Tokens](reasoning_models.md#reasoning-model-paradigm-and-thinking-tokens) · [Inference-Time Compute Scaling Laws and Allocation](#inference-time-compute-scaling-laws-and-allocation) · [Cost, Latency, and Token-Budget Metrics](../09_evaluation/agentic_metrics.md#cost-latency-and-token-budget-metrics) · **Learn more:** [Scaling LLM Test-Time Compute Optimally](https://arxiv.org/abs/2408.03314) · [s1: Simple test-time scaling](https://arxiv.org/abs/2501.19393)

---

### Best-of-N Sampling and Majority Voting

**What:** Best-of-N (BoN) draws $N$ samples and returns the one a verifier or reward model scores highest. Majority voting (self-consistency) returns the most frequent final answer and needs no scorer. Weighted BoN sums scores over samples that share an answer, which combines the two.

**Why/When:** The first baseline for spending extra inference compute, the sampler behind rejection fine-tuning, and the standard probe for reward-model overoptimization.

**Key eq:** Scorer $r$, extracted answer $a_i$ of sample $y_i$. The KL is exact when scores have no ties:

$$
y^{\ast} = \arg\max_{y_i} r(y_i), \qquad \hat a_{\mathrm{vote}} = \arg\max_a \sum_{i=1}^{N} \mathbf{1}[a_i = a], \qquad \hat a_{\mathrm{wBoN}} = \arg\max_a \sum_{i=1}^{N} r(y_i) \mathbf{1}[a_i = a]
$$

$$
D_{\mathrm{KL}}(\pi_{\mathrm{BoN}} \Vert \pi_{\mathrm{init}}) = \ln N - \frac{N - 1}{N}, \qquad P(\mathrm{success, \ exact \ verifier}) = 1 - (1 - p)^{N}
$$

**Example:**

```python
import math
from collections import defaultdict
no_ties = lambda n: math.log(n) - (n - 1) / n                # exact KL when scores never tie
def binary(p, n):                                            # KL under a pass/fail verifier
    q = 1 - (1 - p) ** n; return q * math.log(q / p) + (1 - q) * math.log((1 - q) / (1 - p))
print([(n, round(no_ties(n), 3), round(binary(0.3, n), 3)) for n in (4, 16, 64)])
# [(4, 0.636, 0.449), (16, 1.835, 1.179), (64, 3.175, 1.204)]
ans, r = "AAABBC", [0.5, 0.5, 0.6, 0.9, 0.9, 0.95]; votes, weight = defaultdict(int), defaultdict(float)
for a, s in zip(ans, r): votes[a] += 1; weight[a] += s
print(max(votes, key=votes.get), max(weight, key=weight.get), max(zip(r, ans))[1])  # A B C
```

**Gotchas & Edge Cases:**

- **The KL formula assumes distinct scores:** with a pass/fail verifier the KL saturates at $\ln(1/p)$, here 1.204 nats at $p = 0.3$, while the formula keeps growing. With ties it is an upper bound, so do not quote it as the exact drift for verifier-based BoN.
- **The formula ignores the base model and scorer:** it depends only on $N$. Two scorers at equal $N$ move the policy equally far in KL when scores do not tie and may differ completely in quality.
- **Coverage is not accuracy:** Large Language Monkeys raised MATH coverage for Llama-3-8B-Instruct from 82.9% to 98.44% between 100 and 10,000 samples, while voting and reward-model selection improved at most from 40.50% to 41.41%.
- **A small false-pass rate caps precision at any $N$:** if 1% of samples are correct, all of them pass, and 2% of wrong ones also pass, a random passing sample is right only 33.6% of the time. More samples do not change that ratio.
- **Learned scorers saturate, then reverse:** large $N$ searches for reward-model errors, so proxy score rises while gold quality falls. Fit and stopping rules are in [Reward Overoptimization and Goodhart Dynamics](../07_rl_for_llms/reward_models.md#reward-overoptimization-and-goodhart-dynamics).
- **The gain grows like the square root of a log:** for independent standard normal scores the expected maximum is 1.03, 1.77, 2.34 and 2.83 at $N = 4, 16, 64, 256$. Each fourfold cost buys a smaller step.
- **Variance falls, but only of the score:** the standard deviation of that maximum shrinks from 0.70 at $N = 4$ to 0.39 at $N = 256$. The returned text still varies between runs, and stable scores can hide unstable quality.
- **Voting is not monotone in $N$:** counting ties as wrong, at $p = 0.3$ with ten equally likely wrong answers, simulated accuracy climbs from 0.30 to 0.96 at $N = 40$; under a three-answer split (0.3 correct, 0.4 wrong, 0.3 other wrong), it falls to about 0.15.
- **The three rules can disagree completely:** in the example, voting returns A, weighted BoN returns B and plain BoN returns C from the same six samples. One overconfident outlier decides plain BoN.
- **"Weighted BoN" has two meanings:** here, as in Snell et al., scores are summed per answer. HG §15.2.5 uses the name for sampling a candidate from a softmax of the rewards. Say which one you ran.
- **Summed weights need non-negative, calibrated scores:** raw reward-model logits can be negative, so extra votes for an answer lower its total. Map scores to probabilities first.
- **Voting needs a canonical answer:** it works for numbers and options, not for proofs or free text. Normalize before counting, and treat low agreement as a useful uncertainty signal, which correlated with accuracy in the self-consistency paper.
- **Reported gains depend on the model:** self-consistency took PaLM-540B from 56.5% to 74.4% on GSM8K with 40 paths. The R1 paper found that 64 votes moved GPT-4o only from 9.3% to 13.4% on AIME 2024.

**See:** [Sampling Diversity and Best-of-N Link](../04_llm_training/decoding.md#sampling-diversity-and-best-of-n-link) · [Chain-of-Thought and Self-Consistency](../04_llm_training/prompting.md#chain-of-thought-and-self-consistency) · [Outcome vs Process Reward Models](../07_rl_for_llms/reward_models.md#outcome-vs-process-reward-models) · [KL Divergence](../00_math/information_theory.md#kl-divergence) · [Pass@k vs Pass^k Reliability Metrics](../09_evaluation/agentic_metrics.md#passk-vs-passk-reliability-metrics) · **Learn more:** [Large Language Monkeys](https://arxiv.org/abs/2407.21787) · [Self-Consistency](https://arxiv.org/abs/2203.11171) · [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760)

---

### PRM-Guided Beam Search and MCTS

**What:** Step-level search scores partial solutions and spends compute on the promising ones instead of finishing every chain. Beam search keeps the top $k$ prefixes at each depth under a process reward model (PRM). MCTS adds visit counts and backed-up values so the budget can return to earlier branches.

**Why/When:** Hard multi-step problems where complete correct samples are rare but steps can be judged, such as formal proofs, competition math or puzzle search.

**Key eq:** Prefix $s_{1:j}$ at depth $j$, PRM or value $V_\phi$, weight $\lambda_V$, beam width $k$, expansions $b$, depth $d$:

$$
B_j = \mathrm{top}_k \left\lbrace \sum_{i \le j} \log \pi_\theta(s_i \mid s_{\lt i}) + \lambda_V V_\phi(s_{1:j}) \right\rbrace, \qquad \mathrm{calls} = 2 k b d \ (\mathrm{generate + score})
$$

**Example:**

```python
import numpy as np
rng, T, q, d, k, b = np.random.default_rng(0), 20000, 0.6, 6, 2, 4   # q = P(step ok), d steps, T trials
noisy = lambda ok, sd: ok + sd * rng.standard_normal(ok.shape)       # PRM score = truth + noise
def beam(sd):
    ok = np.ones((T, k), bool)                                       # True while the prefix is correct
    for _ in range(d):
        ok = np.repeat(ok, b, 1) & (rng.random((T, k * b)) < q)
        ok = np.take_along_axis(ok, np.argsort(-noisy(ok, sd), 1)[:, :k], 1)
    return round(float(ok[:, 0].mean()), 2)
def bon(sd): ok = rng.random((T, k * b)) < q**d; return round(float(ok[range(T), noisy(ok, sd).argmax(1)].mean()), 2)
print([(sd, beam(sd), bon(sd)) for sd in (0, 0.5, 2)])  # [(0, 0.99, 0.31), (0.5, 0.93, 0.24), (2, 0.22, 0.08)]
```

**Gotchas & Edge Cases:**

- **Search quality is scorer quality:** at the same 48 generated steps, beam search solves 0.99 with a perfect scorer and 0.22 with noise of standard deviation 2. Measure step-level accuracy before building the search.
- **Independent noise is the kind case:** the simulation has no systematic bias. Real PRMs prefer certain styles, and search finds them: Snell et al. saw repetitive low-information steps and overly short solutions as optimization pressure rose.
- **More search can hurt easy questions:** in Snell et al., beam search degraded on the easiest bins as the budget grew, beat best-of-N on the harder bins, and at the hardest level no method made much progress. Route by difficulty.
- **PRMs do not transfer freely:** the same authors found a PRM trained on PRM800K easy to exploit with PaLM 2 outputs, which they attribute to distribution shift from GPT-4 samples. Retrain or validate on your own generator.
- **Beams collapse onto one idea:** the top $k$ prefixes are often paraphrases of the same step. Deduplicate, add a diversity penalty or run several independent beams.
- **Early pruning cannot be undone:** a correct but unusual first step that scores low is lost for good. MCTS can revisit it, provided its prior is not close to zero.
- **Log-probability and value have different scales:** a sum of log-probabilities grows with length while a PRM score stays in $[0, 1]$. Normalize by step count or $\lambda_V$ has no stable meaning across depths.
- **Count calls and tokens, not nodes:** $2kbd$ gives 36 calls at $b = 3$, $k = 2$, $d = 3$. In the Tree of Thoughts paper one Game of 24 solution used about 5.5k completion tokens, close to 100 chain-of-thought samples (6.7k).
- **Give the baseline its full budget:** on Game of 24, Tree of Thoughts solved 74% and single-sample chain-of-thought 4.0%, but the fair comparison is best of 100 at 49%, which itself assumes an oracle.
- **MCTS on free text is hard to run:** actions are whole sentences, so the branching factor is unbounded and values are noisy. DeepSeek lists MCTS among its unsuccessful attempts for R1. It suits formal systems with exact terminal checks better.
- **Depth is sequential:** each level waits for generation and scoring of the previous one, so latency grows with $d$ however many GPUs you add. Best-of-N has no such dependency.
- **Selection results are not training results:** a PRM that reranks well may still be hacked as an RL reward (see [Outcome vs Process Reward Models](../07_rl_for_llms/reward_models.md#outcome-vs-process-reward-models)).

**See:** [Outcome vs Process Reward Models](../07_rl_for_llms/reward_models.md#outcome-vs-process-reward-models) · [Monte Carlo Tree Search and MuZero](../06_rl/model_based_rl.md#monte-carlo-tree-search-and-muzero) · [Greedy Decoding and Beam Search](../04_llm_training/decoding.md#greedy-decoding-and-beam-search) · **Learn more:** [Tree of Thoughts](https://arxiv.org/abs/2305.10601) · [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) · [Scaling LLM Test-Time Compute Optimally](https://arxiv.org/abs/2408.03314)

---

### Iterative Self-Refinement and Verifier Loops

**What:** Refinement feeds a draft and some feedback back into the model and asks for a better draft. The feedback can come from the model itself, a critic model, or an external check such as tests, a compiler or a proof assistant. The external check also tells the loop when to stop.

**Why/When:** Code repair, constrained writing and agent loops, where errors can be observed and a full restart would waste a nearly correct draft.

**Key eq:** Fix rate $f$ (wrong to right) and break rate $b$ (right to wrong) per round; $A_k$ is accuracy after $k$ blind rounds, $G_k$ with an exact verifier that stops on success:

$$
A_{k+1} = A_k (1 - b) + (1 - A_k) f, \qquad A_\infty = \frac{f}{f + b}, \qquad G_k = 1 - (1 - A_0)(1 - f)^{k}
$$

**Example:**

```python
def blind(p, fix, brk, k):                      # always revise, always keep the last draft
    for _ in range(k): p = p * (1 - brk) + (1 - p) * fix
    return round(p, 3)
gated = lambda p, fix, k: round(1 - (1 - p) * (1 - fix) ** k, 3)     # exact verifier stops on a pass
rounds = (0, 1, 2, 5, 20)
print([blind(0.6, 0.2, 0.38, k) for k in rounds])  # [0.6, 0.452, 0.39, 0.348, 0.345]
print([blind(0.1, 0.2, 0.38, k) for k in rounds])  # [0.1, 0.242, 0.302, 0.342, 0.345]
print([gated(0.6, 0.2, k) for k in rounds])  # [0.6, 0.68, 0.744, 0.869, 0.995]
```

**Gotchas & Edge Cases:**

- **Blind revision converges to a fixed point:** with a 20% fix rate and a 38% break rate, accuracy tends to 0.345 from any start. That helps a model at 0.1 and ruins one at 0.6.
- **The break rate is large in practice:** Snell et al. report that a naive use of their revision model turned about 38% of correct answers into incorrect ones. They select the best answer across the whole chain by voting or a verifier.
- **Keep every draft:** returning the last version throws away earlier correct ones. Score all drafts and return the best, or stop at the first verified pass.
- **Self-critique approves its own mistakes:** Self-Refine gained almost nothing on math reasoning (92.9% to 93.1% for GPT-4), partly because the model judged wrong chains to be fine. It gained much more on tasks such as constrained generation (15.0 to 45.0).
- **Bad feedback is the usual culprit:** in the paper's failure analysis, 33% of failures came from locating the error wrongly and 61% from suggesting the wrong fix. Only 6% came from applying good feedback badly. Improve the critic before the editor.
- **The ideal curve needs an exact verifier:** the gated result of 0.995 assumes no false passes. If wrong drafts can pass, the loop stops on the first one, and more rounds mean more chances to meet it.
- **Visible tests get overfitted:** a loop that sees the failing assertion can special-case it. Keep hidden tests for the accept decision and show the model only what a user would know.
- **Fix rates decay:** the model assumes a constant $f$. In reality easy errors go first and later rounds repeat the same edit, so detect repeated diffs and stop or restart from a new sample.
- **Context grows with each round:** drafts plus feedback accumulate, raising cost and burying the task. Snell et al. kept only the four most recent answers in context, matching how their revision model was trained.
- **More rounds are not always better on several criteria:** Self-Refine saw one aspect improve while another declined on acronym generation. Track each criterion rather than a single summary score.
- **Compare with sampling at equal cost:** one round costs a critique plus a rewrite, about two calls. Three rounds from one draft cost seven calls, so the baseline is best-of-7 with the same verifier.

**See:** [Production Agent Loops and Verification Engineering](../10_agentic_ai/harness_loops.md#production-agent-loops-and-verification-engineering) · [Programmatic Verifier Co-Generation](../07_rl_for_llms/synthetic_data.md#programmatic-verifier-co-generation) · [Rule-Based Verifiers for RLVR](../07_rl_for_llms/reward_models.md#rule-based-verifiers-for-rlvr) · [Judge Biases and Debiasing Protocols](../09_evaluation/llm_as_judge.md#judge-biases-and-debiasing-protocols) · **Learn more:** [Self-Refine](https://arxiv.org/abs/2303.17651) · [Scaling LLM Test-Time Compute Optimally](https://arxiv.org/abs/2408.03314)

---

### Inference-Time Compute Scaling Laws and Allocation

**What:** Accuracy usually rises roughly with the logarithm of inference compute and then flattens. For repeated sampling, benchmark coverage follows a slow power law because problems differ widely in solve rate. Allocation means choosing the method and budget per question instead of one setting for all.

**Why/When:** Setting thinking budgets and sample counts, forecasting the payoff of 10 times more tokens, and choosing between a larger model and more thinking.

**Key eq:** Coverage $c(k)$ over problems with solve rate $p$, its empirical fit from Large Language Monkeys (constants $\alpha_c, \beta_c \lt 0$), and per-question choice of strategy $\theta$ within budget $B$:

$$
c(k) = \mathbb{E}_{p}[1 - (1 - p)^{k}] \approx \exp(\alpha_c k^{\beta_c}), \qquad \theta^{\ast}(x, B) = \arg\max_{\theta: \mathrm{cost}(\theta) \le B} P(\mathrm{correct} \mid x, \theta)
$$

**Example:**

```python
from math import lgamma, exp
def cov(k, a, b):                        # E[1 - (1 - p)^k] when solve rates p ~ Beta(a, b)
    return 1 - exp(lgamma(b + k) + lgamma(a + b) - lgamma(b) - lgamma(a + b + k))
a, b, ks = 0.3, 2.7, (1, 10, 100, 1000, 10000)            # mean solve rate 0.1, many near-zero problems
print([round(cov(k, a, b), 3) for k in ks])  # [0.1, 0.391, 0.677, 0.837, 0.918]
print([round(1 - (1 - 0.1) ** k, 3) for k in ks])  # [0.1, 0.651, 1.0, 1.0, 1.0]
miss = lambda k: 1 - cov(k, a, b)
print([round(miss(10 * k) / miss(k), 3) for k in (10, 100, 1000)], round(10 ** -a, 3))  # [0.53, 0.504, 0.502] 0.501
```

**Gotchas & Edge Cases:**

- **Never extrapolate from the mean solve rate:** a mean of 0.1 suggests coverage of 0.651 at 10 samples and 1.0 at 100. With realistic spread it is 0.391 and 0.677. Estimate per-problem rates first.
- **The tail is set by near-impossible problems:** misses shrink by a constant factor per tenfold compute, about 0.5 here ($10^{-0.3}$). Halving the remaining errors costs ten times more every time.
- **Coverage laws need an exact verifier:** repeated sampling took DeepSeek-Coder-V2-Instruct from 15.9% to 56% on SWE-bench Lite with 250 samples, scored by unit tests. With voting or reward models the same paper sees a plateau after roughly 100 to several hundred samples.
- **The power law is a fit, not a rule:** the authors note that some model and task pairs, such as Llama-3-8B-Instruct on MiniF2F-MATH, do not follow it closely. Hold out large $k$ before trusting an extrapolation.
- **The "4x more efficient" result has conditions:** Snell et al. match best-of-N with up to 4 times less compute by choosing the strategy per difficulty bin, using PaLM 2 models on MATH. Their accounting leaves out the cost of estimating difficulty.
- **Oracle difficulty is not available at serving time:** the bins came from 2,048 samples per question with ground-truth checks. The deployable variant uses a verifier's average score, and it still costs samples.
- **Test-time compute does not replace pretraining everywhere:** in a FLOPs-matched comparison, a smaller model beat one about 14 times larger on questions where it already had a non-trivial success rate. On the hardest questions extra pretraining was the better use of compute.
- **Volume changes the answer:** thinking cost is paid per query and training once. As the ratio of inference to pretraining tokens grows, test-time compute stays preferable on easy questions, while a larger model wins on harder ones.
- **Log axes hide the bill:** a straight line against log-tokens means each equal gain costs a constant multiple of the last. Plot marginal accuracy per dollar next to it.
- **Budget caps are not budget use:** raising the limit does nothing for a model that stops early. Compare on tokens actually generated, and report the distribution as well as the mean.
- **Accuracy can fall with budget:** forced extra thinking on easy items flips correct answers, so the best policy is adaptive. A cheap first version samples 2 to 4 short answers and escalates only when they disagree.
- **Reported optimal splits are illustrative:** HG's figures of 30%, 80% and 95% of the budget for thinking are labelled as not measured. Tune the split on your own task.

**See:** [Training-Time Reasoning Scaling Laws](rl_for_reasoning.md#training-time-reasoning-scaling-laws) · [Neural Scaling Laws and Chinchilla](../04_llm_training/pretraining_scaling.md#neural-scaling-laws-and-chinchilla) · [Best-of-N Sampling and Majority Voting](#best-of-n-sampling-and-majority-voting) · [Overthinking, Faithfulness, and Reasoning Failure Modes](reasoning_models.md#overthinking-faithfulness-and-reasoning-failure-modes) · [Statistical Power, Sample Sizing, and Confidence Intervals](../09_evaluation/eval_design.md#statistical-power-sample-sizing-and-confidence-intervals) · **Learn more:** [Scaling LLM Test-Time Compute Optimally](https://arxiv.org/abs/2408.03314) · [Large Language Monkeys](https://arxiv.org/abs/2407.21787) · [Chain-of-Thought Prompting](https://arxiv.org/abs/2201.11903)
