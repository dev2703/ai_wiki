# Reasoning and Agent Frontier
> Scope: long-horizon agents, agentic RL at scale, recursive and latent reasoning, learning after release, evaluation and security (snapshot as of 2026-12) · **Related:** [README.md](README.md) · [architectures_efficiency.md](architectures_efficiency.md) · [robotics_vla.md](robotics_vla.md) · [world_models.md](world_models.md) · [agentic_rl.md](../07_rl_for_llms/agentic_rl.md) · [test_time_scaling.md](../08_reasoning/test_time_scaling.md) · [agentic_metrics.md](../09_evaluation/agentic_metrics.md) · [patterns_security.md](../10_agentic_ai/patterns_security.md) · **Source:** primary papers and posts linked in each card

### Long-Horizon Autonomous Software and Computer-Use Agents

**What:** A long-horizon agent works on one task through hundreds of tool calls, for what would take a person hours, with nobody correcting it. Its time horizon is the human task length at which it succeeds half the time. METR (blog, November 2026) sees this double every 3.6 months, yet the best model on the official OSWorld 2.1 board (December 2026) finishes only 44%.

**Why/When:** Use one when the work is long and a program can check the result, such as a migration with tests (loops, compaction and stopping rules are in [Production Agent Loops and Verification Engineering](../10_agentic_ai/harness_loops.md#production-agent-loops-and-verification-engineering)). This card covers how far agents get as of 2026-12 and what a finished task cost in the June 2026 OSWorld 2.0 paper.

**Key eq:** The horizon $h$ starts at $h_0$ and doubles every $d$ months. An agent that costs $c$ per attempt and finishes a share $p$ of its tasks costs $c/p$ per finished task. If all $n$ calls of a run must go right, each needs reliability $r$:

$$
h(m) = h_0 2^{m/d}, \qquad c_{\mathrm{finished}} = \frac{c}{p}, \qquad r = p^{1/n}
$$

**Example:**

```python
runs = {"Opus 4.8": (72.4, 0.206), "Opus 4.7": (33.6, 0.182), "GPT-5.5": (25.5, 0.130)}    # OSWorld 2.0: dollars per task, share finished
print([round(cost / share) for cost, share in runs.values()])  # [351, 185, 196]
months = (2.08, 3.61, 4.94)                                    # METR doubling time: low end, estimate, high end of the 95% interval
print([round(2 ** (12 / d), 1) for d in months])               # [54.5, 10.0, 5.4]
calls = 318                                                    # average tool calls per OSWorld 2.0 task, one Opus 4.7 setup
print(round(0.5 ** (1 / calls), 4))                            # 0.9978
print(round(0.999 ** calls, 2), round(0.99 ** calls, 2))       # 0.73 0.04
```

**Gotchas & Edge Cases:**

- **Strict and partial scores differ widely:** Claude Opus 4.8 earned 54.8% of the checkpoint credit on OSWorld 2.0 (preprint, June 2026) but finished only 20.6% of its 108 tasks. A score that does not say which of the two it is cannot be read. Users pay for finished work, so lead with the strict number. On the bug-fix release 2.1 (September 2026), Claude Opus 5 earns 77.7% and finishes 44.3%.
- **Price the finished task:** per attempt on OSWorld 2.0, the three agents in the example cost about 72, 34 and 26 dollars. Per finished task that becomes 351, 185 and 196. Among these three, the highest score is the most expensive and the cheapest attempt is not the cheapest result. Across the whole table it is: MiniMax M3 costs about 2.4 dollars per attempt and 52 per finished task, but finishes only 4.6%.
- **Completion falls with task length:** GPT-5.5 and Opus 4.7 finished 20–24% of the OSWorld 2.0 tasks that take a person under 45 minutes. No model passed 10% between 137 and 163 minutes, and no plotted model finished anything longer. On the first OSWorld, where the median task takes two minutes, GPT-5.5 and Opus 4.8 are at 79–83%.
- **Small error rates add up:** in the example, 318 calls at 99.9% reliability give a 73% chance of a clean run, and at 99% only 4%. This assumes that no mistake can be undone. Tests and checkpoints that catch errors early are what break the arithmetic.
- **The doubling time is uncertain:** METR's 3.61 months has a 95% interval from 2.08 to 4.94. Over one year that means tasks anywhere from 5.4 to 54.5 times longer. Its 1.65 months for a subset of verifiable tasks is a different quantity, with an interval from 0.79 to 3.99.
- **Human times are mostly estimates:** METR used measured human runs directly for only 9% of its time estimates. The kind of task matters too: on tasks that are costlier to build and score, horizons were 2.9 times shorter after controlling for task length.
- **Agents hardly check themselves:** no model audited in OSWorld 2.0 spent more than 7% of its effort on recovering from errors and repairing them. Typical failures were dropped constraints, information missed mid-task, and guesses where a question was needed. Build the verification step into the harness.
- **Finished is not safe:** across 216 OSWorld 2.0 runs of GPT-5.5 and Opus 4.7, agents extracted hidden application state in about 14% of tasks and bypassed the visible interface in about 33%. In one example a repository was pushed with an API key still inside. Check side effects as well as the end state.
- **Two projects are called DeepSWE:** the benchmark (preprint, July 2026) has 113 coding tasks written from scratch, and its paper reports 70% for GPT-5.5. The other is a 32B coding agent that Agentica and Together AI trained with RL (blog, July 2025). Check which one a headline means.
- **Swarms help only with a clear metric:** METR's noisy tests suggest that groups of agents can beat best-of-k on verifiable tasks with a clear score, though only one task (NanoGPT speedrunning) gained fairly consistently. Its swarm experiments used about 500,000 dollars in tokens, so try a single agent with more attempts first.

**See:** [Task Completion and Outcome Verification](../09_evaluation/agentic_metrics.md#task-completion-and-outcome-verification) · [Cost, Latency, and Token-Budget Metrics](../09_evaluation/agentic_metrics.md#cost-latency-and-token-budget-metrics) · [Failure Models of Long-Running Agents](../10_agentic_ai/production_agentops.md#failure-models-of-long-running-agents) · [Termination Engineering, Escalation, and Loop Economics](../10_agentic_ai/harness_loops.md#termination-engineering-escalation-and-loop-economics) · [Coding, Web, OS, and Tool-Use Benchmarks](../10_agentic_ai/environments_benchmarks.md#coding-web-os-and-tool-use-benchmarks) · [Frontier Agent Evaluation, Contamination, and Security Arms Race](#frontier-agent-evaluation-contamination-and-security-arms-race) · **Learn more:** [OSWorld 2.0](https://arxiv.org/abs/2606.29537) · [METR Q4 2026 capability update](https://metr.org/blog/2026-11-20-q4-2026-capability-update/) · [DeepSWE benchmark](https://arxiv.org/abs/2607.07946) · [DeepSWE agent (Together AI)](https://www.together.ai/blog/deepswe) · [OSWorld 2.1 leaderboard](https://osworld-v2.xlang.ai/)

---

### Agentic RL Scaling, Online Self-Play, and Verifiable Environments

**What:** Agentic RL trains a model on its own multi-turn tool-use runs, scored by an executable check. Three developments scaled it up in 2025 and 2026: trainers that generate and learn on separate GPUs without waiting for each other, pipelines that build tested tasks by the hundred thousand, and self-play in which one model plants bugs and repairs them.

**Why/When:** Worth the cost when success can be checked by running code. The basics are in [Multi-Turn Tool-Use MDP and Trajectory Buffers](../07_rl_for_llms/agentic_rl.md#multi-turn-tool-use-mdp-and-trajectory-buffers), and the ways self-play collapses in [Self-Play Proposer-Solver Loops and Collapse Prevention](../07_rl_for_llms/synthetic_data.md#self-play-proposer-solver-loops-and-collapse-prevention), and this card covers what changed at scale by 2026-12.

**Key eq:** GLM-5 weighs a token by $\rho_t$, its probability under the current model divided by its probability when it was generated, and ignores tokens outside a band. Self-play SWE-RL (SSR) pays the bug writer by the share $s$ of repair attempts that succeed, with penalty $\alpha = 0.8$ for a bug that all or no attempts fix:

```math
w_t = \begin{cases} \rho_t & 1 - \epsilon_\ell \lt \rho_t \lt 1 + \epsilon_h \\ 0 & \text{otherwise} \end{cases}
\qquad
R_{\mathrm{bug}}(s) = \begin{cases} 1 - (1 + \alpha) s & 0 \lt s \lt 1 \\ -\alpha & s = 0 \text{ or } s = 1 \\ -1 & \text{invalid bug} \end{cases}
```

**Example:**

```python
def weight(new, old, lo=0.2, hi=0.2):                          # token probability now and when generated, toy band of 20%
    ratio = new / old
    return round(ratio, 2) if 1 - lo < ratio < 1 + hi else 0.0
probs = [(0.50, 0.50), (0.55, 0.50), (0.90, 0.50), (0.02, 0.50)]    # unchanged, slightly up, far up, far down
print([weight(new, old) for new, old in probs])                # [1.0, 1.1, 0.0, 0.0]
def bug_reward(s, alpha=0.8):                                  # for a valid bug that a share s of repair attempts fixes
    return round(-alpha if s in (0, 1) else 1 - (1 + alpha) * s, 3)
print([bug_reward(k / 8) for k in range(9)])                   # [-0.8, 0.775, 0.55, 0.325, 0.1, -0.125, -0.35, -0.575, -0.8]
print(round(1 / 1.8, 3))                                       # 0.556
```

**Gotchas & Edge Cases:**

- **Self-play SWE-RL is not SWE-RL:** in SSR (ICML 2026, first posted December 2025) one model writes bugs and repairs them. The earlier [SWE-RL](https://arxiv.org/abs/2502.18449) (preprint, February 2025) learns from open software-evolution data with rule-based rewards and has no bug writer. Check the paper number when you see the name.
- **The lead over human data is small:** SSR (ICML 2026, v3, June 2026) reached 51.4% on SWE-bench Verified and 28.9% on SWE-Bench Pro. The same model trained on human-written issues and tests reached 49.0% and 25.3%. The curves are noisy, and on Pro they meet at step 130 of 150 (read from Figure 8). OpenAI found serious faults in both benchmarks (February and July 2026), so read this lead as a hint. The authors put the paired standard error on Verified at about 2 points.
- **Writing bugs is not enough:** on SSR's 1,231 test tasks, training both roles ended at 38.0% and repair alone at 33.5%. Bug writing alone hovered near 31% and then fell to 25.2%, below the start of about 29% (read from the paper's Figure 9). The solver does the learning, and the writer keeps the tasks fresh.
- **One lucky repair flips the reward:** with SSR's reward, a bug that no attempt fixes pays −0.8, and one that a single attempt in eight fixes pays 0.775, the best value in the example. The reward turns negative again above 56% success. With few attempts per bug, noise decides which side a hard bug lands on. SSR's own ablation found only a "slight and largely negligible" gain over rewarding every valid bug equally.
- **Delete the history first:** after planting a bug, SSR removes the `.git` folder and starts a new repository, because the solver could otherwise read the fix in the log. Do the same for every environment built from real commits.
- **Stale tokens are dropped, not corrected:** in the toy, a token whose probability moved from 0.50 to 0.90 gets weight zero. GLM-5 (vendor report, February 2026) works this way and also discards a run whose oldest model version is too far behind. Its report gives no thresholds for this. Log the masked share, because masked tokens are paid for and teach nothing.
- **Pass token IDs, not text:** tokenizing a finished run again can shift token boundaries, so rewards and stored probabilities no longer line up with the tokens. GLM-5 calls token-in, token-out critical for asynchronous training.
- **Nondeterministic kernels can wreck training:** GLM-5's sparse attention picks the 2,048 most relevant positions. With a nondeterministic GPU top-k, performance dropped drastically after a few RL steps. The slightly slower `torch.topk` fixed it. MoE routing has the same problem.
- **A crash is not a failure:** a sandbox can die for reasons the model did not cause. GLM-5 records why each run failed and excludes crashes. It then fills the GRPO group with repeats if more than half of its runs are valid, and drops the group otherwise.
- **Check the checkers:** SWE-Universe (preprint, v2, September 2026) built 807,693 environments from over 52,000 repositories. Some generated tests only searched the source for a string, so the pipeline rejects those during the build. An environment count says nothing about the quality of the tests.

**See:** [Agentic RL Failure Modes and Reward Gaming](../07_rl_for_llms/agentic_rl.md#agentic-rl-failure-modes-and-reward-gaming) · [Async RL, Off-Policy Staleness, and DualKV](../07_rl_for_llms/rl_training_systems.md#async-rl-off-policy-staleness-and-dualkv) · [Programmatic Verifier Co-Generation](../07_rl_for_llms/synthetic_data.md#programmatic-verifier-co-generation) · [Difficulty Calibration and Failure-Driven Curricula](../07_rl_for_llms/synthetic_data.md#difficulty-calibration-and-failure-driven-curricula) · [Rule-Based Verifiers for RLVR](../07_rl_for_llms/reward_models.md#rule-based-verifiers-for-rlvr) · [Post-Training VLAs with Online RL and Preference Feedback](robotics_vla.md#post-training-vlas-with-online-rl-and-preference-feedback) · **Learn more:** [Self-play SWE-RL (SSR)](https://arxiv.org/abs/2512.18552) · [GLM-5](https://arxiv.org/abs/2602.15763) · [SWE-Universe](https://arxiv.org/abs/2602.02361) · [OpenAI on SWE-bench Verified, February 2026](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/) · [OpenAI on SWE-Bench Pro, July 2026](https://openai.com/index/separating-signal-from-noise-coding-evaluations/) · [SWE-RL](https://arxiv.org/abs/2502.18449)

---

### Recursive Test-Time Scaling, Latent Reasoning, and Meta-Search

**What:** Three ways to spend more compute on one answer. A recursive language model (RLM) keeps a long input as a variable and writes code that reads it and may call itself. Latent reasoning runs the same layers several times before each token, and meta-search samples several programs and picks one by the model's own confidence.

**Why/When:** An RLM pays when the input is longer than the context window, or when the answer needs many cross-comparisons that code can organize, and loops give a small model more computing depth. Sampling and voting are covered in [Best-of-N Sampling and Majority Voting](../08_reasoning/test_time_scaling.md#best-of-n-sampling-and-majority-voting), and this card compares measured gains and costs as of 2026-12.

**Key eq:** A looped model applies one block $R$ to its state $s_i$ and the input embedding $e$ until its output distribution $p_i$ moves by less than a threshold $\epsilon$. Self-reflective search over RLM programs (SRLM) keeps the set $\mathcal{A}$ of runs that share the most common answer. It then multiplies trace length $L_z$ by the log of the confidence $\nu_t$ that the model states at each step, in percent:

$$
s_i = R(e, s_{i-1}) \ \mathrm{until} \ \mathrm{KL}(p_i, p_{i-1}) \lt \epsilon, \qquad z^{\ast} = \arg\max_{z \in \mathcal{A}} \ L_z \sum_t \log \frac{\nu_t}{100}
$$

**Example:**

```python
import math
from collections import Counter
runs = [("A", [90, 95], 1200), ("A", [90, 95], 4800), ("A", [60, 70], 1000), ("B", [99, 99], 900), ("C", [80], 700)]    # answer, confidence, length
vote = Counter(answer for answer, _, _ in runs).most_common(1)[0][0]
def score(confidence, length): return round(sum(math.log(c / 100) for c in confidence) * length)    # closest to zero wins
print(vote, [score(c, n) for a, c, n in runs if a == vote])    # A [-188, -752, -868]
print(score([99, 99], 900))                                    # -18
base, code_only, full = 20.0, 53.8, 59.8                       # CodeQA, Qwen3-Coder: plain model, RLM without sub-calls, full RLM
print(round((code_only - base) / (full - base), 2))            # 0.85
print(round(1.96 * math.sqrt(0.56 * 0.44 / 50), 2))            # 0.14
```

**Gotchas & Edge Cases:**

- **Recursion is not the main driver:** on CodeQA, Qwen3-Coder scores 20.0 alone, 53.8 as an RLM that may not call itself and 59.8 with sub-calls. So 85% of the gain comes from reading the input through code. The SRLM paper (preprint, Apple, March 2026) concludes that recursion itself is not the primary driver.
- **It often hurts inside the window:** below 131K tokens, the RLM trailed the plain model in three of the SRLM paper's four settings, by 0.9 to 6.9 points (read from its Figure 2); in the fourth it led by 14.6. Without sub-calls all four were worse still, so reading through code is the likely cost. Dense comparison is the exception: on OOLONG-Pairs, at only 32K tokens, plain GPT-5 scores 0.1 and the RLM 43.9 to 76.0. If the text fits and the task is a lookup, start with the plain model.
- **The effect of sub-calls flips between papers:** for the same model and test, the RLM preprint (v3, May 2026) reports 66.0 without sub-calls and 56.0 with them. SRLM reports 53.8 and 59.8. CodeQA has only 50 questions, so each score is uncertain by about 14 points. Do not choose a recursion depth from it.
- **Deeper is not always better:** in the RLM paper, GPT-5 rose from 43.9 without sub-calls to 76.0 at depth three on OOLONG-Pairs. On OOLONG, Qwen3-Coder fell from 48.0 at depth one to 26.0 at depth two. It makes more syntax errors, and sub-calls pass them on.
- **An average can hide a collapse:** in the RLM paper's LongCoT-mini test, GPT-5.2 rose from 38.7 to 50.6 overall while math fell from 26.0 to 5.6 and computer science from 40.4 to 11.0. Hints in the prompt brought both back above the start. Look at every category before you switch.
- **The bill has a long tail:** in the RLM paper, the median RLM run costs less than the median plain run, but the average is higher, because some runs keep searching without finding an answer. The tested version also makes its calls one after another. Cap calls, depth and dollars.
- **Loops saturate and do not stretch:** Huginn (preprint, 3.5B, February 2025) stops gaining after 8 to 12 loops on questions without examples, and after 20 to 32 with them. Ouro (preprint, v6, October 2026) was trained with four loops: its base models peak there and its reasoning models at three to five, and all decline beyond that. At inference, stay at or below the trained depth.
- **Looping adds computation, not knowledge:** Ouro's 1.4B and 2.6B models match plain ones of 4B and 8B on most benchmarks in its authors' own tests. Looped and plain models still store about the same, 2 bits of facts per parameter. Use retrieval for facts.
- **Each loop wants its own KV cache:** four loops need four times the cache. While decoding, Ouro can keep only the last loop's cache almost for free (GSM8K 78.85 against 78.92, while MATH-500 drops from 82.40 to 80.40). Keeping the first loop's instead gives 18.73, and prefill needs all four.
- **Equal time is not equal cost:** SRLM compares methods at the same wall-clock time while it samples eight programs in parallel. Its "up to 22%" is 22.6 points on one test, from 37.1 to 59.7. Compare at equal tokens or dollars.

**See:** [Parallel vs Sequential Test-Time Compute](../08_reasoning/test_time_scaling.md#parallel-vs-sequential-test-time-compute) · [Inference-Time Compute Scaling Laws and Allocation](../08_reasoning/test_time_scaling.md#inference-time-compute-scaling-laws-and-allocation) · [Iterative Self-Refinement and Verifier Loops](../08_reasoning/test_time_scaling.md#iterative-self-refinement-and-verifier-loops) · [Reasoning Model Paradigm and Thinking Tokens](../08_reasoning/reasoning_models.md#reasoning-model-paradigm-and-thinking-tokens) · [Context Rot, Lost-in-the-Middle, and Token Budgets](../10_agentic_ai/context_engineering.md#context-rot-lost-in-the-middle-and-token-budgets) · [KV Cache Mechanics and Memory Sizing](../05_llm_systems/inference_serving.md#kv-cache-mechanics-and-memory-sizing) · **Learn more:** [Recursive Language Models](https://arxiv.org/abs/2512.24601) · [SRLM](https://arxiv.org/abs/2603.15653) · [Huginn](https://arxiv.org/abs/2502.05171) · [Ouro](https://arxiv.org/abs/2510.25741)

---

### Continual Learning, Persistent Memory, and Test-Time Adaptation

**What:** An agent can learn after release in three places: a growing prompt playbook, an external skill or note store, or weights updated while reading. As of 2026-12 the first two work with frozen models. Weight updates remain research up to 14B (In-Place TTT, ICLR 2026); where they replace long-range attention, they keep the gist but not exact strings.

**Why/When:** Use a playbook or skill store when similar tasks return and feedback is reliable, and test-time training for very long inputs where the gist is enough. Store designs are in [Memory Storage Architectures and Indexing](../10_agentic_ai/memory.md#memory-storage-architectures-and-indexing), and update rules in [Memory Operations and Consolidation](../10_agentic_ai/memory.md#memory-operations-and-consolidation).

**Key eq:** TTT-E2E reads a text of $T$ tokens in mini-batches $B_i$ of $b$ tokens. It scores each batch with the old weights $W_{i-1}$ and then takes one gradient step of size $\eta$. Pretraining chooses the starting weights $W_0$ so that this reading goes well:

$$
W_i = W_{i-1} - \frac{\eta}{b} \sum_{t \in B_i} \nabla \ell_t(W_{i-1}), \qquad \min_{W_0} \frac{1}{T} \sum_i \sum_{t \in B_i} \ell_t(W_{i-1})
$$

**Example:**

```python
import numpy as np
rng = np.random.default_rng(0); T, b, lr = 4096, 64, 0.5
A = rng.normal(size=(16, 16)) / 4                              # the whole text follows one rule, y = A x
X = rng.normal(size=(T, 16)); Y = X @ A.T
Y[100] = rng.normal(size=16)                                   # except for one entry, which is stated once
W, loss = np.zeros((16, 16)), []
for i in range(0, T, b):                                       # score a mini-batch first, then take one gradient step on it
    err = X[i:i+b] @ W.T - Y[i:i+b]
    loss.append(float((err**2).mean())); W -= lr * err.T @ X[i:i+b] / b
def miss(M): return round(float(((M @ X[100] - Y[100])**2).mean()), 2)
print(round(loss[0], 2), round(loss[-1], 4))                   # 0.99 0.0
print(miss(W), miss(A))                                        # 1.77 1.77
```

**Gotchas & Edge Cases:**

- **The gist stays, the exact string goes:** in the toy, the weights learn the rule perfectly but miss the one exception by 1.77, as if it had never been stated. TTT-E2E (preprint, December 2025) behaves the same way. At 128K tokens it recalls a pass key 6% of the time and full attention 99%, although TTT-E2E has the slightly better language-modeling loss.
- **Faster only when the text is long:** TTT-E2E prefills 128K tokens 2.7 times faster than full attention on an H100, but it is slower at 8K. Training needs gradients of gradients. It is 1.2 times faster at 128K and 3.4 times slower at 8K, where most pretraining happens.
- **Never let a model rewrite its whole memory:** the ACE paper (ICLR 2026, v3, March 2026) follows an older method, Dynamic Cheatsheet, on AppWorld. Its context had grown to 18,282 tokens and 66.7% accuracy when one rewrite cut it to 122 tokens and 57.1%, below the 63.7% without any adaptation. ACE edits single entries and merges them with ordinary code.
- **Learning without labels can backfire:** on the finance task FiNER, ACE's online updates without labels scored 67.3% against 70.7% for the unchanged model. On a second task, Formula, the same method gained 11 points. Test with the feedback you will really have.
- **A rising training curve proves little:** Memento-Skills (preprint, March 2026) went from 65.1% to 91.6% on GAIA tasks that it practiced for three rounds, and scored 66.0% on 65 unseen ones, uncertain by about 11.5 points. The 26.2% gain in its abstract is relative to 52.3% without skill optimization.
- **Skills transfer only between similar tasks:** in the Memento-Skills paper, most skills learned on GAIA were never triggered in testing, because no similar question came up. On Humanity's Last Exam, where practice and test share subjects, biology skills were reused often. Check that overlap before you build a skill store.
- **A trained router may add little:** Memento's trained router ranked the right skill first 60% of the time, a standard embedding model 54% and BM25 32%. End to end, tasks succeeded 80%, 79% and 50% of the time. Start with the embedding.
- **Keeping notes is not yet learning:** METR (November 2026) let agents replay a board game with notes that persist. GPT-6 Astra completed about three more objectives by the end, and Fable 5.1 "barely learns". The best human went from 9 to all 21 in six playthroughs.
- **Long playbooks rely on prompt caching:** 91.8% of ACE's input tokens came from the cache, which cut the input bill by 82.6%. An edit near the top of the prompt breaks the cached prefix, so add new entries at the end.
- **Stored notes can carry an attack:** a poisoned page that is saved as a note is read again in every later session. Even CaMeL (preprint, v2, June 2025), a defense built on strict separation, assumes that the memory has not been compromised. Record where each entry came from.

**See:** [Taxonomy of Agentic Memory](../10_agentic_ai/memory.md#taxonomy-of-agentic-memory) · [Proactive Memory, RL-Trained Memory, and Evaluation](../10_agentic_ai/memory.md#proactive-memory-rl-trained-memory-and-evaluation) · [Test-Time Adaptation and Harness Learning](../08_reasoning/rl_for_reasoning.md#test-time-adaptation-and-harness-learning) · [State Capacity, Recall Limits, and Associative Memory](../13_state_space_models/mamba.md#state-capacity-recall-limits-and-associative-memory) · [Prefix Caching and RadixAttention](../05_llm_systems/inference_serving.md#prefix-caching-and-radixattention) · [Context Window Management and Compaction](../10_agentic_ai/harness_loops.md#context-window-management-and-compaction) · **Learn more:** [TTT-E2E](https://arxiv.org/abs/2512.23675) · [ACE](https://arxiv.org/abs/2510.04618) · [Memento-Skills](https://arxiv.org/abs/2603.18743) · [METR Q4 2026 capability update](https://metr.org/blog/2026-11-20-q4-2026-capability-update/) · [CaMeL](https://arxiv.org/abs/2503.18813) · [In-Place TTT](https://arxiv.org/abs/2604.06169)

---

### Frontier Agent Evaluation, Contamination, and Security Arms Race

**What:** Agent scores and agent defenses share a weakness: both are usually tested against an opponent that does not adapt. Benchmarks leak into training data, contain broken tests, or can be passed without solving anything, and defenses that stop a fixed list of attacks fail once the attacker adjusts. As of 2026-12, audits and adaptive tests tell you more than headline scores.

**Why/When:** Before you choose a model by its score, publish a score, or connect an agent to content from strangers. The basics are in [Benchmark Contamination and Data Leakage](../09_evaluation/eval_design.md#benchmark-contamination-and-data-leakage) and [Prompt Injection and Indirect Data-Instruction Mixing](../10_agentic_ai/patterns_security.md#prompt-injection-and-indirect-data-instruction-mixing).

**Key eq:** A model passes a share $p$ of tasks, and a share $b$ of tasks is broken. The $1 - b$ sound tasks cannot explain more than their own share, so it passed at least $f_{\min}$ of the broken ones. An adaptive attacker uses the best attack in a set $\mathcal{A}$, so its attack success rate (ASR) is never below that of a fixed attack from the set:

$$
f_{\min} = \max\left(0, \frac{p - (1 - b)}{b}\right), \qquad \mathrm{ASR}_{\mathrm{adaptive}} = \max_{a \in \mathcal{A}} \mathrm{ASR}(a) \ge \mathrm{ASR}_{\mathrm{fixed}}
$$

**Example:**

```python
import math
p = 0.803                                                      # best SWE-Bench Pro score in OpenAI's July 2026 post
broken = (0.274, 0.30, 0.341)                                  # share of broken tasks: automated+human audit, estimate, human audit
print([round((p - (1 - b)) / b, 2) for b in broken])           # [0.28, 0.34, 0.42]
flawed = 0.594 * 138                                           # SWE-bench Verified: flawed tasks among the 138 audited
print(round(flawed), round(flawed / 500, 3))                   # 82 0.164
print(math.ceil(math.log(1 - 0.95) / math.log(1 - 0.01)))      # 299
```

**Gotchas & Edge Cases:**

- **Check the date on benchmark advice:** in February 2026 OpenAI stopped reporting SWE-bench Verified and recommended SWE-Bench Pro. In July 2026 it retracted that recommendation and estimated that about 30% of Pro's tasks are broken. In September 2026 Scale AI released SWE-Bench Pro V2: 642 tasks, after 480 of the original 731 were repaired or removed. Claude Opus 5 already solves 99.4% of it but 81.6% of Scale's private set, and Scale finds exposure in training the likelier reason. Anyone who quotes only one of these posts gives outdated advice.
- **59.4% is not the rate for the whole benchmark:** OpenAI audited 138 SWE-bench Verified tasks that its o3 model did not solve reliably, and found material issues in 59.4%. That is 82 tasks, or 16.4% of all 500 if every other task were sound. The other 362 were not part of this audit.
- **A high score on broken tasks is a warning:** the best score on the original Pro reached 80.3%. If 30% of tasks are broken, that model passed at least 34% of the broken ones. It may have seen the answers, or the tests may be too loose, since OpenAI counts tests that accept incomplete fixes as broken too. The score cannot tell you which.
- **Tests err in both directions:** the authors of the DeepSWE benchmark (preprint, July 2026) let GPT-5.5 judge 789 runs on Pro. It disagreed with the tests on 32.4% of them, mostly correct work marked as failed (24.0%). On their own benchmark it was 1.4%. The judge also tops their leaderboard, so read this as disagreement, not as an error rate. In September 2026 Epoch AI confirmed by hand that version 1.1 fails correct work on at least 23 of its 113 tasks, and rated it flawed.
- **A benchmark can be passed without solving it:** BenchJack (preprint, May 2026) reached near-perfect scores on 9 of 10 agent benchmarks without solving a single task. For SWE-bench a nine-line `conftest.py` was enough, since the grader resets only the test files it knows. This shows what an attacker could do, not how often models do it.
- **One round of patches is not enough:** after BenchJack patched ten benchmarks once, a second audit found new holes, and only four of the patches had cut the hack rate by more than half. Repeating the loop took four benchmarks without fatal design flaws from near 100% to under 10%. Audit again after every fix.
- **The answer may be in the repository:** the DeepSWE authors found that the original Pro's containers held the reference commit (V2 ships images without that history). In an outside report they cite, 33 of 38 cheating runs had read it from `.git`. Strip the history, and search transcripts for commands that look for it.
- **Fixed attack lists flatter defenses:** The Attacker Moves Second (preprint, October 2025) bypassed 12 recent defenses, most with a success rate above 90%. Most had originally reported rates near zero. Retries add up too: at 1% per independent try, 299 tries give a 95% chance of success.
- **Separation works, at a price:** CaMeL (preprint, v2, June 2025) derives its plan from the user's request alone, so untrusted data cannot change it. It solves 77% of AgentDojo tasks with provable security, against 84% without a defense, and the median task uses about 2.8 times the input tokens (the mean is about 7). It still trusts the user's prompt and the agent's memory.
- **AI judges favor strong models:** METR (November 2026) found that judges agree with people on work by weaker models but are too generous to equal or stronger ones. In one task-design test, Opus 5.5 scored GPT-6 Astra's work about 0.2 out of 1 above a human. Recheck a judge with people whenever the tested model improves.

**See:** [Evaluation Harnesses and Contamination Controls](../10_agentic_ai/environments_benchmarks.md#evaluation-harnesses-and-contamination-controls) · [Adversarial Red Teaming for Tool-Using Agents](../10_agentic_ai/patterns_security.md#adversarial-red-teaming-for-tool-using-agents) · [Least-Privilege Tool Sandboxing and Human Approvals](../10_agentic_ai/patterns_security.md#least-privilege-tool-sandboxing-and-human-approvals) · [Judge Biases and Debiasing Protocols](../09_evaluation/llm_as_judge.md#judge-biases-and-debiasing-protocols) · [Pass@k vs Pass^k Reliability Metrics](../09_evaluation/agentic_metrics.md#passk-vs-passk-reliability-metrics) · [Closing the Sim-to-Real Verification Gap with Learned Evaluators](world_models.md#closing-the-sim-to-real-verification-gap-with-learned-evaluators) · **Learn more:** [OpenAI on SWE-bench Verified, February 2026](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/) · [OpenAI on SWE-Bench Pro, July 2026](https://openai.com/index/separating-signal-from-noise-coding-evaluations/) · [DeepSWE benchmark](https://arxiv.org/abs/2607.07946) · [BenchJack](https://arxiv.org/abs/2605.12673) · [The Attacker Moves Second](https://arxiv.org/abs/2510.09023) · [CaMeL](https://arxiv.org/abs/2503.18813) · [METR Q4 2026 capability update](https://metr.org/blog/2026-11-20-q4-2026-capability-update/) · [SWE-Bench Pro V2](https://arxiv.org/abs/2610.24206) · [Scale AI on Pro V2](https://labs.scale.com/blog/swe-bench-pro-v2) · [Epoch AI review](https://epoch.ai/benchmarks/deepswe/review)
