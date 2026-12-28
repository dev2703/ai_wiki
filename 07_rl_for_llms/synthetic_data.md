# Synthetic Data and Curricula
> Scope: task and environment synthesis, verifier co-generation, rejection-sampling self-training, difficulty calibration and self-play · **Related:** [README.md](README.md) · [reward_models.md](reward_models.md) · [agentic_rl.md](agentic_rl.md) · **Source:** HG Ch. 14 + self-training literature

### Synthetic Task and Environment Generation

**What:** A data engine uses models and programs to produce tasks an agent can execute and a program can check, seeded from repositories, API schemas, documents or failed episodes. It mines real artifacts, perturbs working ones, or generates the environment itself. A useful task is executable, checkable and informative for the current policy.

**Why/When:** Feeds agent RL and SFT when hand-written tasks run out: injected software bugs, synthesized tool-call dialogs, and self-generated instruction data.

**Key eq:** With $p_k$ the survival rate of filter $k$ (conditional on earlier filters), $c_{\mathrm{env}}$ a one-time environment cost and $c_{\mathrm{gen}}$ the cost per proposal:

$$
N_{\mathrm{usable}} = N_{\mathrm{proposed}} \prod_{k} p_k
$$

$$
c_{\mathrm{task}} = \frac{c_{\mathrm{env}} + N_{\mathrm{proposed}} c_{\mathrm{gen}}}{N_{\mathrm{usable}}}
$$

**Example:**

```python
mutants = {"minus": lambda x, y: x - y, "swap": lambda x, y: y + x,
           "times": lambda x, y: x * y, "abs": lambda x, y: abs(x) + abs(y)}
tests = [((2, 2), 4), ((0, 0), 0), ((1, 3), 4)]
fails = {n: [a for a, out in tests if f(*a) != out] for n, f in mutants.items()}
print([n for n in fails if fails[n]])  # ['minus', 'times']
print(fails["minus"], fails["times"])  # [(2, 2), (1, 3)] [(1, 3)]
```

**Gotchas & Edge Cases:**

- **A surviving mutant is not automatically harmless:** `swap` is equivalent to addition, but `abs` is a real bug these tests cannot see. Bug-injection yield is bounded by test coverage.
- **Instructions leak the answer:** Text back-translated from a diff can name the line or quote the fix. Screen instructions against the reference solution.
- **Underspecified instructions:** Several end states satisfy the request but only one is accepted, causing false fails. Require that the instruction determine the checked outcome.
- **Environments that do not build or differ from deployment:** Unpinned dependencies make tasks rot. Validate build and reset before spending solver rollouts.
- **Narrowing task distribution:** Generators repeat templates, tools and files. Deduplicate near-copies and track category and tool entropy, not only task count.
- **Benchmark contamination:** Generators can reproduce test items unintentionally; Yang et al. report rephrased versions of 12.8% of HumanEval problems in CodeAlpaca. Exact-match and n-gram filters miss paraphrases.
- **Replacing real data with synthetic:** Recursive training on model output loses distribution tails. Accumulate alongside human and mined data, and keep real traces in evaluation.
- **No provenance:** Without generator version, seed, verifier and audit status per task, a regression or reward hack cannot be traced to its source.
- **Mined data carries obligations:** Repositories and user traces bring licenses, secrets and personal data; filter before they become training tokens.

**See:** [Programmatic Verifier Co-Generation](#programmatic-verifier-co-generation) · [Sandboxed Execution Environments](agentic_rl.md#sandboxed-execution-environments-and-determinism) · [Agentic Environment Design and OpenEnv Interfaces](../10_agentic_ai/environments_benchmarks.md#agentic-environment-design-and-openenv-interfaces) · **Learn more:** [Self-Instruct (arXiv:2212.10560)](https://arxiv.org/abs/2212.10560)

### Programmatic Verifier Co-Generation

**What:** The engine writes each success check alongside its task, using privileged information hidden from the solver, then tests the check before training. Checks are execution tests, state or trace assertions, or rubrics. They err two ways: false passes accept wrong work; false fails reject correct work.

**Why/When:** In RLVR the verifier is the reward function, so optimization actively searches out its false passes.

**Key eq:** Admit verifier $V$ only if it passes the reference and fails every known-bad solution in $\mathcal{B}$. With $q$ the fraction of solutions truly correct, TPR one minus the false-fail rate and FPR the false-pass rate:

$$
V(y_{\mathrm{ref}}) = 1 \quad \text{and} \quad V(y) = 0 \quad \text{for all} \quad y \in \mathcal{B}
$$

$$
P(\mathrm{correct} \mid \mathrm{pass}) = \frac{\mathrm{TPR} \cdot q}{\mathrm{TPR} \cdot q + \mathrm{FPR} \cdot (1 - q)}
$$

**Example:**

```python
weak = lambda f: f([3, 1, 2]) is not None
strong = lambda f: all(f(x) == sorted(x) for x in ([3, 1, 2], [2, 2, 1], []))
bad = [lambda x: x, lambda x: sorted(set(x)), lambda x: [1, 2, 3]]
print(weak(sorted), [weak(b) for b in bad])  # True [True, True, True]
print(strong(sorted), [strong(b) for b in bad])  # True [False, False, False]
q, tpr, fpr = 0.1, 0.95, 0.10
print(round(tpr * q / (tpr * q + fpr * (1 - q)), 3))  # 0.514
```

**Gotchas & Edge Cases:**

- **Reference-only validation admits lenient checks:** `weak` passes the reference and everything else. Require known-bad rejection too: unchanged input, no-op, partial fix and hard-coded outputs.
- **Low base rates ruin precision:** Above, a 10% false-pass rate makes almost half of all "passes" wrong when only 10% of attempts are correct.
- **Correlated blind spots:** One model writing task, reference and tests can share the same misunderstanding and pass every self-check. Cross-check with a different model or executor and audit samples by hand.
- **Tests that do not discriminate:** A test every candidate passes carries no signal. Run mutation tests and many sampled solutions; keep checks whose outcome varies with correctness.
- **Exact matching causes false fails:** `0.5`, `1/2` and a reordered valid JSON object may all be correct. Canonicalize, and compare numbers with tolerances.
- **State checks ignore the path:** A forbidden action that leaves no trace goes unpunished. Add trace assertions such as "no refund before identity verification".
- **Verifier shares the agent's process:** The solution can monkeypatch equality, exit with status 0 or read expected values. Run checks in a separate, clean process.
- **Audit accuracy decays under RL:** A verifier that looks accurate on fixed samples may still be exploitable, especially a model-based one. Re-audit high-reward trajectories during training.
- **Rubrics inherit judge weaknesses:** Score specific yes/no criteria one at a time, and reserve them for what tests and state checks cannot reach.

**See:** [Rule-Based Verifiers for RLVR](reward_models.md#rule-based-verifiers-for-rlvr) · [Agentic RL Failure Modes](agentic_rl.md#agentic-rl-failure-modes-and-reward-gaming) · **Learn more:** [Absolute Zero: executor-validated tasks (arXiv:2505.03335)](https://arxiv.org/abs/2505.03335)

### Rejection Sampling Fine-Tuning and STaR

**What:** Sample several solutions per problem, keep those a verifier or reward model accepts, fine-tune on them, and repeat. STaR adds rationalization: for failed problems, it prompts with the correct answer, keeps reasoning that reaches it, then trains on that reasoning without the hint.

**Why/When:** A simpler alternative or warm-up to online PPO or GRPO using ordinary SFT infrastructure, as in STaR, ReST and ReST-EM.

**Key eq:** With $V$ the acceptance test and $k$ the iteration; with $m$ independent samples and per-sample solve rate $p$, the last line gives the chance of at least one success:

$$
\mathcal{D}_k = \lbrace (x, y) : y \sim \pi_{\theta_k}(\cdot \mid x), V(x, y) = 1 \rbrace
$$

$$
\theta_{k+1} = \arg\max_{\theta} \sum_{(x, y) \in \mathcal{D}_k} \log \pi_{\theta}(y \mid x)
$$

$$
P(\mathrm{any}) = 1 - (1 - p)^m
$$

**Example:**

```python
import numpy as np
p, m = np.array([0.9, 0.5, 0.1, 0.0]), 8
keep_all = m * p
keep_one = 1 - (1 - p) ** m
print(keep_one.round(3).tolist())  # [1.0, 0.996, 0.57, 0.0]
print((keep_all / keep_all.sum()).round(3).tolist())  # [0.6, 0.333, 0.067, 0.0]
print((keep_one / keep_one.sum()).round(3).tolist())  # [0.39, 0.388, 0.222, 0.0]
```

**Gotchas & Edge Cases:**

- **Easy problems dominate the dataset:** Keeping every success gives the easiest problem 60% of examples above. Cap accepted samples per problem and deduplicate.
- **Unsolved problems contribute nothing:** A problem with $p = 0$ never enters the data through sampling. Use rationalization, hints or easier intermediate tasks.
- **Right answer, wrong reasoning:** Outcome filtering keeps lucky guesses and cancelling errors, especially for multiple-choice or yes/no answers.
- **Hint left in the training prompt:** Rationalized traces must be paired with the original question, or the model learns to depend on an answer absent at inference.
- **Post-hoc rationalizations:** Given the answer, the model may assert it without a valid derivation. Check steps or spot-audit these traces separately from ordinary successes.
- **Compounding overfit across rounds:** Continuing from the previous fine-tune on its own outputs narrows diversity. STaR restarts from the original pretrained model each iteration.
- **False passes get imitated:** Every verifier hole becomes a positive training example; audit accepted traces before each round.
- **Successful trajectories include bad turns:** Filtered SFT on agent runs also imitates dead ends and redundant calls inside them. Mask or trim turns when you can judge them.
- **Name collision:** This filter is not the token-level rejection sampling of speculative decoding, which exactly preserves the target distribution; verifier filtering deliberately changes it.

**See:** [SFT as RL Ceiling](../04_llm_training/sft.md#sft-as-rl-ceiling-and-format-priming) · teacher-generated traces: [Knowledge Distillation](../04_llm_training/compression.md#knowledge-distillation) · [Best-of-N Sampling and Majority Voting](../08_reasoning/test_time_scaling.md#best-of-n-sampling-and-majority-voting) · **Learn more:** [STaR (arXiv:2203.14465)](https://arxiv.org/abs/2203.14465) · [ReST (arXiv:2308.08998)](https://arxiv.org/abs/2308.08998) · [ReST-EM (arXiv:2312.06585)](https://arxiv.org/abs/2312.06585)

### Difficulty Calibration and Failure-Driven Curricula

**What:** Group-based outcome RL learns from a task when the policy sometimes succeeds and sometimes fails. Calibration estimates pass rates, filters or reweights toward informative tasks, and seeds new ones from recent failures. Pass rates move as the policy improves, so estimates need refreshing.

**Why/When:** Appears as DAPO dynamic sampling, learning-progress category schedulers and self-evolving web-agent curricula such as WebRL.

**Key eq:** With binary reward, pass rate $p_i$ and group size $G$; for category $c$, value $u_c$, mean absolute advantage $g_c$, step size $\alpha$ and temperature $T$ (SEC-style):

$$
\mathrm{Var}[r_i] = p_i (1 - p_i), \qquad P(\mathrm{mixed \ group}) = 1 - p_i^{G} - (1 - p_i)^{G}
$$

$$
u_c \leftarrow u_c + \alpha (g_c - u_c), \qquad P(c) \propto \exp(u_c / T)
$$

**Example:**

```python
import numpy as np
p, G = np.array([0.01, 0.1, 0.5, 0.9, 0.99]), 8
print("var:", (p * (1 - p)).round(3).tolist())                 # var: [0.01, 0.09, 0.25, 0.09, 0.01]
print("mixed:", (1 - p**G - (1 - p)**G).round(3).tolist(), "p0.1_all0:", round(0.9**G, 3))
# mixed: [0.077, 0.57, 0.992, 0.57, 0.077] p0.1_all0: 0.43
u = np.array([0.5, 0.5, 0.5])                                  # SEC values: [easy, mid, hard]
g = np.array([0.1, 0.8, 0.2])                                  # measured mean |advantage|
u_new = u + 0.5 * (g - u)                                      # alpha = 0.5
w = np.exp((u_new - u_new.max()) / 0.2); prob = w / w.sum()    # T = 0.2
print("u_new:", u_new.round(2).tolist(), "P(c):", prob.round(3).tolist())
# u_new: [0.3, 0.65, 0.35] P(c): [0.124, 0.716, 0.16]
```

**Gotchas & Edge Cases:**

- **Small samples discard learnable tasks:** A task with $p = 0.1$ shows 0 passes in 8 tries 43% of the time. Do not delete on one estimate; park it and re-test.
- **Variance is not the mixed-group probability:** At $p = 0.1$ and $G = 8$ the variance is only 0.09, yet 57% of groups still give a nonzero advantage.
- **Stale pass rates:** Estimates from an old checkpoint or reference model misclassify tasks. Store the checkpoint with each estimate and refresh.
- **Noise looks informative:** Guessable yes/no tasks and flaky verifiers sit near $p = 0.5$ and attract sampling forever. Check reference determinism and guess rate.
- **Failures are full of broken tasks:** Mining failed episodes over-selects unsolvable or mis-specified items. Require a passing reference before deriving new tasks.
- **Forgetting mastered skills:** Dropping every solved task removes the pressure to keep solving it. Reserve a replay share of easier tasks.
- **Curriculum narrows onto one family:** A high-signal category can absorb the batch. Set a per-family cap and an exploration floor.
- **Judged difficulty is not measured difficulty:** A model critic's difficulty score can be badly calibrated; compare it with observed pass rates.
- **Training success rate stops measuring progress:** Adaptive sampling holds it near the target band by design. Evaluate on a fixed set.

**See:** [DAPO and Dr GRPO Fixes](policy_optimization.md#dapo-and-dr-grpo-fixes) · [Self-Play Loops](#self-play-proposer-solver-loops-and-collapse-prevention) · **Learn more:** [SEC (arXiv:2505.14970)](https://arxiv.org/abs/2505.14970) · [WebRL (arXiv:2411.02337)](https://arxiv.org/abs/2411.02337)

### Self-Play Proposer-Solver Loops and Collapse Prevention

**What:** One model, or two copies, alternates between proposing tasks and solving them, rewarding proposals near the solver's limit. Executors, real tests or retrieved evidence ground the answers. Without grounding, diversity control and real anchor data, the loop can drift toward repetitive, trivial or mislabeled tasks.

**Why/When:** Used by Absolute Zero (code executor), R-Zero (majority-vote labels) and self-play bug injection and repair for software agents.

**Key eq:** With $\bar{r}$ the solver's mean success and $\hat{p}$ the fraction of solver samples agreeing with the majority answer; Absolute Zero learnability and R-Zero uncertainty rewards (before penalties):

$$
r_{\mathrm{AZ}} = (1 - \bar{r}) \mathbb{1}[\bar{r} \gt 0], \qquad r_{\mathrm{RZ}} = 1 - 2 \lvert \hat{p} - 1/2 \rvert
$$

**Example:**

```python
import numpy as np
x = np.array([0.0, 0.125, 0.5, 1.0])
print(np.where(x > 0, 1 - x, 0.0).tolist())  # [0.0, 0.875, 0.5, 0.0]
print((1 - 2 * np.abs(x - 0.5)).tolist())  # [0.0, 0.25, 1.0, 0.0]
votes = ["12", "12", "15", "12", "9"]
label = max(votes, key=votes.count)
print(label, votes.count(label) / len(votes))  # 12 0.6
```

**Gotchas & Edge Cases:**

- **Majority vote is not ground truth:** A consistent misconception outvotes the right answer. R-Zero's reported pseudo-label accuracy fell from 79.0% to 63.0% by the third iteration.
- **Proposer games solver failure:** Unsolvable or ambiguous questions earn adversarial reward. Require a validity certificate: executor output, a passing reference or supporting evidence.
- **The two rewards build different curricula:** Absolute Zero favors the hardest task still solved at least once; R-Zero peaks at 50% agreement. Do not treat them as interchangeable.
- **Drift to cheap proposals:** SSR reports that plain bug-injection prompts collapsed toward one-line edits. Monitor edit size, bug type and task length, not only proposer reward.
- **Mode collapse:** The proposer repeats whatever scores well. Penalize similarity, deduplicate and measure embedding coverage.
- **Replacing instead of accumulating:** Training only on the latest generation loses rare cases. Keep original human and real data in every mixture.
- **Self-judging shares blind spots:** When the model is its own reward model, length and style biases can self-reinforce. Anchor with external labels.
- **Rising reward can mean a broken verifier:** Track a fixed, human-verified evaluation set and freeze the engine when it diverges from training reward.
- **Both roles move together:** Shared weights mean a solver update also changes the proposer, so difficulty estimates age quickly. Version generated tasks by policy checkpoint.

**See:** [Difficulty Calibration](#difficulty-calibration-and-failure-driven-curricula) · [Verifier Co-Generation](#programmatic-verifier-co-generation) · **Learn more:** [Absolute Zero (arXiv:2505.03335)](https://arxiv.org/abs/2505.03335) · [R-Zero (arXiv:2508.05004)](https://arxiv.org/abs/2508.05004) · [SSR (arXiv:2512.18552)](https://arxiv.org/abs/2512.18552) · [Self-Rewarding Language Models (arXiv:2401.10020)](https://arxiv.org/abs/2401.10020)
