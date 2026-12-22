# Agentic Metrics
> Scope: outcome verification, pass@k vs pass^k, trajectory and tool-call quality, cost and latency per success, statistical gates for non-deterministic agents · **Related:** [eval_design.md](eval_design.md) · [gen_retrieval_metrics.md](gen_retrieval_metrics.md) · [llm_as_judge.md](llm_as_judge.md) · **Source:** HG Ch. 16 and 25 + agent benchmark papers

### Task Completion and Outcome Verification

**What:** Task success rate is the share of tasks whose required end state was reached, checked in the environment and not in the agent's closing message. A sound verifier tests two things: the goal holds, and nothing outside the task was changed or broken.

**Why/When:** The primary metric for coding, web, desktop and customer-service agents. SWE-bench runs repository tests, τ-bench compares the final database with a goal state, OSWorld runs a custom script per task, and GAIA checks short exact answers.

**Key eq:** Final state $z_\tau$ of trajectory $\tau$, goal test $\mathrm{goal}$, side-effect test $\mathrm{safe}$, and a verifier with false-positive rate $\mathrm{FPR}$ and false-negative rate $\mathrm{FNR}$:

$$
\mathrm{TSR} = \frac{1}{N} \sum_{\tau} \mathbf{1}[\mathrm{goal}(z_\tau) \wedge \mathrm{safe}(z_\tau)], \qquad \mathrm{TSR}_{\mathrm{obs}} = \mathrm{TSR} (1 - \mathrm{FNR}) + (1 - \mathrm{TSR}) \mathrm{FPR}
$$

**Example:**

```python
before = {"order_7": "paid", "order_8": "paid"}
goal = {"order_7": "refunded"}                     # the only change the user asked for
def verify(after):                                 # (goal reached, no side effects)
    changed = {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)}
    return all(after.get(k) == v for k, v in goal.items()), changed <= goal.keys()
print(verify({"order_7": "refunded", "order_8": "paid"}))  # (True, True)
print(verify({"order_7": "refunded", "order_8": "refunded"}))  # (True, False)
print(verify(before))  # (False, True)
print(round(0.10 * 0.90 + 0.90 * 0.05, 3))  # 0.135
```

**Gotchas & Edge Cases:**

- **"Done" is a claim, not evidence:** the third state is an agent that reported success and changed nothing. Read the database, file system or test result after the run ends, from outside the agent's sandbox.
- **Goal-only checks reward collateral damage:** the second run refunded an extra order and still passes the goal test. Diff the whole state against an allow-list of changes.
- **Verifier errors dominate when agents are weak:** at 10% true success, a verifier with 5% false positives and 10% false negatives reports `0.135`, and a third of those "successes" are false. Audit passes as well as failures.
- **Test suites can be incomplete:** SWE-bench requires the fail-to-pass tests to pass and previously passing tests to keep passing. A patch can satisfy both and still be wrong where no test looks.
- **One golden path is too strict:** comparing with a single reference trajectory fails valid alternatives. Check end states or invariants, and compare trajectories only when the process itself is regulated.
- **Partial credit hides whether anything works:** an average of 0.6 may mean 60% of tasks finished or every task stuck at 60%. Report strict success first and graded progress second.
- **State leaks between tasks:** a leftover file, cookie or database row can solve or break the next task. Reset from a snapshot and verify the reset.
- **Reachable graders get edited:** an agent with write access to the tests can make them pass. Keep tests, expected values and grading code outside the sandbox, and restore test files before scoring.
- **Impossible tasks need a right answer:** OSWorld includes infeasible tasks and credits the agent for declaring failure. Without such items, an agent that never gives up looks better than it is.
- **Infrastructure failures are not agent failures:** separate environment crashes from agent errors, re-run only the crashes under a rule fixed in advance, and publish their count.

**See:** [Programmatic Verifier Co-Generation](../07_rl_for_llms/synthetic_data.md#programmatic-verifier-co-generation) · [Sandboxed Execution Environments and Determinism](../07_rl_for_llms/agentic_rl.md#sandboxed-execution-environments-and-determinism) · [Coding, Web, OS, and Tool-Use Benchmarks](../10_agentic_ai/environments_benchmarks.md#coding-web-os-and-tool-use-benchmarks) · **Learn more:** [SWE-bench (arXiv:2310.06770)](https://arxiv.org/abs/2310.06770) · [OSWorld (arXiv:2404.07972)](https://arxiv.org/abs/2404.07972) · [WebArena (arXiv:2307.13854)](https://arxiv.org/abs/2307.13854) · [GAIA (arXiv:2311.12983)](https://arxiv.org/abs/2311.12983)

---

### Pass@k vs Pass^k Reliability Metrics

**What:** `pass@k` is the chance that at least one of $k$ independent attempts succeeds, so it rises with $k$ and measures search. `pass^k` is the chance that all $k$ attempts succeed, so it falls with $k$ and measures reliability. They are equal only at $k = 1$, or when every task always passes or always fails.

**Why/When:** Report `pass@k` when attempts are cheap and a verifier picks the winner, as in code generation. Report `pass^k` when each user gets one attempt, as in customer service or operations.

**Key eq:** Per task, $n$ recorded trials with $c$ successes and $k \le n$; average the unbiased estimates over tasks:

$$
\widehat{\mathrm{pass@}k} = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}, \qquad \widehat{\mathrm{pass}^{\wedge}k} = \frac{\binom{c}{k}}{\binom{n}{k}}, \qquad \mathbb{E}_{\mathrm{task}}[p^k] \ge (\mathbb{E}_{\mathrm{task}}[p])^k
$$

**Example:**

```python
from math import comb
n, c = 8, 6                                      # one task: 6 successes in 8 trials
pass_at  = lambda k: 1 - comb(n - c, k) / comb(n, k)
pass_hat = lambda k: comb(c, k) / comb(n, k)
print(round(pass_at(2), 3), round(1 - (1 - c / n) ** 2, 3))  # 0.964 0.938
print(round(pass_hat(4), 3), round((c / n) ** 4, 3))  # 0.214 0.316
print(round(1 - 0.3 ** 5, 3), round(0.7 ** 5, 3))  # 0.998 0.168
print(round((1.0 ** 5 + 0.4 ** 5) / 2, 3))  # 0.505
```

**Gotchas & Edge Cases:**

- **One agent, two opposite headlines:** at 70% per-trial success, `pass@5` is `0.998` and `pass^5` is `0.168`. Always print the symbol, the value of $k$ and the single-trial rate together.
- **Plugging in the observed rate is biased:** with 6 of 8 successes, $(c/n)^4$ gives `0.316` against the unbiased `0.214`, while the plug-in `pass@2` is too low (`0.938` against `0.964`). Use the binomial ratios.
- **Averages do not determine reliability:** if half the tasks always pass and half pass 40% of the time, the mean is also 70% but `pass^5` is `0.505`, not `0.168`. Compute per task, then average.
- **`pass@k` assumes a free, perfect picker:** it counts a win if any attempt is right, yet the product must still find that attempt. With no verifier, report majority vote or the score of the attempt you would ship.
- **High reliability needs very high per-run success:** `pass^8` of 90% requires about 98.7% per trial, and a 90% agent gets only 43%. Going from 90% to 99% matters more than it sounds.
- **Trials must be independent:** a shared cache, a fixed seed or temperature 0 makes attempts near-copies, and a shared outage fails them all together. Correlated trials make `pass@k` lower and `pass^k` higher than independent ones would.
- **Small $n$ gives coarse estimates:** with $n = k$, `pass^k` for a task is only 0 or 1. Record more trials than $k$, and put the error bar across tasks.
- **Edge cases of the formula:** when $n - c \lt k$, `pass@k` is 1, and when $c \lt k$, `pass^k` is 0. For $k \gt n$ both are undefined, and a naive implementation divides by zero.
- **More attempts must cost more:** `pass@100` compared with another agent's `pass@1` hides a hundredfold budget. Compare at equal tokens or cost.

**See:** [Best-of-N Sampling and Majority Voting](../08_reasoning/test_time_scaling.md#best-of-n-sampling-and-majority-voting) · [Sampling Diversity and Best-of-N Link](../04_llm_training/decoding.md#sampling-diversity-and-best-of-n-link) · [Jensens Inequality and Concentration Bounds](../00_math/probability_stats.md#jensens-inequality-and-concentration-bounds) · **Learn more:** [τ-bench (arXiv:2406.12045)](https://arxiv.org/abs/2406.12045) · [Codex and HumanEval (arXiv:2107.03374)](https://arxiv.org/abs/2107.03374)

---

### Trajectory Efficiency and Tool-Use Accuracy

**What:** Outcome metrics say whether the agent finished; trajectory metrics say how. Efficiency compares the number of actions with the shortest known successful path. Tool-use accuracy checks that each call picked the right tool, with valid arguments, at a sensible moment.

**Why/When:** Diagnosing why success dropped, cutting wasted calls, and gating changes to tool schemas or prompts. BFCL is the common function-calling suite and covers single, multi-turn and agentic calls in V4 (as of 2026-12).

**Key eq:** Efficiency $\eta$ (not a learning rate), shortest known path $L^\ast$, actions taken $L_{\mathrm{agent}}$, and bags of (tool, arguments) calls with counted intersection $\cap$:

$$
\eta = \frac{L^\ast}{L_{\mathrm{agent}}} \mathbf{1}[\mathrm{success}], \qquad \mathrm{Prec}_{\mathrm{call}} = \frac{\lvert \mathrm{made} \cap \mathrm{needed} \rvert}{\lvert \mathrm{made} \rvert}, \qquad \mathrm{Rec}_{\mathrm{call}} = \frac{\lvert \mathrm{made} \cap \mathrm{needed} \rvert}{\lvert \mathrm{needed} \rvert}
$$

**Example:**

```python
from collections import Counter
needed = [("search", "SFO-JFK"), ("book", "F12")]
made = [("search", "SFO-JFK"), ("search", "SFO-JFK"), ("search", "SFO-LGA"), ("book", "F12")]
ok = sum((Counter(made) & Counter(needed)).values())
print("precision", ok / len(made), "recall", ok / len(needed))  # precision 0.5 recall 1.0
names = {tool for tool, _ in needed}
print("name-only accuracy", sum(t in names for t, _ in made) / len(made))  # name-only accuracy 1.0
print("efficiency", len(needed) / len(made))  # efficiency 0.5
print(round(0.99 ** 50, 3), round(0.95 ** 20, 3))  # 0.605 0.358
```

**Gotchas & Edge Cases:**

- **Checking only the tool name hides waste:** every call in the example uses a valid tool (`1.0`), yet half are repeats or wrong routes. Score name, arguments and timing separately.
- **Small step errors compound:** 99% per-step reliability over 50 dependent steps gives `0.605`, and 95% over 20 steps gives `0.358`. The formula assumes no recovery, so also measure how often the agent repairs its own mistakes.
- **Efficiency averaged over successes only is misleading:** an agent that solves just the easy tasks looks lean. Score failures as 0, or report efficiency beside success on the same task set.
- **The shortest path is an estimate:** human or scripted references are often beatable, which gives $\eta \gt 1$. Update $L^\ast$ when a shorter valid run appears, and version the reference.
- **Extra steps can be good:** reading before writing, running tests and asking for confirmation all lower $\eta$. Exempt verification actions, or the metric will train them away.
- **String equality on arguments is too strict:** key order, defaults, `"5"` against `5`, and equivalent dates cause false errors. Parse against the schema, normalize, then compare.
- **Valid arguments can be wrong:** schema validation accepts a well-formed ID of the wrong customer. Combine syntax checks with state checks.
- **Not calling is a decision too:** include prompts where no tool fits, a required value is missing, or the answer is already known. Otherwise an agent that always calls something scores well.
- **Parallel calls have no order:** sequence matching penalizes harmless reordering. Compare sets inside a parallel block and enforce order only where a real dependency exists.
- **Step counts depend on the harness:** one agent's batch edit is another's ten calls. Compare agents under one action definition, or compare tokens and time instead.

**See:** [Long-Horizon Credit Assignment and Step Rewards](../07_rl_for_llms/agentic_rl.md#long-horizon-credit-assignment-and-step-rewards) · [Tool Integration, Schemas, and Error Recovery](../10_agentic_ai/harness_loops.md#tool-integration-schemas-and-error-recovery) · [Outcome vs Process Reward Models](../07_rl_for_llms/reward_models.md#outcome-vs-process-reward-models) · **Learn more:** [Berkeley Function-Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html)

---

### Cost, Latency, and Token-Budget Metrics

**What:** Efficiency metrics price each success, counting failed runs, retries, tool fees and human review. Because the growing history is re-sent at every step, input tokens rise roughly with the square of the number of steps, so long runs cost far more than their length suggests.

**Why/When:** Choosing between a cheap model with retries and an expensive one, setting step and token budgets, and reporting benchmarks as success against cost instead of one number.

**Key eq:** Steps $T$, starting context $b$ tokens, growth $g$ tokens per step, output $o$ tokens per step, token prices $c_{\mathrm{in}}, c_{\mathrm{out}}$, and success probability $p$ with independent, detected failures:

$$
C_{\mathrm{run}} = c_{\mathrm{in}} \Big( bT + g \frac{T(T-1)}{2} \Big) + c_{\mathrm{out}} oT, \qquad C_{\mathrm{success}} = \frac{\mathbb{E}[C_{\mathrm{run}}]}{p}
$$

**Example:**

```python
def run_cost(steps, base=4000, grow=1500, out=300, p_in=3e-6, p_out=15e-6):
    tokens_in = sum(base + grow * t for t in range(steps))   # history is re-sent every step
    return tokens_in, round(tokens_in * p_in + steps * out * p_out, 2)
print(run_cost(10))  # (107500, 0.37)
print(run_cost(20))  # (365000, 1.19)
print(run_cost(40))  # (1330000, 4.17)
cheap, strong = (0.20, 0.50), (0.30, 0.90)                   # (cost per run, success rate)
print([round(c / p, 3) for c, p in (cheap, strong)])  # [0.4, 0.333]
```

**Gotchas & Edge Cases:**

- **Four times the steps costs eleven times as much:** at these illustrative prices, 10 steps cost `$0.37` and 40 steps cost `$4.17`. Compact or offload history before raising the step limit.
- **Cost per run ranks agents wrongly:** the cheap agent costs two thirds as much per run but `0.4` per success against `0.333`. Divide total spend, failures included, by verified successes.
- **The retry formula needs a detector:** $C/p$ holds only if failures are noticed and attempts are independent. Undetected failures cost the damage they cause, and a task with $p = 0$ burns the whole budget.
- **Averages hide the tail:** a log-normal latency with a 20-second median can have a 33-second mean and a 104-second p95. Report p50, p95 and the timeout rate.
- **Timeouts censor the data:** dropping runs that hit the limit makes latency look better as the agent gets worse. Count them as failures, at the full cost and time they consumed.
- **Caching changes the bill, not the token count:** if 90% of input is read from cache at a tenth of the price, input cost falls to 19%. State whether costs assume a warm cache, and record cached and fresh tokens separately.
- **Hidden tokens are billed:** reasoning tokens, tool schemas, retries inside the SDK, sub-agents and judge calls often sit outside the visible transcript. Reconcile against provider usage records.
- **Prices move:** a cost column goes stale within months. Store raw token counts by type with the model version and price date, and recompute.
- **Budgets change the behaviour being measured:** an agent told its remaining budget may stop early or skip checks. Compare at a fixed budget, and plot success against budget.
- **Task length is not runtime:** METR's 50% time horizon is the human time for tasks a model completes half of the time, not how long the agent ran. Their 80% horizons were 4 to 6 times shorter.

**See:** [Disaggregated Serving and Latency SLAs](../05_llm_systems/inference_serving.md#disaggregated-serving-and-latency-slas) · [Prefix Caching and RadixAttention](../05_llm_systems/inference_serving.md#prefix-caching-and-radixattention) · [Agent FinOps, Caching, SLOs, and Observability](../10_agentic_ai/production_agentops.md#agent-finops-caching-slos-and-observability) · [Termination Engineering, Escalation, and Loop Economics](../10_agentic_ai/harness_loops.md#termination-engineering-escalation-and-loop-economics) · **Learn more:** [METR time horizons (arXiv:2503.14499)](https://arxiv.org/abs/2503.14499) · [Terminal-Bench](https://www.tbench.ai/)

---

### Evaluating Non-Deterministic Agents at Scale

**What:** The same agent on the same task can pass today and fail tomorrow, so a test must judge a distribution of runs. A statistical oracle repeats the task $N$ times and passes if at least $m$ runs succeed. Choosing $N$ and $m$ sets how often good agents fail and bad ones slip through.

**Why/When:** CI gates for prompt, model, tool or harness changes, nightly regression suites, and safety invariants that must hold on every run.

**Key eq:** True success rate $p$, gate of $m$ out of $N$, zero-failure upper bound at 95% confidence, and the variance of a suite mean over $J$ tasks with $N$ runs each:

$$
P(\mathrm{gate\ passes}) = \sum_{i=m}^{N} \binom{N}{i} p^i (1-p)^{N-i}, \qquad p_{\mathrm{fail}} \le 1 - 0.05^{1/N} \approx \frac{3}{N}, \qquad \mathrm{Var} = \frac{\sigma_{\mathrm{task}}^2}{J} + \frac{\sigma_{\mathrm{run}}^2}{JN}
$$

**Example:**

```python
from math import comb
def gate(p, N, m):                                 # chance that at least m of N runs succeed
    return round(sum(comb(N, i) * p**i * (1 - p)**(N - i) for i in range(m, N + 1)), 3)
print("need 8/10: ", gate(0.9, 10, 8), gate(0.7, 10, 8))  # need 8/10:  0.93 0.383
print("need 40/50:", gate(0.9, 50, 40), gate(0.7, 50, 40))  # need 40/50: 0.991 0.079
bound = [round(1 - 0.05 ** (1 / N), 3) for N in (10, 50, 300)]
print("0 failures, true rate up to", bound)  # 0 failures, true rate up to [0.259, 0.058, 0.01]
```

**Gotchas & Edge Cases:**

- **Ten runs cannot separate 90% from 70%:** the 8-of-10 gate passes a regressed 70% agent `0.383` of the time. With 50 runs and the same 80% threshold that falls to `0.079`.
- **A perfect record is not proof of safety:** zero failures in 10 runs is consistent with a true failure rate of 25.9%, and in 50 runs with 5.8%. Showing a rate below 1% takes about 300 clean runs.
- **Rerun-until-green breaks the gate:** three tries at the 8-of-10 gate let the 70% agent through 76% of the time. Fix the number of runs in advance and keep every result.
- **Many gates fail together by chance:** if 100 tests each pass 99% of the time, the whole suite is green only 37% of the time. Gate on an aggregate, or set per-test limits with multiplicity in mind.
- **More runs do not replace more tasks:** with equal task and run variance of 0.1, 20 tasks times 50 runs give a standard error near 0.071, while 200 tasks times 5 runs give 0.024 for the same 1,000 runs.
- **Replaying a trace does not test the agent:** a recorded trajectory checks only that the old path is repeated. Assert invariants instead, such as "backup before delete" or "never calls the payment tool twice".
- **Live tools add their own noise:** search results, clocks and rate limits change between runs. Use recorded or simulated responses for regression, plus a small live suite to catch drift in the tools.
- **Fixed seeds and temperature 0 do not remove variance:** batching, hardware and provider updates still change outputs, and a pinned seed tests only one path. Measure the spread of outcomes instead.
- **Simulated users are part of the test:** an LLM playing the customer adds its own errors and drifts when its model changes. Pin its version and audit failed dialogues for simulator mistakes.
- **Old baselines expire:** comparing today's run with last month's number mixes the change with environment drift. Run old and new versions interleaved, on the same tasks and the same day.

**See:** [Statistical Power, Sample Sizing, and Confidence Intervals](eval_design.md#statistical-power-sample-sizing-and-confidence-intervals) · [LLN, CLT, and Confidence Intervals](../00_math/probability_stats.md#lln-clt-and-confidence-intervals) · [Release Engineering for Coupled Agent Changes](../10_agentic_ai/production_agentops.md#release-engineering-for-coupled-agent-changes) · [Chaos Engineering and Fault Injection for Agents](../10_agentic_ai/production_agentops.md#chaos-engineering-and-fault-injection-for-agents) · **Learn more:** [τ-bench (arXiv:2406.12045)](https://arxiv.org/abs/2406.12045) · [Terminal-Bench](https://www.tbench.ai/) (version 4.1 as of 2026-12)
