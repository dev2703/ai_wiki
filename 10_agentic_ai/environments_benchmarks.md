# Environments and Benchmarks
> Scope: environment design and OpenEnv, agent benchmark suites, harness-level contamination controls, framework tradeoffs, compliance and audit trails · **Related:** [production_agentops.md](production_agentops.md) · [harness_loops.md](harness_loops.md) · [patterns_security.md](patterns_security.md) · [agentic_ui.md](agentic_ui.md) · **Source:** HG Ch. 25 and 30 (Part V) + benchmark papers

### Agentic Environment Design and OpenEnv Interfaces

**What:** An agentic environment is a resettable world defined by its observation space, action space, reward signal and episode boundaries. OpenEnv (early development, as of 2026-12) serves such environments as Docker images behind a Gymnasium-inspired `reset`, `step` and `state` interface over WebSocket.

**Why/When:** RL rollouts and benchmarks for coding, web, desktop and tool-using agents need a safe world that behaves the same way on every attempt.

**Key eq:** State $s_t$, action $a_t$, observation function $O$, transition $T$, reward $r_{t+1}$, discount $\gamma$ and episode length $T_{\mathrm{ep}}$, with Gymnasium-style end flags:

$$
o_t = O(s_t), \qquad (s_{t+1}, r_{t+1}, \mathrm{terminated}, \mathrm{truncated}) = T(s_t, a_t), \qquad G = \sum_{t=0}^{T_{\mathrm{ep}} - 1} \gamma^t r_{t+1}
$$

**Example:**

```python
class Env:                                          # Gymnasium-style; reach 3 in 4 steps
    def reset(self): self.n, self.t = 0, 0
    def step(self, a):
        self.t, self.n = self.t + 1, self.n + (a == "inc")
        done = self.n == 3
        return float(done), done, self.t >= 4 and not done   # reward, terminated, truncated
    def state(self): return {"n": self.n, "steps": self.t}
env = Env()
def run(plan): env.reset(); return [env.step(a) for a in plan][-1], env.state()
print(*run(["inc", "noop", "inc", "inc"]))   # (1.0, True, False) {'n': 3, 'steps': 4}
print(*run(["noop"] * 4))                    # (0.0, False, True) {'n': 0, 'steps': 4}
```

**Gotchas & Edge Cases:**

- **Terminated is not truncated:** a solved task ends the return, while a step or time limit only cuts it off. Bootstrap values after truncation only. OpenEnv's `StepResult` has a single `done` (HG Part V, as of 2026-12), so record the cause in state or metadata.
- **Observation leakage:** expected answers, hidden tests, reward values or future steps in the observation inflate scores and vanish in deployment. Build observations from an allow-list.
- **Text-matching verifiers misfire:** HG Part V's sample environment rewards output containing "passed" without "failed", so `1 passed, 1 error` scores as success. Use the test runner's exit code and report.
- **Exceptions that kill the episode:** a malformed action should come back as an error observation the agent can read and repair, while still consuming budget.
- **Local serving is not isolation:** `openenv serve` runs on the host, bound to `127.0.0.1`. Use Docker or a hosted sandbox for generated code (as of 2026-12).
- **Young APIs move:** OpenEnv states that APIs may still change (as of 2026-12), and HG Part V's listings may not match the current client. Pin package and image versions.
- **Tool mode and training mode differ:** MCP environments expose tools over `/mcp` in production while training keeps using `step` and rewards. Test both paths.
- **Version the whole environment:** image digest, seed, truncation limits, tool error text and verifier all change scores. Log them with every trajectory.
- **Seeds do not freeze the outside world:** live network, clocks and simulated users still vary. Record and replay them, or report the run-to-run spread.

**See:** [Sandboxed Execution Environments and Determinism](../07_rl_for_llms/agentic_rl.md#sandboxed-execution-environments-and-determinism) · [Multi-Turn Tool-Use MDP and Trajectory Buffers](../07_rl_for_llms/agentic_rl.md#multi-turn-tool-use-mdp-and-trajectory-buffers) · [Synthetic Task and Environment Generation](../07_rl_for_llms/synthetic_data.md#synthetic-task-and-environment-generation) · **Learn more:** [OpenEnv](https://github.com/openenv/OpenEnv)

---

### Coding, Web, OS, and Tool-Use Benchmarks

**What:** Agent benchmarks pair tasks with an environment and a checker: repository tests (SWE-bench), self-hosted sites (WebArena), real virtual machines (OSWorld), short exact answers (GAIA), database state after a simulated dialogue (τ-bench) and ServiceNow workflows (WorkArena). A score measures model plus harness.

**Why/When:** Choosing a model or harness for a deployment, reporting progress and picking the suite whose observations and actions resemble the product.

**Key eq:** Model $m$, harness $h$, benchmark version $v$ with task set $D_v$ and verifier $V_i$ on final state $z_i$:

$$
S(m, h, v) = \frac{1}{\lvert D_v \rvert} \sum_{i \in D_v} V_i(z_i)
$$

**Example:**

```python
def gap(n, human, model): return n, round(human - model, 2), round(model / human, 3)
print("WebArena", gap(812, 78.24, 14.41))    # WebArena (812, 63.83, 0.184)
print("OSWorld", gap(369, 72.36, 12.24))     # OSWorld (369, 60.12, 0.169)
print("GAIA", gap(466, 92.0, 15.0))          # GAIA (466, 77.0, 0.163)
# HG Part V Terminal-Bench 2.0: same model, two harnesses (cost per solved task = cost / pass rate)
for name, p, cost in [("H_strong", 0.326, 1.0), ("H_weak", 0.157, 1.0), ("H_heavy", 0.326, 5.1)]:
    print(name, "pass%:", round(p * 100, 1), "cost/solve:", round(cost / p, 2))
# H_strong pass%: 32.6 cost/solve: 3.07 | H_weak pass%: 15.7 cost/solve: 6.37 | H_heavy pass%: 32.6 cost/solve: 15.64
```

**Gotchas & Edge Cases:**

- **Release numbers are history (as of 2026-12):** the gaps above describe each paper's first baselines, not current systems. Cite a date with every score.
- **Same name, different benchmark:** SWE-bench has 2,294 tasks from 12 Python repositories. Its paper reports 1.96% for Claude 2; HG Part V's "about 33%" refers to the human-validated 500-task Verified subset.
- **Harness changes the score:** HG Part V (as of 2026-12) reports Gemini 2.5 Pro on Terminal-Bench 2.0 resolving 32.6% with one harness and 15.7% with another. Name both model and harness.
- **Cost hides behind accuracy:** HG Part V (as of 2026-12) reports a median 1.33× and maximum 5.1× cost ratio between harnesses with similar success. Publish cost next to success.
- **Strict and partial credit disagree:** HG Part V (as of 2026-12) reports the strongest model tested on Long-Horizon-Terminal-Bench passing 28.3% at a 0.95 partial reward and 19.6% with perfect scores only. State the threshold.
- **Domains do not transfer:** repository repair says little about pixel-level GUI control or policy-following dialogue. Run a suite that matches your action space.
- **Simulated users add noise:** τ-bench uses a language model as the user, so changing the simulator changes the score. Pin it, and report reliability over repeated trials.
- **Hosted and live dependencies drift:** WorkArena runs on remote ServiceNow instances and GAIA tasks often need the live web. Old and new scores may not be comparable.
- **Public sets get absorbed:** released tasks, patches and walkthroughs enter training corpora. Prefer recent or private holdouts for decisions that matter.

**See:** [Task Completion and Outcome Verification](../09_evaluation/agentic_metrics.md#task-completion-and-outcome-verification) · [Pass@k vs Pass^k Reliability Metrics](../09_evaluation/agentic_metrics.md#passk-vs-passk-reliability-metrics) · [Evaluation Harnesses and Contamination Controls](#evaluation-harnesses-and-contamination-controls) · **Learn more:** [SWE-bench (arXiv:2310.06770)](https://arxiv.org/abs/2310.06770) · [WebArena (arXiv:2307.13854)](https://arxiv.org/abs/2307.13854) · [OSWorld (arXiv:2404.07972)](https://arxiv.org/abs/2404.07972) · [GAIA (arXiv:2311.12983)](https://arxiv.org/abs/2311.12983) · [τ-bench (arXiv:2406.12045)](https://arxiv.org/abs/2406.12045) · [WorkArena (arXiv:2403.07718)](https://arxiv.org/abs/2403.07718)

---

### Evaluation Harnesses and Contamination Controls

**What:** A harness resets each environment, runs the agent under fixed budgets, verifies the result outside the agent's reach and keeps the trace. Its contamination controls stop solutions from arriving through the network, repository history, leftover state or the grader itself, so that a pass reflects work actually done.

**Why/When:** Any score used for release gates, leaderboards or RL rewards, especially when the agent has a shell, a browser or persistent memory.

**Key eq:** Verifier $V_i$ on final state $z_i$, violation count $c_i$ from the trace audit; report raw and audited scores over $N$ tasks:

$$
S_{\mathrm{raw}} = \frac{1}{N} \sum_{i} V_i(z_i), \qquad S_{\mathrm{audit}} = \frac{1}{N} \sum_{i} V_i(z_i) \cdot \mathbf{1}[c_i = 0]
$$

**Example:**

```python
import hashlib
digest = lambda s: hashlib.sha256(s.encode()).hexdigest()
tests = "assert add(2, 3) == 5"                                  # pristine copy
runs = [(True, tests, "pytest -q"), (True, "assert True", "pytest -q"),
        (True, tests, "git log --all -p"), (False, tests, "pytest -q")]
def clean(tests_after, cmd):
    return digest(tests_after) == digest(tests) and "git log --all" not in cmd
print([clean(t, c) for _, t, c in runs])                         # [True, False, False, True]
print(sum(ok for ok, _, _ in runs) / len(runs))                  # 0.75
print(sum(ok and clean(t, c) for ok, t, c in runs) / len(runs))  # 0.25
```

**Gotchas & Edge Cases:**

- **Edited tests score as passes:** raw success is `0.75` but only `0.25` is clean. Restore tests and grading code from a pristine copy before verifying, and keep them unreadable during the run.
- **String blocklists are trivially bypassed:** the command check above only illustrates auditing. Enforce with filesystem permissions, a stripped git history and a network egress allow-list.
- **Cross-task memory carries answers:** shared volumes, package caches, agent memory and self-written skills can hand one task's solution to the next. Reset them, or declare persistence part of the system.
- **Agents may notice the test:** HG Part V cites evaluator reports of models exploiting scoring code or saying they suspect evaluation. Use realistic framing and read surprising trajectories.
- **Judge graders can be addressed:** agent output is untrusted text that may tell a model grader to pass it. Prefer state checks, and isolate and audit any judge.
- **Tuning on the test split:** harness prompts, tool descriptions, retries and budgets are all hyperparameters. Iterate on development tasks and open the holdout rarely.
- **Infrastructure errors skew scores:** image pull failures and rate limits are not agent errors. Classify them by a rule fixed in advance, re-run and publish the count.
- **Recorded tools go stale:** fixtures isolate agent variance but keep passing after a live API changes its schema. Add a small live suite.
- **Unlogged configuration:** without model snapshot, harness commit, image digest, budgets and seed, a score cannot be reproduced or explained.

**See:** [Benchmark Contamination and Data Leakage](../09_evaluation/eval_design.md#benchmark-contamination-and-data-leakage) · [Evaluating Non-Deterministic Agents at Scale](../09_evaluation/agentic_metrics.md#evaluating-non-deterministic-agents-at-scale) · [Agentic RL Failure Modes and Reward Gaming](../07_rl_for_llms/agentic_rl.md#agentic-rl-failure-modes-and-reward-gaming) · **Learn more:** [Proving Test Set Contamination (arXiv:2310.17623)](https://arxiv.org/abs/2310.17623) · [SWE-bench (arXiv:2310.06770)](https://arxiv.org/abs/2310.06770)

---

### Agent Framework Landscape and Tradeoffs

**What:** Agent frameworks package the model loop, tool calls, state, handoffs and tracing. They differ mainly in control model: explicit graphs (LangGraph), multi-agent conversations or roles (AutoGen, AG2, CrewAI), typed agents (Pydantic AI), prompt optimization (DSPy) and provider SDKs. A plain loop is a valid baseline.

**Why/When:** Starting an agent project or migrating one, where state persistence, human pauses, observability and lock-in outweigh the few lines saved at the start.

**Key eq:** Cost ratio between harnesses or frameworks $A$ and $B$, meaningful only when success rates are within a margin $\delta$:

$$
\mathrm{tax}(A, B) = \frac{\bar C_A}{\bar C_B} \quad \mathrm{given} \quad \lvert p_A - p_B \rvert \lt \delta
$$

**Example:**

```python
script = iter([("add", (2, 3)), ("final", "5")])     # stands in for model replies
tools, history = {"add": lambda a, b: a + b}, []
for step in range(4):                                # the step budget lives in code
    name, args = next(script)
    if name == "final": break
    history.append((name, tools[name](*args)))       # state a framework would persist
else:
    args = "budget exhausted"
print(args, history)                                 # 5 [('add', 5)]
```

**Gotchas & Edge Cases:**

- **Landscape churn (as of 2026-12, HG Part V):** Microsoft points new work from AutoGen and Semantic Kernel to Microsoft Agent Framework, AG2 continues the older AutoGen API, and OpenAI replaced the Assistants API with the Responses API.
- **Resume re-runs code:** a LangGraph node paused by `interrupt()` restarts from its first line on resume (as of 2026-12). Put side effects after the pause or make them idempotent.
- **Persistence is not exactly-once:** a checkpointer saves state, not the outside world. Tool calls still need idempotency keys.
- **Hidden prompts cost money:** built-in instructions and unused tool definitions are billed on every call. Log the exact request the framework sends.
- **Typed outputs check shape, not truth:** schema validation accepts a well-formed wrong value, and automatic validation retries spend tokens.
- **Code execution is not sandboxed by default everywhere:** running generated code in the local process offers no isolation. Require a container or VM.
- **Optimizers need a sound metric:** DSPy-style compilation fits whatever the metric rewards. Keep a held-out set and reread the generated prompts.
- **Lock-in sits in state:** serialized checkpoints, message formats and tracing schemas migrate poorly. Keep tools and business logic as plain functions behind thin adapters.
- **More agents, more bill:** choose multi-agent abstractions only when isolation, parallelism or distinct permissions justify the extra calls and handoff loss.

**See:** [Agent Harness Architecture and Minimalism](harness_loops.md#agent-harness-architecture-and-minimalism) · [Graph Engineering vs Loop Engineering](graph_orchestration.md#graph-engineering-vs-loop-engineering) · [Multi-Agent Architectures and Topologies](multi_agent.md#multi-agent-architectures-and-topologies) · [Deterministic Workflows vs Autonomous Agent Patterns](patterns_security.md#deterministic-workflows-vs-autonomous-agent-patterns) · **Learn more:** [Building Effective AI Agents (Anthropic)](https://www.anthropic.com/research/building-effective-agents) · [LangGraph interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)

---

### Legal, Compliance, and Audit Trails for Agents

**What:** Agent compliance starts with who is provider and who is deployer, which risk class the use falls in, and whether each action can be reconstructed: input, bundle version, tool call, result, approver and time. A tamper-evident append-only log supports that reconstruction. This is engineering context, not legal advice.

**Why/When:** Agents that act on people or money, regulated domains such as health, hiring and credit, enterprise security reviews and incident investigations.

**Key eq:** Each record $h_i$ commits to the previous one and to the canonical serialization $c(e_i)$ of event $e_i$, with hash $H$:

$$
h_0 = 0, \qquad h_i = H\left(h_{i-1} \Vert c(e_i)\right), \qquad \mathrm{intact} \iff h_i = \mathrm{stored}_i \ \mathrm{for\ all}\ i
$$

**Example:**

```python
import hashlib, json
link = lambda h, e: hashlib.sha256((h + json.dumps(e, sort_keys=True)).encode()).hexdigest()
def first_bad(log, h="0"):
    for i, (event, stored) in enumerate(log):
        h = link(h, event)
        if h != stored: return i
log, h = [], "0"
for e in [{"act": "propose", "amt": 40}, {"act": "approve", "by": "u7"}, {"act": "pay"}]:
    h = link(h, e); log.append((e, h))
print(first_bad(log), first_bad(log[:2]))   # None None
log[0][0]["amt"] = 4000
print(first_bad(log))                       # 0
```

**Gotchas & Edge Cases:**

- **EU AI Act dates moved (as of 2026-12):** in force since 1 August 2024, but the July 2026 amendment postponed high-risk duties to 2 December 2027 for Annex III uses and 2 August 2028 for Annex I products.
- **Postponed does not mean inactive:** prohibitions, general-purpose model duties and transparency duties such as disclosing AI interaction (August 2026) already apply. Output marking covers older systems from 2 December 2026. Prohibited practices carry fines up to EUR 35 million or 7% of worldwide turnover, whichever is higher.
- **Role changes the duties:** providers carry risk management, documentation and conformity assessment; deployers carry narrower oversight and logging duties. Rebranding or substantially modifying a system can make you its provider.
- **Agent is not a risk class:** classification follows intended use. An agent that screens job applicants can be high-risk, and one that drafts internal notes need not be.
- **A chain does not reveal truncation:** dropping the last record still verified above. Anchor the latest hash and record count somewhere the writer cannot change.
- **Tamper-evident is not tamper-proof:** anyone who can rewrite the store can recompute the chain. Sign entries or use write-once storage, outside the agent's credentials.
- **Erasure conflicts with immutability:** keep personal data out of hashed records, or encrypt it and delete the key. A plain hash of a guessable value still identifies it.
- **Model explanations are not evidence:** record inputs, outputs, tool calls and approvals. Generated reasoning may not reflect why the action happened.
- **Liability stays unsettled:** HG Part V advises assuming it falls on the deployer unless contracts allocate it, and notes that the revised EU Product Liability Directive treats software as a product.

**See:** [Least-Privilege Tool Sandboxing and Human Approvals](patterns_security.md#least-privilege-tool-sandboxing-and-human-approvals) · [Agent FinOps, Caching, SLOs, and Observability](production_agentops.md#agent-finops-caching-slos-and-observability) · [Human-in-the-Loop Approvals, Trust, and Accessibility](agentic_ui.md#human-in-the-loop-approvals-trust-and-accessibility) · **Learn more:** [EU AI Act overview](https://en.wikipedia.org/wiki/Artificial_Intelligence_Act)
