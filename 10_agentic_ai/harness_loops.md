# Agent Harnesses and Loops
> Scope: harness layers and minimalism, context compaction, tool schemas and recovery, verified loops, stop rules and cost · **Related:** [context_engineering.md](context_engineering.md) · [graph_orchestration.md](graph_orchestration.md) · [patterns_security.md](patterns_security.md) · **Source:** HG Ch. 21–22 + agent engineering literature

### Agent Harness Architecture and Minimalism

**What:** A harness is the runtime around a model: it assembles context, parses tool calls, executes them under permissions, records state and decides when to stop. The model proposes; the harness disposes. Minimalism keeps only the scaffolding that the current model cannot supply itself.

**Why/When:** Every coding, browsing and operations agent is a model plus a harness, so scores and failures belong to the pair. Change either one and re-evaluate.

**Key eq:** Context $c_t$ built from instructions, tool definitions, memory and history $h_t$; action $a_t$; observation $o_t$:

```math
c_t = \mathrm{Assemble}(\mathrm{sys}, \mathrm{tools}, \mathrm{mem}, h_t), \quad a_t \sim \pi_\theta(\cdot \mid c_t), \quad o_t = \mathrm{Exec}(\mathrm{Permit}(a_t)), \quad h_{t+1} = h_t \Vert (a_t, o_t)
```

**Example:**

```python
import json
script = iter(['{"tool": "add", "args": [2, 3]}', '{"tool": "rm", "args": ["/"]}', '{"final": "5"}'])
tools = {"add": lambda a, b: a + b}                      # allow-list; "rm" is not on it
history, reason = [], "max_steps"
for step in range(1, 6):
    msg = json.loads(next(script))                       # stands in for the model call
    if "final" in msg:
        reason = "model_final"
        break
    fn = tools.get(msg["tool"])
    history.append((msg["tool"], fn(*msg["args"]) if fn else "error: unknown tool"))
print(step, reason, history)  # 3 model_final [('add', 5), ('rm', 'error: unknown tool')]
```

**Gotchas & Edge Cases:**

- **"Final answer" is a claim:** `model_final` above only says the model stopped asking for tools. Completion needs a check on the environment.
- **Silent truncation:** some serving stacks drop the start or middle of an oversized prompt without an error, so the system prompt or task vanishes. Count tokens before sending and fail loudly.
- **Bad arguments must not become defaults:** HG's reference listing turns unparseable JSON arguments into `{}` and still calls the tool. Return a parse error to the model and execute nothing.
- **Prompt rules are not enforcement:** "never delete files" in the system prompt is a request. Put the check in `Permit`, the file system or the sandbox.
- **Minimal does not mean unguarded:** a single `bash` tool can do anything the shell can. Keep isolation, scoped credentials and total budgets in the host, outside the loop.
- **Scaffolding ages with the model:** HG Part V reports that a shell-only harness (Freehand) beat first-party harnesses by 5.1 points on average at 49% lower cost, while three weaker models scored 5.1–6.7 points higher in their vendors' harnesses on Terminal-Bench (as of 2026-12). Ablate components after each model upgrade.
- **Harness edits cause regressions too:** a new tool description, memory entry or compaction rule can break tasks that used to pass with identical weights. Version the harness, log it with the model ID, and replay earlier tasks before shipping. SWE-agent shows that the agent-computer interface alone changes solve rates with identical model weights.
- **Frameworks can hide the prompt:** an abstraction you cannot inspect makes wrong-context bugs look like model bugs. Log the exact request bytes, or write the loop yourself.

**See:** [Tool Integration, Schemas, and Error Recovery](#tool-integration-schemas-and-error-recovery) · [Harness Distillation and Multi-Harness RL](../07_rl_for_llms/agentic_rl.md#harness-distillation-and-multi-harness-rl) · [Graph Engineering vs Loop Engineering](graph_orchestration.md#graph-engineering-vs-loop-engineering) · **Learn more:** [Building Effective AI Agents (Anthropic)](https://www.anthropic.com/research/building-effective-agents) · [SWE-agent (arXiv:2405.15793)](https://arxiv.org/abs/2405.15793) · [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview)

---

### Context Window Management and Compaction

**What:** The context window is one fixed token budget shared by instructions, tool definitions, memory, history and the reserved reply. Compaction replaces older history with a shorter brief, or moves it to files, before the budget overflows. It trades detail for room to keep working.

**Why/When:** Long-running agents hit the limit through large tool outputs and many turns. Managing it affects accuracy, latency and cost in every multi-step loop.

**Key eq:** Window $C$ split into system $S$, memory $M$, tools $T$, history $H$ and reserved output $R$; compact at fraction $\rho$ of the history room:

```math
S + M + T + H + R \le C, \qquad H \gt \rho (C - R - S - M - T) \Rightarrow H' = \mathrm{Summarize}(H_{1:k}) \Vert H_{k+1:n}
```

**Example:**

```python
msgs = [("task", 50), ("call", 20), ("result", 900), ("call", 20), ("result", 300), ("call", 20), ("result", 100)]
C, R, FIXED = 2000, 400, 600                       # window, reserved output, system + tools
budget = int(0.85 * (C - R - FIXED))               # compact above 85% of the history room
def size(m): return sum(t for _, t in m)
before, dropped = size(msgs), 0
while size(msgs) > budget and len(msgs) > 3:       # pin msgs[0], keep the newest pair
    dropped += msgs[1][1] + msgs[2][1]
    del msgs[1:3]                                  # a call and its result leave together
msgs.insert(1, ("summary", 60))
print(budget, before, dropped)  # 850 1410 920
print(size(msgs), [k for k, _ in msgs])  # 550 ['task', 'summary', 'call', 'result', 'call', 'result']
```

**Gotchas & Edge Cases:**

- **Orphaned tool results:** dropping a call but keeping its result, or the reverse, yields a history that chat APIs reject. Evict the pair, including every result of a parallel call.
- **FIFO eviction loses the task:** the oldest message is often the goal and its constraints. Pin it with the system prompt.
- **The summary and the newest turn also cost tokens:** one huge final result can exceed the budget after every older pair is gone. Re-count after compaction and truncate or offload that result.
- **Lossy compaction compounds:** summaries of summaries lose identifiers, numbers and failed attempts. Keep the raw log on disk with a retrieval pointer.
- **Narrative summaries weigh every fact equally:** write a brief instead, with the task nearly verbatim, current step, next step, done criteria and file paths.
- **Summaries launder untrusted text:** an instruction hidden in a tool output can survive into a summary that looks like the agent's own notes. Carry source labels through compaction.
- **Word-count estimates fail:** code, JSON and non-English text stray far from 4 characters per token. Use the model's tokenizer and include tool schemas and output reservation.
- **Editing mid-context breaks prefix caching:** every token after the edit must be processed again, so fewer tokens can cost more. Compact rarely and in large steps.
- **No universal threshold:** HG Part V quotes compaction at 80% of budget, a warning to the model at 85% usage, and 0.85 of the 75% left after reserving output. State which denominator you mean and measure.

**See:** [Context Rot, Lost-in-the-Middle, and Token Budgets](context_engineering.md#context-rot-lost-in-the-middle-and-token-budgets) · [Memory Operations and Consolidation](memory.md#memory-operations-and-consolidation) · [Prefix Caching and RadixAttention](../05_llm_systems/inference_serving.md#prefix-caching-and-radixattention) · **Learn more:** [Effective harnesses for long-running agents (Anthropic)](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents)

---

### Tool Integration, Schemas, and Error Recovery

**What:** A tool is a name, a description and a JSON Schema for its arguments; the model emits a structured call and the harness runs it. Reliable integration validates before executing, returns errors the model can act on, and retries only failures that are transient and safe to repeat.

**Why/When:** Function calling and MCP tools are how agents read and change external systems. Most loop failures surface at this boundary.

**Key eq:** Backoff before retry $k = 0, 1, 2, \ldots$ with base $t_0$, cap $t_{\max}$ and multiplicative jitter $U(\tfrac12, 1)$ applied after capping; $L$ nested layers making $a$ attempts each:

```math
t_k = U(\tfrac12, 1) \cdot \min(t_0 2^k, t_{\max}), \qquad \mathrm{calls}_{\mathrm{worst}} = a^L
```

**Example:**

```python
import random
schema = {"city": str, "days": int}                # every field required, no extras allowed
def validate(args):
    bad = sorted(set(args) ^ set(schema))
    bad += [k for k, t in schema.items() if k in args and type(args[k]) is not t]
    return {"ok": not bad, "fix_fields": bad}
rng = random.Random(0)
delays = [round(min(0.5 * 2**k, 5.0) * rng.uniform(0.5, 1), 2) for k in range(6)]
print(validate({"city": "Oslo", "days": "3"}))  # {'ok': False, 'fix_fields': ['days']}
print(validate({"city": "Oslo", "dayz": 3}))  # {'ok': False, 'fix_fields': ['days', 'dayz']}
print(delays)  # [0.46, 0.88, 1.42, 2.52, 3.78, 3.51]
```

**Gotchas & Edge Cases:**

- **Schema-valid is not correct:** strict structured output fixes the shape, not whether the file exists or the amount is right. Check ranges, ownership and paths in code.
- **Strict mode has requirements and defaults:** OpenAI (as of 2026-12) needs `additionalProperties: false` and every field listed as required, with optional ones nullable. Responses requests try to normalize into strict mode; Chat Completions is non-strict by default.
- **`bool` passes an `int` check:** `isinstance(True, int)` is `True` in Python, so the example compares exact types. JSON Schema treats booleans and integers as different.
- **A timeout is not a failure to execute:** the email may have been sent. Retry side-effecting tools only with an idempotency key or after reading back state; HG's reference listing retries every exception.
- **Permanent errors never heal:** validation, auth and not-found errors go straight back to the model with what to change. Back off only on rate limits, network faults and server errors.
- **Jitter must survive the cap:** capping *after* adding jitter (as in HG eq. 21.14) clips randomness at $t_{\max}$ and puts capped clients into lockstep retries; multiply by jitter after capping instead.
- **Retries nest:** three layers (SDK, harness, model) with 3 attempts each can make 27 calls. Retry in one layer and give each call a deadline.
- **Unhelpful errors cause repeats:** "Error 400" invites the same call again. Name the field, the expected form and an example, and strip secrets and stack noise.
- **Huge outputs flood the window:** paginate, filter or truncate, and say that you truncated. Anthropic reports that Claude Code caps tool responses at 25,000 tokens by default (as of 2026-12).
- **More tools is not better:** overlapping names confuse selection and definitions are billed as input. Consolidate and namespace; OpenAI softly suggests fewer than 20 functions at the start of a turn (as of 2026-12).
- **Parallel calls must be independent:** match each result to its call ID, and never assume execution order for calls that write.

**See:** [Structured Output Prompting](../04_llm_training/prompting.md#structured-output-prompting) · [Constrained and Grammar-Guided Decoding](../04_llm_training/decoding.md#constrained-and-grammar-guided-decoding) · [Model Context Protocol Architecture and Primitives](protocols.md#model-context-protocol-architecture-and-primitives) · [Trajectory Efficiency and Tool-Use Accuracy](../09_evaluation/agentic_metrics.md#trajectory-efficiency-and-tool-use-accuracy) · **Learn more:** [Writing tools for agents (Anthropic)](https://www.anthropic.com/research/writing-tools-for-agents) · [Function calling (OpenAI)](https://developers.openai.com/api/docs/guides/function-calling)

---

### Production Agent Loops and Verification Engineering

**What:** A production loop acts, observes and checks until an external verifier passes or a stop rule fires. Verification engineering builds that check from evidence the agent cannot rewrite: compilers, tests and state diffs first, rubric judges only where nothing mechanical exists. The loop is only as good as its verifier.

**Why/When:** ReAct interleaves thought, action and observation as the base loop; fix-until-tests-pass, evaluator-optimizer and Reflexion loops add verification on top, as do unattended overnight agents.

**Key eq:** Accept only on the verifier; on a task the agent cannot solve, $K$ attempts with independent false-positive rate $\mathrm{FPR}$ still get one accepted with probability:

```math
\mathrm{done}_t = \mathbf{1}[V(z_t) = 1], \qquad P(\mathrm{false\ accept\ within\ } K) = 1 - (1 - \mathrm{FPR})^K
```

**Example:**

```python
baseline = {"test_add", "test_sub", "test_div"}          # frozen before the agent starts
def verify(res):
    missing = sorted(baseline - set(res))
    failed = sorted(t for t, ok in res.items() if not ok)
    return not (missing or failed), missing, failed
cheat = {"test_add": True, "test_sub": True}             # agent deleted the failing test
fpr, K = 0.05, 10                                        # unsolvable task, retry until accepted
print(all(cheat.values()), verify(cheat))  # True (False, ['test_div'], [])
print(all({}.values()), verify({})[0])  # True False
print(round(1 - (1 - fpr) ** K, 3))  # 0.401
```

**Gotchas & Edge Cases:**

- **Empty test runs look green:** `all([])` is `True`, and a filter or import change can deselect every test. Assert the expected test IDs, not only the absence of failures.
- **The verifier gets gamed:** agents delete, skip or special-case tests, or suppress errors. Keep graders unwritable and diff the repository against an allow-list.
- **Premature victory:** Anthropic saw later sessions notice progress and declare the whole job done, and features marked complete without end-to-end testing. Keep an explicit feature list with pass flags and test as a user would.
- **Maker equals checker:** self-evaluation is lenient. Use a deterministic check, or at least a fresh context with a binary rubric.
- **Retry-until-pass multiplies verifier mistakes:** above, a 5% false-positive rate becomes a `0.401` chance of accepting garbage after 10 tries. Cap attempts and audit late passes.
- **Flaky checks train superstition:** the agent "fixes" noise and keeps unrelated edits. Re-run failures and quarantine flaky tests.
- **Retry without new evidence:** Reflexion's reported 91% vs 80% pass@1 on HumanEval relies on feedback (including self-written tests) stored as verbal lessons. Re-prompting with the same input adds only sampling variance.
- **No state outside the context:** a fresh session repeats dead ends. Write a progress file and commit after each verified step.
- **Checking only at the end:** one wrong early assumption poisons every later step. Put cheap gates such as parse, type check and lint inside the loop.

**See:** [Iterative Self-Refinement and Verifier Loops](../08_reasoning/test_time_scaling.md#iterative-self-refinement-and-verifier-loops) · [Task Completion and Outcome Verification](../09_evaluation/agentic_metrics.md#task-completion-and-outcome-verification) · [Rubric Design and Structured Scorecards](../09_evaluation/llm_as_judge.md#rubric-design-and-structured-scorecards) · **Learn more:** [ReAct (arXiv:2210.03629)](https://arxiv.org/abs/2210.03629) · [Reflexion (arXiv:2303.11366)](https://arxiv.org/abs/2303.11366) · [Effective harnesses (Anthropic)](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents)

---

### Termination Engineering, Escalation, and Loop Economics

**What:** Every loop needs independent exits: verified success, caps on steps, tokens, time and money, stagnation detection and fatal errors. Escalation hands a person the state and the reason. Loop economics asks whether another turn is worth its cost, which grows as history is resent.

**Why/When:** Required for any unattended agent, where one stuck run can spend money all night.

**Key eq:** Take another turn only if its expected value beats its cost $c_t$ and fits budget $B$; flag a stall when action and state repeat within window $W$:

```math
\mathrm{go}_t = \mathbf{1}[p_t V \gt c_t \land \mathrm{spent}_t + c_t \le B], \qquad \mathrm{stuck}_t = \mathbf{1}[\exists j \in [t - W, t) : (a_j, z_j) = (a_t, z_t)]
```

**Example:**

```python
def run(V, cap=1.0, spent=0.0, t=0):
    while True:
        cost, gain = 0.05 + 0.03 * t, 0.5 * 0.5**t * V       # next turn: price, expected value
        if spent + cost > cap: return t, round(spent, 2), "budget"
        if gain <= cost: return t, round(spent, 2), "not_worth_it"
        spent, t = spent + cost, t + 1
trace = [("test", "v1"), ("edit", "v1"), ("test", "v2"), ("test", "v2")]        # (call, state hash)
print(run(V=2.0))  # (3, 0.24, 'not_worth_it')
print(run(V=50.0))  # (7, 0.98, 'budget')
print([s in trace[max(0, i - 4):i] for i, s in enumerate(trace)])  # [False, False, False, True]
print([s[0] in [x[0] for x in trace[max(0, i - 4):i]] for i, s in enumerate(trace)])  # [False, False, True, True]
```

**Gotchas & Edge Cases:**

- **Hashing only tool and arguments:** re-running tests after an edit is flagged as a loop, as in the last line above and in HG's reference detector. Include a state hash, and keep timestamps and random IDs out of it.
- **Exact matches miss oscillation with drift:** tiny argument changes evade dedup. Also track the repeated error message, the diff and the metric over the last `k` turns.
- **Turns get dearer:** resent history makes cumulative input grow roughly quadratically, while HG's `N · T · p` formula assumes flat context. See the worked arithmetic under Cost, Latency, and Token-Budget Metrics.
- **Cache discounts shrink the price, not the growth:** resent tokens still bill at a fraction, and an edit or expiry turns them back into full price.
- **The value rule needs a real estimate:** success odds per extra turn must come from logged runs of similar tasks, not the model's optimism.
- **One cap is not enough:** a step cap allows one enormous turn, a token cap allows a hung tool. Reserve the worst-case next call before sending it, and set per-tool deadlines.
- **Silent stops look like success:** return a typed reason such as `verified`, `budget`, `stuck` or `fatal`, never the last message alone.
- **Escalation without state wastes it:** send the goal, what was tried, which rule fired, the evidence and a resumable checkpoint.
- **Self-reported confidence is uncalibrated:** escalate on verifier scores and broken assumptions, and gate irreversible actions no matter how confident the model sounds.
- **Retries are not independent:** a 20% failure rate falls to `0.8%` over three tries only if failures are independent. A missing capability fails every time.

**See:** [Cost, Latency, and Token-Budget Metrics](../09_evaluation/agentic_metrics.md#cost-latency-and-token-budget-metrics) · [Pass@k vs Pass^k Reliability Metrics](../09_evaluation/agentic_metrics.md#passk-vs-passk-reliability-metrics) · [Inference-Time Compute Scaling Laws and Allocation](../08_reasoning/test_time_scaling.md#inference-time-compute-scaling-laws-and-allocation) · [Agent FinOps, Caching, SLOs, and Observability](production_agentops.md#agent-finops-caching-slos-and-observability) · **Learn more:** [Building Effective AI Agents (Anthropic)](https://www.anthropic.com/research/building-effective-agents)
