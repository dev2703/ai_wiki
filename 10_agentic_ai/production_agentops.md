# Production AgentOps
> Scope: failure models, durable execution and replay, fault injection, bundle releases, cost, caching, SLOs and telemetry for long-running agents · **Related:** [graph_orchestration.md](graph_orchestration.md) · [harness_loops.md](harness_loops.md) · [environments_benchmarks.md](environments_benchmarks.md) · [agentic_ui.md](agentic_ui.md) · **Source:** HG Ch. 31 (Part V) + distributed-systems and SRE practice

### Failure Models of Long-Running Agents

**What:** A failure model lists what can break during a run and, for each case, what state survives and whether the side effect happened. A long-running agent is a stateful distributed system: processes crash, calls time out, providers throttle or drift, humans answer late, and some failures raise no error.

**Why/When:** Write it before designing retries, checkpoints and alerts for any agent that runs for minutes to days or acts on external systems.

**Key eq:** Per attempt, a step fails with probability $q$, a failure is detected with probability $d$, and detected failures are retried up to $r$ times. Over $n$ independent steps:

$$
s = (1-q) \sum_{k=0}^{r} (qd)^k = \frac{(1-q)\left(1-(qd)^{r+1}\right)}{1-qd}, \qquad P(\mathrm{run\ succeeds}) = s^n
$$

**Example:**

```python
def run_ok(q=0.02, d=1.0, r=0, n=50):        # fail rate, detected share, retries, steps
    step = (1 - q) * sum((q * d) ** k for k in range(r + 1))
    return round(step ** n, 3)
print(run_ok())              # 0.364
print(run_ok(r=3))           # 1.0
print(run_ok(d=0.5, r=3))    # 0.602
print(run_ok(d=0.0, r=3))    # 0.364
print(3 * 5 * 3)             # 45
```

**Gotchas & Edge Cases:**

- **Retries cannot fix what nobody detects:** with half the failures silent, three retries reach only `0.602` instead of `1.0`. Add outcome checks and schema validation before adding retry budget.
- **A timeout is not a failure:** the call may have committed before the caller gave up. Treat the outcome as unknown and query by operation ID, or retry only with an idempotency key.
- **Layered retries multiply:** 3 SDK attempts inside 5 activity attempts inside 3 agent re-plans is up to 45 calls. Give one layer ownership, back off with jitter, and add a circuit breaker.
- **Semantic failure looks healthy:** an empty search page, stale record or injected instruction returns status 200 and the model reasons over it. Validate content at the tool boundary.
- **Same model name, different behavior:** HG Part V cites hosted-model snapshots whose prime-identification accuracy fell from 84% to 51%. Pin dated snapshots and keep a regression suite running.
- **Deterministic settings are not deterministic:** HG Part V cites accuracy swings of up to 15% across ten runs. A step that passed once may fail when executed again.
- **Zombie workers:** a paused worker can wake after its run was reassigned and act a second time. Use leases with fencing tokens that the written resource checks.
- **Poison steps loop forever:** an input that crashes the worker crashes its replacement too. Cap attempts and route the run to a dead-letter queue with a human owner.
- **Absence is a failure class:** a stalled feed produces no exception. Alert on missing heartbeats and expected events, and define a degraded mode in advance.

**See:** [Durable Execution and Replay-Safe Checkpointing](#durable-execution-and-replay-safe-checkpointing) · [Tool Integration, Schemas, and Error Recovery](harness_loops.md#tool-integration-schemas-and-error-recovery) · [Evaluating Non-Deterministic Agents at Scale](../09_evaluation/agentic_metrics.md#evaluating-non-deterministic-agents-at-scale) · **Learn more:** [Circuit Breaker (Fowler)](https://martinfowler.com/bliki/CircuitBreaker.html)

---

### Durable Execution and Replay-Safe Checkpointing

**What:** Durable execution in replay-based engines records each completed step in a persistent history, so a restarted worker reruns the control code and receives stored results instead of repeating calls. Orchestration must be deterministic; model calls, tools, clocks and randomness belong in recorded steps. A step can still execute twice if the worker dies before recording it.

**Why/When:** Temporal, Restate, DBOS and Azure Durable Functions are replay-based engines, while AWS Step Functions is a managed state machine (Standard runs each task once unless Retry is configured); all keep agents alive across crashes, deploys and approvals that take days (as of 2026-12).

**Key eq:** History $H$, step $i$ with action $a_i$, run ID $u$; the key is fixed before the first attempt:

```math
r_i = \begin{cases} H[i] & i \in H \\ \mathrm{exec}(a_i, k_i) & \mathrm{otherwise} \end{cases} \qquad k_i = (u, i), \qquad \mathrm{at\ least\ once} + \mathrm{dedup} = \mathrm{effectively\ once}
```

**Example:**

```python
import uuid
def attempts(key_fn):
    journal, server = {}, {}                     # history; the payment server's dedup table
    for crash in (True, False):                  # die after paying, then recover
        if "s0" not in journal:                  # replay would skip recorded steps
            receipt = server.setdefault(key_fn(), len(server) + 1)    # side effect
            if crash: continue                   # ...before the result is recorded
            journal["s0"] = receipt
    return len(server)                           # number of real charges
print(attempts(lambda: "run7:s0"))               # 1
print(attempts(lambda: str(uuid.uuid4())))       # 2
```

**Gotchas & Edge Cases:**

- **Activities run at least once in replay-based engines:** an effect can commit and the worker die before the engine records it (AWS Step Functions Standard runs once unless Retry is configured; async Express is at-least-once). Durability alone never gives exactly-once effects; the receiving system must deduplicate.
- **A key made inside the step is useless:** a fresh UUID per attempt makes every retry look new, giving `2` charges. Derive it from run ID and step, or generate it once and record it first.
- **Idempotency keys expire and cache errors:** Stripe's v1 API replays the first saved response, including a 500, and may drop keys after 24 hours (as of 2026-12). A run resumed days later can charge again.
- **Hidden nondeterminism breaks replay:** clock reads, random numbers, set iteration or a direct model call in workflow code can take another branch. Use the SDK's replay-safe calls or an activity.
- **Deploying new code over old histories:** replay through changed control flow diverges. Pin in-flight runs to their version, or branch with the engine's patch markers.
- **A checkpoint is not a journal:** LangGraph saves state per super-step, and replaying from an older checkpoint re-executes later nodes, model and API calls included (HG Part V, as of 2026-12).
- **Messages need an outbox:** write the outgoing message in the same transaction as the state change and relay it afterwards. The relay can send twice, so consumers still deduplicate.
- **Irreversible steps cannot be compensated:** a saga undoes completed steps in reverse order, but a sent email stays sent. Put such steps last behind approval, and make compensations idempotent.
- **History is sensitive and bounded:** it holds prompts and tool results, possibly personal data. Encrypt it, set retention, and roll long loops over (Temporal Continue-As-New) before limits hit.

**See:** [Graph State Management, Reducers, and Checkpointing](graph_orchestration.md#graph-state-management-reducers-and-checkpointing) · [Release Engineering for Coupled Agent Changes](#release-engineering-for-coupled-agent-changes) · [Human-in-the-Loop Approvals, Trust, and Accessibility](agentic_ui.md#human-in-the-loop-approvals-trust-and-accessibility) · **Learn more:** [Temporal Workflow Execution](https://docs.temporal.io/workflow-execution) · [Stripe idempotent requests](https://docs.stripe.com/api/idempotent_requests)

---

### Chaos Engineering and Fault Injection for Agents

**What:** Chaos engineering injects faults on purpose to test whether a measurable steady state survives them. For agents the steady state is task-level (success, side effects, cost, latency), and the faults include not only crashes and timeouts but also truncated, stale, empty or hostile tool and model output.

**Why/When:** Pre-release reliability suites, supervised game days and, with a small blast radius, a permanent background fault rate in production.

**Key eq:** Control versus faulted success with tolerance $\delta$, the silent share of failures, and the chance that a run of $m$ calls meets at least one fault at per-call rate $f$:

$$
\hat p_{\mathrm{control}} - \hat p_{\mathrm{fault}} \le \delta, \qquad \sigma_{\mathrm{silent}} = \frac{P(\mathrm{fail} \wedge \mathrm{no\ error})}{P(\mathrm{fail})}, \qquad P(\mathrm{faulted}) = 1 - (1-f)^m
$$

**Example:**

```python
effects = []                                              # what the outside world received
def send(msg, fault):                                     # fault: before or after commit
    if fault == "before": raise TimeoutError              # request never arrived
    effects.append(msg)
    if fault == "after": raise TimeoutError               # committed, response lost
def agent(fault, check):
    effects.clear()
    try: send("alert", fault)
    except TimeoutError: (check and effects) or send("alert", None)   # check, then retry
    return len(effects)
print([agent(f, check=False) for f in ("before", "after")])  # [1, 2]
print([agent(f, check=True) for f in ("before", "after")])   # [1, 1]
```

**Gotchas & Edge Cases:**

- **Fail-before injection never finds duplicates:** raising before the tool runs tests only retry. Also commit and then lose the response, which is what turned one alert into `2`.
- **Exceptions are the easy faults:** an empty result or truncated JSON raises nothing. Assert on final state and task outcome, not on whether an error was caught.
- **Shared seeds correlate faults:** HG Part V's wrapper seeds every wrapped tool with the same plan seed, so tools fault in lockstep. Derive per-tool seeds with `hashlib`, not the per-process salted `hash()`.
- **Never fault live side effects blindly:** run against stubs, a synthetic tenant or shadow traffic, with a written hypothesis, a blast-radius limit and an abort switch.
- **One trial proves nothing:** a fault can pass or fail by sampling luck. Repeat each fault configuration and compare with a concurrent no-fault control.
- **Faults are often silent:** HG Part V reports 22% to 66% of failed multi-agent runs showing no visible error in AgentChaos, and faults cutting pass@1 by up to about 50 points.
- **Rate limits expose giving up:** HG Part V reports that in ReliabilityBench agents often abandoned tasks on rate limiting instead of retrying. Assert that a 429 with a retry hint is waited out or rerouted.
- **Poisoned state outlives the experiment:** a bad result written to memory or a cache keeps harming later runs. Isolate stores and reset them afterwards.
- **Latency faults must exceed the timeout:** a shorter delay only slows the test. Use an injected clock so that deadlines can be crossed without real sleeps.

**See:** [Adversarial Red Teaming for Tool-Using Agents](patterns_security.md#adversarial-red-teaming-for-tool-using-agents) · [Failure Models of Long-Running Agents](#failure-models-of-long-running-agents) · [Pass@k vs Pass^k Reliability Metrics](../09_evaluation/agentic_metrics.md#passk-vs-passk-reliability-metrics) · **Learn more:** [Chaos engineering](https://en.wikipedia.org/wiki/Chaos_engineering) · [Principles of Chaos Engineering](https://principlesofchaos.org/)

---

### Release Engineering for Coupled Agent Changes

**What:** Agent behavior comes from a bundle: prompts, a dated model snapshot, tool schemas, harness code, retrieval indexes and policies, which interact. Version the bundle immutably, promote it through offline eval gates, stubbed shadow traffic and a canary, and roll back by switching the pointer to a known-good version.

**Why/When:** Every prompt edit, model upgrade, tool description change or index rebuild, including provider-side updates made without your deploy.

**Key eq:** Bundle version $v$ is a hash $H$ of its parts; over $N$ paired tasks with old and new outcomes $o_i, n_i \in \lbrace 0, 1 \rbrace$, NF is the negative-flip rate (old right, new wrong) and PF the positive-flip rate:

$$
v = H(\mathrm{prompt}, \mathrm{model}, \mathrm{tools}, \mathrm{harness}, \mathrm{index}, \mathrm{policy}), \qquad \mathrm{NF} = \frac{1}{N} \sum_{i=1}^{N} o_i (1 - n_i), \qquad \Delta_{\mathrm{acc}} = \mathrm{PF} - \mathrm{NF}
$$

**Example:**

```python
import hashlib, json
version = lambda b: hashlib.sha256(json.dumps(b, sort_keys=True).encode()).hexdigest()[:8]
bundle = {"prompt": "p12", "model": "m-2026-11-01", "tools": "t4", "index": "i9"}  # abridged (omits harness, policy)
print(version(bundle) == version(dict(reversed(bundle.items()))))  # True
print(version(bundle) == version({**bundle, "tools": "t5"}))       # False
old = [1, 1, 1, 1, 0, 0, 1, 1, 1, 0]
new = [1, 1, 0, 1, 1, 1, 1, 0, 1, 0]
print(sum(old), sum(new))                                          # 7 7
print(sum(o > n for o, n in zip(old, new)))                        # 2
print(round(0.05 * 0.20, 3))                                       # 0.01
```

**Gotchas & Edge Cases:**

- **Equal pass rates hide regressions:** both versions pass 7 of 10, yet `2` previously solved tasks now fail. Gate on negative flips per critical slice as well as the mean.
- **Global dashboards dilute canaries:** 5% of traffic failing 20% of requests moves the overall error rate by about 1 percentage point (on a near-zero baseline). Compare the canary with a concurrent control cohort.
- **Peeking inflates false positives:** stopping when the canary looks fine invalidates a fixed-horizon test. Use sequential or always-valid intervals, or fix the sample size first.
- **Shadow traffic can double side effects:** stub or make tools read-only. Once the candidate picks a different action, recorded tool results no longer match its trajectory.
- **Floating model aliases:** an alias can change under a fixed bundle hash. Pin snapshots where offered and rerun canary checks when a provider announces an update.
- **Rollback does not rewind the world:** memory writes, sent messages and migrated state remain. Keep schemas backward compatible and decide whether in-flight runs finish, drain or compensate.
- **Cold caches bias early comparisons:** a new prompt or tool list starts with no cached prefix, so canary cost and latency look worse until traffic warms it.
- **Unversioned dependencies:** a re-indexed corpus, a changed remote MCP server or a guardrail rule edited in a console alters behavior without a commit. Record their versions on every trace.
- **Outcomes arrive late:** ticket reopenings or refunds show up days afterwards. Promote on leading proxies cautiously, roll back on safety breaches immediately, and recheck with delayed labels.

**See:** [Task Completion and Outcome Verification](../09_evaluation/agentic_metrics.md#task-completion-and-outcome-verification) · [Statistical Power, Sample Sizing, and Confidence Intervals](../09_evaluation/eval_design.md#statistical-power-sample-sizing-and-confidence-intervals) · [Agent Gateways, Guardrails, and Supply-Chain Risks](patterns_security.md#agent-gateways-guardrails-and-supply-chain-risks) · **Learn more:** [Canarying Releases (Google SRE Workbook)](https://sre.google/workbook/canarying-releases/)

---

### Agent FinOps, Caching, SLOs, and Observability

**What:** Operating agents means pricing successful outcomes, enforcing budgets in the runtime, watching prompt-cache hit rates, setting objectives on results as well as latency, and tracing every model and tool call with run and bundle IDs. A healthy-looking service can still be wrong, expensive or silently uncached.

**Why/When:** Fleet cost reviews, model routing, on-call alerting, tenant chargeback and deciding when releases must pause.

**Key eq:** Cache write and read price multipliers $w, \rho$ over $n$ calls sharing a prefix; cost per success with mean attempt cost $\bar C$, success probability $p$ and downstream failure cost $F$; error-budget burn rate:

$$
\mathrm{rel}(n) = \frac{w + (n-1) \rho}{n}, \qquad \mathrm{CPST} = \frac{\bar C}{p} + \frac{1-p}{p} F, \qquad \mathrm{burn} = \frac{\mathrm{bad\ fraction}}{1 - \mathrm{SLO}}
$$

**Example:**

```python
rel = lambda n, w, r=0.1: round((w + (n - 1) * r) / n, 3)      # prefix cost vs no cache
print([rel(n, w=1.25) for n in (1, 2, 10)])                    # [1.25, 0.675, 0.215]
print([rel(n, w=2.0) for n in (1, 2, 3)])                      # [2.0, 1.05, 0.733]
usage = {"input_tokens": 50, "cache_read_input_tokens": 100_000,
         "cache_creation_input_tokens": 0}                     # Anthropic-style fields
print(sum(usage.values()))                                     # 100050
pause = 20 * 60                                                # approval wait, seconds
print(pause <= 5 * 60, pause <= 60 * 60)                       # False True
burn = 0.04 / (1 - 0.99)                                       # 4% bad vs 99% SLO, 30 days
print(round(burn, 1), round(30 / burn, 1))                     # 4.0 7.5
```

**Gotchas & Edge Cases:**

- **Anthropic cache terms (as of 2026-12):** 5-minute TTL refreshed on use, or 1 hour; writes cost 1.25× or 2× base input and reads 0.1×, with model exceptions. A 2× write loses money until the third call.
- **OpenAI cache terms (as of 2026-12):** minimum 1,024 tokens for GPT-5.6 and later, writes at 1.25× (30 minutes) or 2.5× (12 hours), cached input discounted up to 95%. Earlier models differ.
- **Usage fields do not add up alike:** Anthropic's `input_tokens` excludes cache reads and writes, while OpenAI's includes `cached_tokens`. One shared formula double-counts or drops most of the prompt.
- **Misses are silent:** a timestamp, reordered tool JSON or changed tool list early in the prompt invalidates what follows, and short prefixes are not cached at all. Alert on hit rate.
- **Cascades switch caches:** caches are model-specific, so escalating mid-run re-reads the whole history uncached. A cheap model's early mistake also lengthens every later step.
- **Budgets in prompts are advisory:** enforce step, token, time and money caps in the runtime, including sub-agents and retries, and return partial work when a cap hits.
- **Latency SLOs miss wrong answers:** add verified success, escalation rate and policy violations, report percentiles not means, and pause risky releases when the error budget is spent.
- **Telemetry names still move:** OpenTelemetry GenAI conventions were in development (HG Part V, as of 2026-12). Pin the version you emit and translate at the collector.
- **Traces leak and explode:** prompts carry personal data, so store content separately with access control. Put run IDs on spans, not metric labels, to avoid unbounded cardinality.

**See:** [Cost, Latency, and Token-Budget Metrics](../09_evaluation/agentic_metrics.md#cost-latency-and-token-budget-metrics) · [Prefix Caching and RadixAttention](../05_llm_systems/inference_serving.md#prefix-caching-and-radixattention) · [Termination Engineering, Escalation, and Loop Economics](harness_loops.md#termination-engineering-escalation-and-loop-economics) · **Learn more:** [Anthropic prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) · [OpenAI prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching) · [OpenTelemetry GenAI conventions](https://github.com/open-telemetry/semantic-conventions-genai) · [Service Level Objectives (Google SRE)](https://sre.google/sre-book/service-level-objectives/)
