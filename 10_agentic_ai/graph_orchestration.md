# Graph Orchestration
> Scope: nodes, edges and supersteps, fan-out/fan-in, reducers and checkpoints, loops vs graphs, graph failure modes · **Related:** [harness_loops.md](harness_loops.md) · [multi_agent.md](multi_agent.md) · [production_agentops.md](production_agentops.md) · **Source:** HG Ch. 23 + LangGraph docs

### Graph Primitives and Execution Semantics

**What:** An agent graph has nodes that compute, edges that choose what runs next, and a shared state schema. Pregel-style runtimes such as LangGraph execute it in supersteps: scheduled nodes read the same state snapshot, run, and have their updates applied together before the next step.

**Why/When:** Used when control flow needs explicit branches, parallel work, retries or human pauses that one loop body would hide.

**Key eq:** Graph $G = (N, E, S)$, active nodes $F_t$, node $f_i$ returning a partial update, merge rule $\rho$ and router $r_i$:

```math
s_{t+1} = \rho(s_t, \lbrace f_i(s_t) : i \in F_t \rbrace), \qquad F_{t+1} = \bigcup_{i \in F_t} r_i(s_{t+1})
```

**Example:**

```python
nodes = {"a": lambda s: {"x": s["x"] + 1}, "b": lambda s: {"y": s["x"] * 10},   # b reads the old x
         "b2": lambda s: {"y": s["y"] + 1}, "join": lambda s: {"runs": s["runs"] + 1}}
edges = {"a": ["join"], "b": ["b2"], "b2": ["join"], "join": []}
state, frontier, log = {"x": 1, "y": 0, "runs": 0}, ["a", "b"], []
while frontier:
    updates = [nodes[n](state) for n in frontier]    # one snapshot per superstep
    for u in updates: state = {**state, **u}         # barrier: writes become visible
    log.append(frontier)
    frontier = sorted({m for n in frontier for m in edges[n]})
print(log)  # [['a', 'b'], ['b2', 'join'], ['join']]
print(state)  # {'x': 2, 'y': 11, 'runs': 2}
```

**Gotchas & Edge Cases:**

- **Unequal branches fire a join twice:** above, `join` runs after `a` and again after `b2`. In LangGraph (as of 2026-12), separate incoming edges behave this way; use a list-form edge or `defer=True`.
- **A list-form join waits for every source:** if routing skips one of those branches, the join never runs. `defer=True` handles partial fan-out, but waits until no tasks are pending anywhere in the graph.
- **Siblings cannot see each other's writes:** nodes in one superstep read the previous state. Put an edge between them if one needs the other's output.
- **Static and dynamic edges both run:** in LangGraph (as of 2026-12), `add_edge` from a node that also returns `Command(goto=...)` executes both destinations. Use one routing style per node.
- **In-place mutation bypasses the runtime:** appending to a list inside `state` skips reducers and may never reach the checkpoint. Return a partial update.
- **The node is the retry unit:** checkpoints fall on step boundaries, not inside a function. A retried or resumed node starts from its first line, repeating earlier side effects. Wrap expensive or side-effecting calls in a LangGraph `task` so completed results are restored from the checkpointer on resume (as of 2026-12).
- **Empty frontier is not success:** the run ends normally when nothing is scheduled, including after a routing mistake. Check the terminal state for the goal.
- **Topology needs its own tests:** unreachable nodes, unhandled labels and cycles with no exit are visible before any model call. Render the graph and unit-test each router.

**See:** [Core Graph Topologies and Fan-Out Fan-In](#core-graph-topologies-and-fan-out-fan-in) · [Graph State Management, Reducers, and Checkpointing](#graph-state-management-reducers-and-checkpointing) · **Learn more:** [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api) · [Bulk synchronous parallel](https://en.wikipedia.org/wiki/Bulk_synchronous_parallel) · [LangGraph control flow](https://docs.langchain.com/oss/python/langgraph/graph-api-control-flow)

---

### Core Graph Topologies and Fan-Out Fan-In

**What:** Common shapes are the chain, branch and merge, retry cycle, subgraph, map-reduce and supervisor-worker. Fan-out runs independent branches concurrently and fan-in combines their results; map-reduce chooses the number of branches at run time. Parallelism cuts waiting time, not the total work.

**Why/When:** Parallel retrieval, multi-aspect code review, voting and orchestrator-worker research all take these shapes.

**Key eq:** Branch latencies $T_i$, merge time $T_m$, branch success probability $p$ (independent), slow-tail probability $q$:

```math
T_{\mathrm{par}} = \max_i T_i + T_m, \quad T_{\mathrm{seq}} = \sum_i T_i + T_m, \quad P(\mathrm{all\ }k\ \mathrm{succeed}) = p^k, \quad P(\mathrm{any\ slow}) = 1 - (1 - q)^k
```

**Example:**

```python
import asyncio
async def worker(i, delay):
    await asyncio.sleep(delay)
    if i == 2: raise TimeoutError("slow source")
    return i * i
async def fan_out(delays):
    return await asyncio.gather(*map(worker, range(4), delays), return_exceptions=True)
delays = [0.03, 0.01, 0.02, 0.04]
res = asyncio.run(fan_out(delays))                    # results keep input order
print([r for r in res if not isinstance(r, Exception)], type(res[2]).__name__)  # [0, 1, 9] TimeoutError
print(round(sum(delays), 2), max(delays), round(0.95 ** 10, 3))  # 0.1 0.04 0.599
```

**Gotchas & Edge Cases:**

- **One failed branch can void the step:** a LangGraph superstep (as of 2026-12) is transactional, so if any branch raises, none of its updates apply. A checkpointer keeps successful siblings' writes so they are not re-run on resume.
- **`gather` does not cancel siblings:** by default it raises the first exception while the others keep running and billing. Collect exceptions, as above, or use a `TaskGroup` to cancel.
- **Partial results must be labelled:** synthesizing 8 of 10 branches is fine only if the answer says which two are missing and the merge enforces a minimum.
- **Completion and merge order are not guaranteed:** LangGraph (as of 2026-12) does not promise a consistent order for parallel updates. Write an index with each result and sort in the reducer or reduce node.
- **Unbounded map hits rate limits:** 500 `Send` calls launch 500 workers. Cap the item list and set `max_concurrency`.
- **An empty map schedules nothing:** a reduce node triggered only by workers never runs. Route the empty list to it explicitly.
- **Exclusive vs parallel routing:** a router returning one label picks a branch; returning a list runs all of them. Validate model-written labels and add a fallback.
- **Tail latency grows with width:** with a 1% slow tail and 10 branches, `9.6%` of runs wait on a straggler. Set per-branch deadlines.
- **Subgraph state does not all cross over:** a compiled subgraph added as a node in LangGraph (as of 2026-12) shares only the keys both schemas declare. With different schemas, call it inside a node and map inputs and outputs yourself.
- **The supervisor becomes the bottleneck:** every worker report passes through its context. Return short conclusions plus artifact pointers.

**See:** [Graph Primitives and Execution Semantics](#graph-primitives-and-execution-semantics) · [Multi-Agent Architectures and Topologies](multi_agent.md#multi-agent-architectures-and-topologies) · [Parallel vs Sequential Test-Time Compute](../08_reasoning/test_time_scaling.md#parallel-vs-sequential-test-time-compute) · **Learn more:** [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api) · [LangGraph control flow](https://docs.langchain.com/oss/python/langgraph/graph-api-control-flow)

---

### Graph State Management, Reducers, and Checkpointing

**What:** State is the typed record that nodes read and update. A reducer defines how several writes to one key combine; a checkpointer saves state per thread at superstep boundaries. Together they make parallel merges explicit and let runs pause, resume and replay.

**Why/When:** Needed for human approval, crash recovery, time-travel debugging and any parallel branch that writes a shared key.

**Key eq:** Key $k$ with reducer $\rho_k$ and writes $u_1, \ldots, u_m$; order does not matter only if writes commute under $\rho_k$:

```math
s_k' = \rho_k(\ldots \rho_k(\rho_k(s_k, u_1), u_2) \ldots, u_m), \qquad \rho_k(\rho_k(s, a), b) = \rho_k(\rho_k(s, b), a)
```

**Example:**

```python
import operator
reducers = {"docs": operator.add, "best": max}            # declared per state key
def barrier(state, updates):
    seen = set()
    for k, v in (kv for u in updates for kv in u.items()):
        if k in seen and k not in reducers: return f"error: concurrent write to {k!r}"
        state = {**state, k: reducers[k](state[k], v) if k in reducers else v}
        seen.add(k)
    return state
s = {"docs": [], "best": 0.0, "answer": ""}
print(barrier(s, [{"docs": ["a"], "best": 0.4}, {"docs": ["b"], "best": 0.9}]))  # {'docs': ['a', 'b'], 'best': 0.9, 'answer': ''}
print(barrier(s, [{"answer": "x"}, {"answer": "y"}]))  # error: concurrent write to 'answer'
```

**Gotchas & Edge Cases:**

- **Loud in LangGraph, silent by hand:** two same-step writes to a key without a reducer raise `InvalidUpdateError` in LangGraph (as of 2026-12); a hand-rolled `dict.update` keeps the last one and loses the other.
- **List concatenation is order-sensitive:** `operator.add` is associative but not commutative. Sort by an explicit key when order matters.
- **Append reducers duplicate on re-entry:** a retried turn or repeated retrieval adds the same items again. Deduplicate by stable ID, as LangGraph's `add_messages` does for message IDs (as of 2026-12).
- **Returning `[]` does not clear:** a merging reducer keeps prior data. LangGraph (as of 2026-12) uses `Overwrite` to replace or reset a value.
- **Resume re-runs the node:** in LangGraph (as of 2026-12), code before `interrupt()` executes again, and a bare `except Exception` around it swallows the pause signal. Put side effects after the pause or make them idempotent.
- **Durability is a setting:** in LangGraph (as of 2026-12), `durability="exit"` saves nothing mid-run, `"async"` can lose a checkpoint in a crash, and `"sync"` writes before the next step. In-memory savers lose everything on restart.
- **Checkpoints rewind state, not the world:** replaying from an old checkpoint can send the email again. Use idempotency keys, event sourcing (rebuilding state from an append-only event log) or a saga (undoing completed steps with compensating actions in reverse order).
- **Storage grows quadratically:** full values saved every step make $N$ appends cost $O(N^2)$ bytes. Store large artifacts by reference, prune old threads, or evaluate the beta `DeltaChannel` (`langgraph>=1.2`, as of 2026-12).
- **Thread IDs are not authorization:** a guessed or reused ID exposes another user's state, including secrets and personal data. Check ownership and encrypt at rest.

**See:** [Durable Execution and Replay-Safe Checkpointing](production_agentops.md#durable-execution-and-replay-safe-checkpointing) · [Multi-Turn and Multi-Agent Shared Memory](memory.md#multi-turn-and-multi-agent-shared-memory) · **Learn more:** [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence) · [Event Sourcing (Fowler)](https://martinfowler.com/eaaDev/EventSourcing.html) · [Saga pattern](https://microservices.io/patterns/data/saga.html) · [LangGraph checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers) · [LangGraph interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)

---

### Graph Engineering vs Loop Engineering

**What:** Loop engineering designs one iterate-and-verify cycle: when to retry and when to stop. Graph engineering designs the topology: which unit runs next, what runs in parallel and what state passes between units. A loop is a graph with one cycle, and production graphs usually contain several loops.

**Why/When:** Decide this when an agent script grows phases with different models, tools, permissions or retry budgets.

**Key eq:** A loop applies one body $f$; a graph also carries the current node $v_t$ and routes with $r$:

```math
\mathrm{loop:}\ s_{t+1} = s_t \oplus f(s_t), \qquad \mathrm{graph:}\ s_{t+1} = s_t \oplus f_{v_t}(s_t), \quad v_{t+1} = r_{v_t}(s_{t+1})
```

**Example:**

```python
T = {("generate", "ok"): "verify", ("verify", "fail"): "generate", ("verify", "pass"): "done"}
def run(verdicts, limit=3):
    node, tries, path = "generate", 0, ""
    while node not in ("done", "escalate"):
        path, event = path + node[0], "ok"
        if node == "verify": event, tries = next(verdicts), tries + 1
        node = "escalate" if event == "fail" and tries >= limit else T[node, event]
    return path, node
print(run(iter(["fail", "pass"])))  # ('gvgv', 'done')
print(run(iter(["fail", "fail", "fail"])))  # ('gvgvgv', 'escalate')
```

**Gotchas & Edge Cases:**

- **Graph first is often over-engineering:** start with a loop. HG suggests refactoring once the body holds more than 3–4 distinct phases.
- **Explicit edges do not make models deterministic:** the path is constrained, but each node output and LLM-chosen route still varies between runs.
- **A loop hidden inside a node is one checkpoint:** a crash at iteration 19 restarts at iteration 1. Make expensive iterations graph steps.
- **Too many tiny nodes lose context:** each node knows only what state carries, so reasons and rejected options vanish at boundaries. Split where tools, permissions or verification differ.
- **A graph cycle is not bounded for free:** it needs the same iteration, budget and stagnation exits as a `while` loop.
- **Per-task retry is not a cycle:** DAG schedulers can re-run one failed task, but cannot route a failed `verify` back to `generate`. That needs an outer loop or a runtime with back edges.
- **Routers that call models are hard to test:** let a node write the decision into state and keep the router a pure function of state.
- **A framework is optional:** the transition table above is a finite-state machine in a few lines. Add a runtime for persistence, fan-out and interrupts, not for the drawing.

**See:** [Production Agent Loops and Verification Engineering](harness_loops.md#production-agent-loops-and-verification-engineering) · [Termination Engineering, Escalation, and Loop Economics](harness_loops.md#termination-engineering-escalation-and-loop-economics) · [Deterministic Workflows vs Autonomous Agent Patterns](patterns_security.md#deterministic-workflows-vs-autonomous-agent-patterns) · **Learn more:** [Finite-state machine](https://en.wikipedia.org/wiki/Finite-state_machine) · [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)

---

### Graph Failure Modes and Anti-Patterns

**What:** Graph failures come from structure and state, not only from model output: oversized nodes, hidden data dependencies, unguarded cycles, schema drift and conflicting parallel writes. Many finish without an exception, so they surface as wrong results, stalls or large bills.

**Why/When:** Use as a review checklist before deploying a graph and when tracing a run that looped, skipped work or lost data.

**Key eq:** A cycle terminates if a persisted counter strictly increases on every lap and the router exits at limit $L$:

```math
n_{t+1} = n_t + 1, \qquad r(s_t) = \mathrm{escalate} \quad \mathrm{if} \quad n_t \ge L
```

**Example:**

```python
def run(count_in_router, limit=3, cap=25):
    state = {"retries": 0}
    for step in range(1, cap + 1):                   # runtime backstop, not the real guard
        if not count_in_router: state = {"retries": state["retries"] + 1}   # node update
        view = dict(state)                           # the router only gets a copy
        if count_in_router: view["retries"] += 1     # discarded when the router returns
        if view["retries"] >= limit: return "escalated", step
    return "recursion_limit", cap
print(run(count_in_router=True))  # ('recursion_limit', 25)
print(run(count_in_router=False))  # ('escalated', 3)
```

**Gotchas & Edge Cases:**

- **Counter updated in the router:** routing functions choose the next node and their state changes are not saved. Increment in a node on the cycle.
- **The default backstop is huge:** LangGraph's default `recursion_limit` is 10,007 supersteps from version 1.1.4 (as of 2026-12). Set `recursion_limit` explicitly and keep a smaller domain guard with an escalation path.
- **Counters outlive the request:** on a reused thread, last turn's `retries` can force immediate escalation. Reset per-task fields at the entry node.
- **God node:** one prompt that classifies, retrieves, decides and formats cannot be tested or blamed by part. Split by responsibility and permission.
- **Implicit state coupling:** a node reads a field that some distant node happens to write. Declare each node's inputs and outputs and check that every read has an earlier writer.
- **Schema drift is quiet:** HG notes that LangGraph (as of 2026-12) does not check `TypedDict` types at run time and drops returned keys absent from the schema. Validate at boundaries and test renames.
- **Non-idempotent retries:** a node that writes, then fails, writes again. Derive the idempotency key from stable run, step and argument identity, not a fresh random ID.
- **Escalation paths rot:** the exhaustion branch rarely runs in happy-path tests. Force it in CI and assert what it persists and reports.

**See:** [Graph State Management, Reducers, and Checkpointing](#graph-state-management-reducers-and-checkpointing) · [Failure Models of Long-Running Agents](production_agentops.md#failure-models-of-long-running-agents) · [Multi-Agent Failure Modes and Coordination Tax](multi_agent.md#multi-agent-failure-modes-and-coordination-tax) · **Learn more:** [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api) · [Idempotence](https://en.wikipedia.org/wiki/Idempotence)
