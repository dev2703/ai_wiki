# Multi-Agent Systems
> Scope: topologies, roles and context isolation, coordination and handoffs, failure modes and coordination cost, multi-agent RL and process-centric teams · **Related:** [protocols.md](protocols.md) · [graph_orchestration.md](graph_orchestration.md) · [harness_loops.md](harness_loops.md) · **Source:** HG Ch. 28–29 + multi-agent papers

### Multi-Agent Architectures and Topologies

**What:** A multi-agent system splits work among several LLM agents, each with its own prompt, tools and context. The topology fixes who can message whom and who decides: supervisor, hierarchy, pipeline, peer mesh, or swarm, where control passes from agent to agent.

**Why/When:** Research assistants, software-engineering teams and support triage. Choose it from the task's dependency structure before writing role prompts.

**Key eq:** Undirected links among $n$ agents, counting the supervisor as one of them:

$$
E_{\mathrm{star}} = E_{\mathrm{tree}} = E_{\mathrm{pipeline}} = n - 1, \qquad E_{\mathrm{mesh}} = \frac{n (n - 1)}{2}
$$

**Example:**

```python
n = 6                                                          # 6 agents (includes supervisor if any)
topologies = {                                                 # (edges, msgs_per_round, latency_hops)
    "pipeline": (n - 1, n - 1, n - 1),
    "star": (n - 1, 2 * (n - 1), 2),                           # fan-out + collect
    "2lvl_tree": (n - 1, 2 * (n - 1), 4),
    "mesh_2rnd": (n * (n - 1) // 2, 2 * n * (n - 1), 2),       # all-to-all x 2 rounds
}
for name, stats in topologies.items():
    print(f"{name:9s}: edges={stats[0]:2d} msgs={stats[1]:2d} hops={stats[2]}")
# pipeline : edges= 5 msgs= 5 hops=5 | star     : edges= 5 msgs=10 hops=2
# 2lvl_tree: edges= 5 msgs=10 hops=4 | mesh_2rnd: edges=15 msgs=60 hops=2
```

**Gotchas & Edge Cases:**

- **Team by default:** a single agent with good tools is the baseline. Add agents for parallel search, separate context or separate permissions, not for an org chart.
- **Supervisor bottleneck:** every decision and result passes through one model and one window, so its mistake misroutes the whole team.
- **Pipeline error compounding:** stages inherit upstream mistakes. Put a check between stages rather than only at the end.
- **Mesh traffic grows quadratically:** peer broadcast multiplies messages and leaves no natural owner of termination. Sparsify links and name one finisher.
- **Swarm ping-pong:** local handoffs can cycle from A to B to A, with no global view to notice. Cap hops and escalate.
- **Hierarchy loses detail:** each level summarizes the one below and adds latency. Flatten unless a manager cannot hold its workers' results.
- **Parallel is not independent:** subtasks that share files or decisions create merge conflicts. Coding often has fewer parallel parts than research.
- **Latency follows the slowest branch:** a synchronous supervisor waits for every parallel worker, so set deadlines and accept partial results.
- **Debate agreement is not truth:** agents built on one model share blind spots and can converge on a wrong answer. Compare against self-consistency at the same token budget.
- **Rules of thumb are not laws:** HG Part V suggests centralized below 5 agents and hierarchical or swarm above 20, and rates topologies only qualitatively.
- **Framework names drift:** CrewAI separates event-driven Flows from autonomous Crews (as of 2026-12). Describe the topology independently of the library.

**See:** [Core Graph Topologies and Fan-Out Fan-In](graph_orchestration.md#core-graph-topologies-and-fan-out-fan-in) · [Deterministic Workflows vs Autonomous Agent Patterns](patterns_security.md#deterministic-workflows-vs-autonomous-agent-patterns) · [Best-of-N Sampling and Majority Voting](../08_reasoning/test_time_scaling.md#best-of-n-sampling-and-majority-voting) · **Learn more:** [AutoGen (arXiv:2308.08155)](https://arxiv.org/abs/2308.08155) · [Multiagent Debate (arXiv:2305.14325)](https://arxiv.org/abs/2305.14325) · [CrewAI introduction](https://docs.crewai.com/en/introduction)

---

### Role Specialization and Context Isolation

**What:** Role specialization gives each agent a narrow objective, its own tools and an output contract. Context isolation gives each one a separate window, so exploratory detail stays local and only a distilled result returns. A role differs materially when its information, tools or checks differ, not just its persona.

**Why/When:** Orchestrator-worker research, critic or verifier loops, role-playing pairs such as CAMEL's user and assistant, and staged software teams such as ChatDev and MetaGPT.

**Key eq:** Lead window with base $W_0$ and $k$ workers, each reading $w_i$ tokens and returning a summary of $s_i \ll w_i$:

$$
W_{\mathrm{isolated}} = W_0 + \sum_{i=1}^{k} s_i, \qquad W_{\mathrm{shared}} = W_0 + \sum_{i=1}^{k} w_i
$$

**Example:**

```python
base, k, raw, summary = 10_000, 5, 40_000, 1_000               # tokens per brief, reading, summary
shared_1, lead_1 = base + k * raw, base + k * summary
workers = k * (base + raw)                                     # one-shot isolated worker reads
print("1 turn  shared:", shared_1, "lead:", lead_1, "team:", lead_1 + workers)
# 1 turn  shared: 210000 lead: 15000 team: 265000
turns = 4                                                      # follow-up turns re-read lead context
shared_4, team_4 = turns * shared_1, turns * lead_1 + workers
print("4 turns shared:", shared_4, "team:", team_4, "savings:", round(1 - team_4 / shared_4, 2))
# 4 turns shared: 840000 team: 310000 savings: 0.63
```

**Gotchas & Edge Cases:**

- **Smaller window, bigger bill (at 1 turn):** the lead holds 15,000 tokens instead of 210,000, yet the team processes 265,000 tokens on turn 1. Isolation pays off over follow-up turns that re-read the lead context (4 turns: 310,000 vs 840,000, saving 63%). Count every agent's tokens, including repeated turns.
- **Vague briefs:** "research the chip shortage" yields duplicated searches and gaps. Give each worker an objective, output format, sources or tools, and boundaries.
- **Over-compression:** a summary drops the evidence and caveats the lead needs. Have workers save artifacts and return references with their findings.
- **Hidden decisions collide:** isolated coders may choose incompatible interfaces. Fix contracts first, or keep tightly coupled work in one context.
- **Persona is not permission:** a "reviewer" with write access can still edit. Enforce tool allow-lists and credentials outside the prompt.
- **Self-review bias:** a critic on the same model and context tends to accept the same mistakes. Add tests or other external checks, and consider a different model.
- **Role drift and overlap:** agents take over each other's jobs or leave a duty unowned. Assign one owner per deliverable and validate outputs against the role contract.
- **Personas add no knowledge:** five styles of one model are not five independent experts.
- **Shared scratchpads undo isolation:** injected text, secrets and personal data spread to every reader. Pass only what the task needs.
- **Parallel writers:** two agents editing one file silently overwrite each other. Give each a separate workspace or allow one writer.
- **Guessing instead of asking:** a worker missing a detail may invent it. ChatDev's communicative dehallucination has the assistant request specifics before answering.

**See:** [Context Window Management and Compaction](harness_loops.md#context-window-management-and-compaction) · [Multi-Turn and Multi-Agent Shared Memory](memory.md#multi-turn-and-multi-agent-shared-memory) · [Iterative Self-Refinement and Verifier Loops](../08_reasoning/test_time_scaling.md#iterative-self-refinement-and-verifier-loops) · **Learn more:** [CAMEL (arXiv:2303.17760)](https://arxiv.org/abs/2303.17760) · [ChatDev (arXiv:2307.07924)](https://arxiv.org/abs/2307.07924) · [Anthropic multi-agent research system](https://www.anthropic.com/research/multi-agent-research-system)

---

### Coordination Mechanisms and Handoff Protocols

**What:** Coordination decides how agents share information, divide work and resolve disagreement: messages, a shared blackboard, task graphs, bidding, voting or traces left in artifacts (stigmergy). A handoff transfers ownership of a task with the context, constraints and authority the receiver needs.

**Why/When:** Supervisor routing, swarm triage, AutoGen conversations and ChatDev's chat chain all need an explicit answer to who acts next and when the work is done.

**Key eq:** Weighted vote over outputs $o_i$, and a Contract Net bid score with confidence $c_b$, time $t_b$ and exchange rate $\lambda_t$:

$$
o^{\ast} = \arg\max_{o} \sum_{i=1}^{n} w_i \mathbf{1}[o_i = o], \qquad \mathrm{score}_b = c_b - \lambda_t t_b
$$

**Example:**

```python
need = {"task_id", "goal", "done_when", "constraints", "owner", "hops"}
seen = set()
def accept(h):
    if need - h.keys(): return "missing " + ",".join(sorted(need - h.keys()))
    if h["hops"] >= 3: return "escalate"
    if h["task_id"] in seen: return "duplicate"
    seen.add(h["task_id"]); return "accepted"
msg = dict(task_id="t1", goal="refund order 7", done_when="ledger shows refund", constraints="max 50 EUR", owner="billing", hops=1)
print(accept(msg), accept(msg), accept({**msg, "hops": 3}))  # accepted duplicate escalate
print(accept({"task_id": "t2", "goal": "fix it"}))  # missing constraints,done_when,hops,owner
```

**Gotchas & Edge Cases:**

- **Lossy handoffs:** "please handle billing" drops constraints and actions already taken. Send goal, done criteria, constraints, state, side effects and artifact references.
- **No single owner:** two owners duplicate work and none strands it. Require an acknowledgement before the sender lets go.
- **Transfer versus call:** in a handoff the receiver takes over the conversation; with agent-as-a-tool the caller keeps control and gets a result. Mixing them loses replies.
- **Full-history handoffs:** passing the whole transcript grows every turn and leaks data. Summaries lose detail, so pair them with retrievable originals.
- **Redelivery and restarts:** the in-memory `seen` set above vanishes on a crash. Persist idempotency keys with the side effect.
- **Unit-mixing bid scores:** in `confidence - 0.1 * seconds`, a bid of (0.95, 10 s) scores −0.05 and loses to (0.20, 1 s) at 0.10. Normalize units, and do not trust self-reported confidence.
- **Majority is not independent evidence:** cloned agents make correlated errors. A quorum of $k \le n/2$ can also be met by two different answers.
- **Blackboard conflict rules:** "highest confidence wins" lets one overconfident agent lock a key. In-process locks do not protect distributed writers, so use versioned writes or reducers.
- **Task graphs that never finish:** a dependency cycle leaves no ready task, and a naive polling loop sleeps forever. Validate the graph and set deadlines.
- **Schema-valid is not correct:** structured messages fix parsing, not false content or embedded instructions.

**See:** [Graph State Management, Reducers, and Checkpointing](graph_orchestration.md#graph-state-management-reducers-and-checkpointing) · [Agent-to-Agent Protocol and Discovery](protocols.md#agent-to-agent-protocol-and-discovery) · [Termination Engineering, Escalation, and Loop Economics](harness_loops.md#termination-engineering-escalation-and-loop-economics) · **Learn more:** [AutoGen (arXiv:2308.08155)](https://arxiv.org/abs/2308.08155) · [ChatDev (arXiv:2307.07924)](https://arxiv.org/abs/2307.07924)

---

### Multi-Agent Failure Modes and Coordination Tax

**What:** Coordination tax is the extra tokens, latency, money and failure surface paid for using several agents instead of one. Many failures come from system design: unclear specifications, agents misaligned with each other, and weak verification of the result.

**Why/When:** Deciding whether a team beats one agent at equal budget, and classifying failed traces with the MAST taxonomy.

**Key eq:** Cost ratio, and success of a $k$-step chain with independent step success $p_i$ and no recovery:

$$
\mathrm{Tax} = \frac{C_{\mathrm{multi}}}{C_{\mathrm{single}}}, \qquad P_{\mathrm{chain}} = \prod_{i=1}^{k} p_i
$$

**Example:**

```python
fc1 = [11.8, 1.5, 15.7, 2.8, 12.4]                         # MAST v3 FM-1.1..1.5 (% of failures)
fc2 = [2.2, 6.8, 7.4, 0.85, 1.9, 13.2]                         # FM-2.1..2.6
fc3 = [6.2, 8.2, 9.1]                                          # FM-3.1..3.3
print("MAST:", [round(sum(x), 2) for x in (fc1, fc2, fc3)], "sum:", round(sum(fc1 + fc2 + fc3), 2))
# MAST: [44.2, 32.35, 23.5] sum: 100.05
p = 0.5                                                        # single-agent pass rate at 4x chat tokens
print("1-agent 3x retries (~12x):", round(1 - (1 - p)**3, 3), "multi/single:", 15 / 4)
# 1-agent 3x retries (~12x): 0.875 multi/single: 3.75
print("8-step no gate:", round(0.95**8, 3), "gated+1retry:", round((1 - 0.05**2)**8, 3))
# 8-step no gate: 0.663 gated+1retry: 0.98
```

**Gotchas & Edge Cases:**

- **Shares are not failure rates:** MAST v3 says how observed failures split across 14 modes, not how often a run fails. It draws on 1600+ traces from 7 frameworks, and each framework has its own profile.
- **Repetition and stopping:** step repetition (15.7%) and not recognizing completion (12.4%) are large shares. Add loop detection and explicit done criteria.
- **A verifier is not enough:** premature termination, missing verification and wrong verification make up 23.5% of observed failures. Check the end state, not only that code runs.
- **Prompt and topology fixes are partial:** in a MAST case study, ChatDev on ProgramDev-v0 rose from 25.0% to 34.4% with better prompts and 40.6% with a new topology, still failing most tasks.
- **Vendor uplift numbers:** Anthropic reports a 90.2% relative gain on an internal research eval for an Opus 4 lead with Sonnet 4 subagents over single Opus 4. It is not a general multi-agent result.
- **Token multiplier:** the same report puts agents at about 4× chat tokens and multi-agent systems at about 15×, so roughly 3.75× one agent. Token use alone explained 80% of variance on BrowseComp.
- **Unfair baselines:** give the single agent the same total budget, tools and retries before crediting the team.
- **Over-spawning:** Anthropic's early lead agents launched 50 subagents for simple queries. Scale agent count and tool calls to query complexity.
- **Telephone game:** facts mutate through repeated retelling. Keep originals as artifacts and pass references.
- **Error and injection cascades:** one hallucination or malicious page becomes trusted input downstream. Validate at agent boundaries.
- **No attribution:** without a trace id and parent span on every call, you cannot tell which agent caused the failure.
- **Brittle golden paths:** exact-transcript regression tests break on harmless variation. Test outcomes and invariants over repeated runs.

**See:** [Cost, Latency, and Token-Budget Metrics](../09_evaluation/agentic_metrics.md#cost-latency-and-token-budget-metrics) · [Failure Models of Long-Running Agents](production_agentops.md#failure-models-of-long-running-agents) · [Graph Failure Modes and Anti-Patterns](graph_orchestration.md#graph-failure-modes-and-anti-patterns) · **Learn more:** [Why Do Multi-Agent LLM Systems Fail? (arXiv:2503.13657)](https://arxiv.org/abs/2503.13657) · [Anthropic multi-agent research system](https://www.anthropic.com/research/multi-agent-research-system)

---

### Multi-Agent RL and Process-Centric Teams

**What:** Multi-agent RL models a team as a Markov game, where each learner's environment shifts because the others learn too. Centralized training with decentralized execution (CTDE) lets a critic see joint state and actions while each policy acts on local observations. Process-centric teams instead organize agents around a durable business workflow.

**Why/When:** Training cooperative or debating LLM teams, and event-driven enterprise automation such as procurement or compliance review (both framings follow HG Part V).

**Key eq:** CTDE policy gradient, and counterfactual credit for replacing policy $i$ with a default:

$$
\nabla_{\theta_i} J_i = \mathbb{E} [ \nabla_{\theta_i} \log \pi_{\theta_i} (a_i \mid o_i)\ Q_{\phi}^{i} (s, a_1, \dots, a_n) ]
$$

$$
\mathrm{credit}_i = J(\pi_1, \dots, \pi_n) - J(\pi_1, \dots, \pi_i^{\mathrm{def}}, \dots, \pi_n)
$$

**Example:**

```python
def cf_and_shapley(v):                                         # v maps (a0, a1) in {0,1}^2 -> reward
    cf = [round(v[(1, 1)] - v[(0, 1)], 2), round(v[(1, 1)] - v[(1, 0)], 2)]
    s0 = 0.5 * (v[(1, 0)] - v[(0, 0)]) + 0.5 * (v[(1, 1)] - v[(0, 1)])
    s1 = 0.5 * (v[(0, 1)] - v[(0, 0)]) + 0.5 * (v[(1, 1)] - v[(1, 0)])
    return cf, [round(s0, 2), round(s1, 2)]
and_g = {(0, 0): 0, (1, 0): 0, (0, 1): 0, (1, 1): 1}
or_g = {(0, 0): 0, (1, 0): 1, (0, 1): 1, (1, 1): 1}
asym = {(0, 0): 0.0, (1, 0): 0.7, (0, 1): 0.2, (1, 1): 1.0}
for name, g in [("AND", and_g), ("OR", or_g), ("asym", asym)]:
    print(name, "cf:", cf_and_shapley(g)[0], "shap:", cf_and_shapley(g)[1])
# AND cf: [1, 1] shap: [0.5, 0.5] | OR cf: [0, 0] shap: [0.5, 0.5]
# asym cf: [0.8, 0.3] shap: [0.75, 0.25]
```

**Gotchas & Edge Cases:**

- **Non-stationarity:** to independent learners, the other agents are part of an environment that keeps changing. In off-policy methods, old replay data describes partners that no longer exist.
- **Leaking the critic's view:** global state may train the critic but must not reach an actor's observation, or the policy fails when deployed.
- **Credits need not add up:** counterfactual difference rewards give each agent 1 on AND (total 2), 0 on a redundant OR pair, and `[0.8, 0.3]` (total 1.1) on the asymmetric game above; Shapley values always split the team reward cleanly (`[0.5, 0.5]`, `[0.5, 0.5]`, `[0.75, 0.25]`).
- **Counterfactuals are costly and noisy:** each needs extra rollouts, depends on the chosen default and varies between stochastic LLM runs. Average repeated trials.
- **Shared reward breeds free riders:** an agent can be rewarded for others' work. Use difference rewards or per-role checks, and watch for collusion.
- **Nash is not team-optimal:** no agent gaining by deviating alone does not mean the joint return is maximal.
- **Unreadable protocols:** optimizing messages only for reward can produce private codes. Constrain or monitor them when humans must audit.
- **Self-play collapse:** training only against the latest copy can cycle or narrow. Keep a pool of past opponents and an external verifier.
- **No gradients through APIs:** a hosted model with neither weights nor a training API cannot be trained this way. Tune prompts, routing or a small coordinator instead.
- **Exactly-once is not free:** a retried event can send a second order. Derive an idempotency key from the event and have the receiving system enforce it.
- **A process is not a chat:** it needs typed inputs and outputs, durable state and approval gates. Keep deterministic rules in code, and note that one agent may suffice.
- **Rigid SOPs miss exceptions:** MetaGPT-style procedures make intermediate outputs checkable, but still need an escalation path for cases they never described.

**See:** [Actor-Critic Methods and A2C](../06_rl/policy_gradients.md#actor-critic-methods-and-a2c) · [Long-Horizon Credit Assignment and Step Rewards](../07_rl_for_llms/agentic_rl.md#long-horizon-credit-assignment-and-step-rewards) · [Self-Play Proposer-Solver Loops and Collapse Prevention](../07_rl_for_llms/synthetic_data.md#self-play-proposer-solver-loops-and-collapse-prevention) · [Durable Execution and Replay-Safe Checkpointing](production_agentops.md#durable-execution-and-replay-safe-checkpointing) · **Learn more:** [MetaGPT (arXiv:2308.00352)](https://arxiv.org/abs/2308.00352) · [ChatDev (arXiv:2307.07924)](https://arxiv.org/abs/2307.07924) · [MADDPG (arXiv:1706.02275)](https://arxiv.org/abs/1706.02275)
