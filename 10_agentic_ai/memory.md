# Agentic Memory
> Scope: memory types, storage and indexing, write, update and forgetting operations, shared memory, proactive and RL-trained memory, evaluation · **Related:** [context_engineering.md](context_engineering.md) · [rag.md](rag.md) · [multi_agent.md](multi_agent.md) · **Source:** HG Ch. 19 + agent-memory literature

### Taxonomy of Agentic Memory

**What:** Working memory is what sits in the context window now. Episodic memory records past events, semantic memory holds facts detached from any one event, and procedural memory stores how to do things, as skills, code or model weights.

**Why/When:** Deciding what a long-running or multi-session agent keeps, where it lives and how it is retrieved.

**Key eq:** At step $t$ the agent reads memory $M$, acts, then writes, with history $h_t$ and system prompt $s_t$:

$$
c_t = R(o_t, M), \qquad a_t \sim \pi_\theta(\cdot \mid s_t, c_t, h_t), \qquad M \leftarrow W(M, (o_t, a_t, r_t))
$$

**Example:**

```text
working     prompt window: current task, open file, last error      (this call only)
episodic    {when: 2026-12-16, task: "fix auth None error", outcome: "null check worked"}
semantic    {subject: "repo X", fact: "uses pytest", source: "turn 4", valid_from: 2026-12-01}
procedural  skill deploy: run tests -> build image -> push -> update manifest
promotion   episodes --reflection--> semantic fact;  episodes --verified success--> skill
```

**Gotchas & Edge Cases:**

- **Boundaries are conventions:** Reflexion's authors call their reflection store an episodic buffer, while HG files the distilled insights under semantic memory. State your own definitions.
- **Working memory is not durable:** it is lost on restart or compaction. Persist what must survive.
- **A checkpoint is not memory:** saved graph state resumes one run; it does not make knowledge searchable across runs.
- **Semantic facts still have scope:** "deploys happen on Friday" holds for one team and one period. Store subject, source and validity, not a bare sentence.
- **One pool for everything:** facts, transcripts and instructions compete in the same top-k. Separate stores or filter by type.
- **Procedural memory is executable:** a stored skill such as Voyager's code library can carry bugs or malicious steps. Test and review before reuse, and sandbox execution.
- **Unverified success gets frozen:** a lucky trajectory saved as a skill repeats forever. Require an outcome check before promotion.
- **Weights are memory too:** fine-tuning on trajectories consolidates skills, but they cannot be inspected or deleted per item.
- **Memory is untrusted input:** one poisoned write can affect every later session. Keep provenance and never treat recalled text as instructions.
- **Bigger windows do not remove memory:** long context still costs tokens on every call and recalls unevenly.

**See:** [Agent Skills Architecture and Lifecycle](protocols.md#agent-skills-architecture-and-lifecycle) · [Context Window Management and Compaction](harness_loops.md#context-window-management-and-compaction) · **Learn more:** [Generative Agents (arXiv:2304.03442)](https://arxiv.org/abs/2304.03442) · [Reflexion (arXiv:2303.11366)](https://arxiv.org/abs/2303.11366) · [Voyager (arXiv:2305.16291)](https://arxiv.org/abs/2305.16291)

---

### Memory Storage Architectures and Indexing

**What:** External memory can live in files, key-value rows, keyword or vector indexes, or temporal knowledge graphs, often layered into a small hot tier in context and larger searchable tiers outside it. MemGPT lets the model move data between tiers with function calls.

**Why/When:** Any agent whose history outgrows its window. The store follows the query type: exact lookup, similarity, time or relationships.

**Key eq:** Raw dense-index size for $N$ vectors of dimension $D$ at $b$ bits per dimension, excluding text, metadata and graph links:

$$
\mathrm{bytes} = \frac{N D b}{8}
$$

**Example:**

```python
N, D = 10_000_000, 1024
for name, bits in [("float32", 32), ("int8", 8), ("binary", 1)]:
    print(name, N * D * bits / 8 / 1e9, "GB")
# float32 40.96 GB
# int8 10.24 GB
# binary 1.28 GB
```

**Gotchas & Edge Cases:**

- **Raw vectors are a lower bound:** ANN graphs, metadata, replicas and the original text add to it. Size from a measured sample.
- **Quantization trades recall:** int8 and binary codes need a rescoring pass with higher precision for close candidates.
- **Vector search cannot count:** "how many tickets last week?" needs a database query, not the top-k similar notes.
- **Unsafe keys:** HG's tiered-memory listing keys entries by the first 64 characters, so two facts with a shared prefix overwrite or hide each other. Use unique IDs or full-content hashes.
- **Tenant isolation:** filter by user and tenant inside the query, not after ranking. A missing filter leaks another person's memory.
- **Deletion must cascade:** summaries, graph edges, caches and backups keep copies of a deleted fact. Track what was derived from what.
- **Read-after-write lag:** a fresh write may not be searchable yet. Keep recent writes in the hot tier until indexed.
- **Re-embedding:** changing the embedding model means rebuilding the index. Keep the source text, never only the vector.
- **Eviction needs a policy:** plain LRU drops rare but critical facts such as an allergy. Pin them or weight by importance.
- **Warn before eviction:** MemGPT sends a memory-pressure message (for example at 70% of the window) so the model can save state before messages leave the queue.
- **Start simple:** for small stores, plain files with text search or exact cosine are easier to debug than an ANN service.

**See:** [Dense, Sparse, and Hybrid Retrieval](rag.md#dense-sparse-and-hybrid-retrieval) · [GraphRAG and Structured Knowledge Retrieval](agentic_rag.md#graphrag-and-structured-knowledge-retrieval) · [Quantization Fundamentals](../04_llm_training/compression.md#quantization-fundamentals) · **Learn more:** [MemGPT (arXiv:2310.08560)](https://arxiv.org/abs/2310.08560) · [Zep (arXiv:2501.13956)](https://arxiv.org/abs/2501.13956)

---

### Memory Operations and Consolidation

**What:** Memory needs write, retrieve, update, forget and reflect operations. Consolidation turns raw events into fewer, better entries. Bi-temporal stores record both when a fact was true and when the agent knew it, so updates need not destroy history.

**Why/When:** Changing preferences, deadlines and system state, background "sleep-time" memory jobs, and audits of what an agent believed.

**Key eq:** Generative Agents min-max scales recency, importance and relevance to $[0, 1]$ (bars below) with weights $\alpha_{\mathrm{rec}}, \alpha_{\mathrm{imp}}, \alpha_{\mathrm{rel}}$, with recency decaying over hours $\Delta h$ since last retrieval:

$$
\mathrm{score} = \alpha_{\mathrm{rec}} \overline{0.995^{\Delta h}} + \alpha_{\mathrm{imp}} \overline{I} + \alpha_{\mathrm{rel}} \overline{\cos(v_q, v_m)}
$$

**Example:**

```python
INF = 99                       # days: 1 = Monday, 4 = Thursday
rows = [("Fri", 1, INF, 1, 4),            # value, valid_from, valid_to, recorded, superseded
        ("Fri", 1, 4, 4, INF), ("next Mon", 4, INF, 4, INF)]
def believed(world, known):
    return [v for v, vf, vt, rec, sup in rows if vf <= world < vt and rec <= known < sup]
print(believed(world=5, known=2))  # ['Fri']
print(believed(world=5, known=5))  # ['next Mon']
print(believed(world=2, known=5))  # ['Fri']
```

**Gotchas & Edge Cases:**

- **Overwrite destroys the past:** the deadline history above survives only because updates close old rows and insert new ones. The 2025 Mem0 paper's graph variant likewise marks obsolete relations invalid (graph memory was later removed from open-source Mem0, as of 2026-12).
- **Decay is not validity:** recency ranking cannot say when a fact stopped being true. Use explicit validity intervals.
- **Recency of access vs creation:** the Generative Agents paper decays from last retrieval, while HG's formula uses creation time. Decay from access keeps popular stale facts hot.
- **Write everything, retrieve nothing:** noise crowds out facts. Filter writes, but keep the raw log so a bad filter can be rerun.
- **Updates are LLM decisions:** The Mem0 paper (2025) has the model choose ADD, UPDATE, DELETE or NOOP, and a wrong DELETE loses a true fact. Current open-source Mem0 (as of 2026-12) extracts ADD-only, trading that risk for stale entries that retrieval must rank down. Log each operation with its evidence.
- **Contradiction is not always change:** "likes tea" and "ordered coffee" can both hold. Ask or keep both with timestamps.
- **Summaries of summaries drift:** repeated compression invents and drops details. Re-derive from source events.
- **Reflection can amplify errors:** an insight built from a few episodes becomes a rule. Store its supporting IDs and let evidence revoke it.
- **Evolving notes mutate history:** A-MEM lets new notes rewrite older ones' context and tags. Version entries if you need audits.
- **Background jobs race live writes:** consolidation can overwrite a newer fact. Stage results in a separate store, test them, then commit.
- **Retries duplicate memories:** make writes idempotent with a source-event ID.

**See:** [Durable Execution and Replay-Safe Checkpointing](production_agentops.md#durable-execution-and-replay-safe-checkpointing) · [Test-Time Adaptation and Harness Learning](../08_reasoning/rl_for_reasoning.md#test-time-adaptation-and-harness-learning) · **Learn more:** [Mem0 (arXiv:2504.19413)](https://arxiv.org/abs/2504.19413) · [A-MEM (arXiv:2502.12110)](https://arxiv.org/abs/2502.12110) · [Zep (arXiv:2501.13956)](https://arxiv.org/abs/2501.13956)

---

### Multi-Turn and Multi-Agent Shared Memory

**What:** Across turns, memory keeps a user model and session summaries. Across agents, a shared store or blackboard lets one agent read what another found, which also shares mistakes and requires rules for concurrent writes and access.

**Why/When:** Personal assistants that continue across sessions, and teams of planner, worker and critic agents working on one task.

**Key eq:** Agent $i$ reads private and shared memory. A versioned write commits only if nothing changed since the read:

$$
c_i = R(q_i, M_i) \cup R(q_i, M_{\mathrm{shared}}), \qquad \mathrm{commit} \iff v_{\mathrm{read}} = v_{\mathrm{current}}
$$

**Example:**

```python
store = {"owner": ("nobody", 0)}          # key -> (value, version)
def cas(key, value, seen):
    if store[key][1] != seen: return False      # changed since we read it
    store[key] = (value, seen + 1); return True
_, va = store["owner"]; _, vb = store["owner"]  # agents A and B both read version 0
print(cas("owner", "agent A", va), cas("owner", "agent B", vb))  # True False
print(store["owner"])  # ('agent A', 1)
```

**Gotchas & Edge Cases:**

- **Last-write-wins loses work silently:** without the version check B overwrites A. On rejection, re-read and merge.
- **Check-then-set must be atomic:** the toy function is not thread-safe. Use the database's transaction or conditional write.
- **Errors spread:** one hallucinated "test passed" entry is trusted by every reader. Record writer, evidence and confirmation status.
- **Averaging does not merge text:** confidence-weighted merging works for numbers, and LLM confidences are poorly calibrated. Assign an owner per field or escalate conflicts.
- **Voting is weak on correlated agents:** copies of one model repeat the same mistake. Verify against an external source.
- **Scope leaks:** personal, team and organization memories need separate namespaces and access checks on every read.
- **Inferred preferences are guesses:** "usually asks for Python" is not a stated choice. Mark inferred entries and let the current request win.
- **Personalization needs consent:** let users see and delete memories, and set retention limits. Proactively recalling a sensitive detail damages trust.
- **Replaying whole histories:** injecting every past turn grows cost without bound. Keep recent turns verbatim and retrieve the rest.
- **Shared visibility is not coordination:** two agents can still start the same subtask. Add claims with expiry or a controller that assigns work.

**See:** [Coordination Mechanisms and Handoff Protocols](multi_agent.md#coordination-mechanisms-and-handoff-protocols) · [Graph State Management, Reducers, and Checkpointing](graph_orchestration.md#graph-state-management-reducers-and-checkpointing) · **Learn more:** [MemGPT (arXiv:2310.08560)](https://arxiv.org/abs/2310.08560) · [Mem0 (arXiv:2504.19413)](https://arxiv.org/abs/2504.19413)

---

### Proactive Memory, RL-Trained Memory, and Evaluation

**What:** Proactive memory uses a separate agent that watches the executor and injects a reminder only when it would change the next action. RL can train memory decisions from task outcomes. Evaluation checks what was stored, retrieved, updated and correctly refused.

**Why/When:** Long tool-using runs where the agent forgets constraints or repeats failed attempts, and before shipping any memory layer.

**Key eq:** HG's shaped reward, with weights $w$ and $r_{\mathrm{write}} = -\lambda \mathbf{1}[\mathrm{write}]$ a penalty per write:

$$
r_t^{\mathrm{mem}} = r_t^{\mathrm{task}} + w_{\mathrm{ret}} r_t^{\mathrm{retrieve}} + w_{\mathrm{wr}} r_t^{\mathrm{write}} + w_{\mathrm{con}} r_t^{\mathrm{consistency}}
$$

**Example:**

```python
gold = {"allergy": "penicillin", "city": "Pune", "diet": "vegan"}
memory = {"allergy": "penicillin", "city": "Delhi"}   # city is stale, diet never written
ans = {k: memory.get(k, "unknown") for k in gold}
correct = sum(ans[k] == gold[k] for k in gold)
wrong = sum(ans[k] not in (gold[k], "unknown") for k in gold)
print(round(correct / 3, 3), round(wrong / 3, 3), ans["diet"])  # 0.333 0.333 unknown
```

**Gotchas & Edge Cases:**

- **Stale, missing and abstained differ:** a confident old city is worse than "unknown". Report the three rates separately.
- **Reminding every step hurts:** in the proactive-memory study HG cites, selective intervention beats injecting a reminder at every step. Silence must be an allowed action.
- **Gains depend on the executor:** HG reports Terminal-Bench 2.0 pass@1 rising from 37.6% to 45.9% with a Sonnet 4.5 executor and from 43.5% to 45.9% with Opus 4.6, using an Opus 4.6 memory agent (as of 2026-12).
- **The memory agent costs tokens:** a frontier-model call at each memory step can erase the savings. Compare success per dollar against no memory.
- **Penalizing writes can teach amnesia:** a large write cost makes "store nothing" optimal. Check recall on delayed queries.
- **Credit is delayed:** a memory's value may appear many episodes later, and a retrieved item is not necessarily the cause of success.
- **Learned relevance can be gamed:** a policy optimizes the scorer, not usefulness. Keep outcome checks held out.
- **Aggregates hide regressions:** Zep reports LongMemEval relative gains of up to 18.5% (2025 paper), yet its table shows drops for some categories, for example knowledge-update with GPT-4o-mini (76.9% to 74.4%, same paper).
- **Vendor comparisons are self-reported:** The 2025 Mem0 paper reports 26% relative improvement over OpenAI's memory on LoCoMo, and 91% lower p95 latency than full context (under the paper's multi-op pipeline). Rerun on your own traffic.
- **Short benchmarks miss slow failures:** bloat, drift and contradictions build over months. Track staleness, write rate and storage growth in production.
- **Abstention must be tested:** include questions whose answer was never said, or invented recollections go unnoticed.

**See:** [Task Completion and Outcome Verification](../09_evaluation/agentic_metrics.md#task-completion-and-outcome-verification) · [Cost, Latency, and Token-Budget Metrics](../09_evaluation/agentic_metrics.md#cost-latency-and-token-budget-metrics) · **Learn more:** [Zep (arXiv:2501.13956)](https://arxiv.org/abs/2501.13956) · [Mem0 (arXiv:2504.19413)](https://arxiv.org/abs/2504.19413)
