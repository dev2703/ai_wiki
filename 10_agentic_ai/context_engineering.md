# Context Engineering
> Scope: context assembly, long-context degradation and token budgets, semantic layers, ontologies and shared meaning, context governance · **Related:** [rag.md](rag.md) · [memory.md](memory.md) · [harness_loops.md](harness_loops.md) · **Source:** HG Ch. 20 + context-engineering literature

### Context Assembly as an Engineered Pipeline

**What:** Context assembly is the code that decides, for each request, which instructions, definitions, records, documents and memories enter the window and in what order. Treating it as named stages (resolve, retrieve, filter, pack, record provenance) makes each guarantee testable.

**Why/When:** Enterprise assistants and data agents, where the right answer depends on company-specific meaning, permissions and freshness.

**Key eq:** Choose a subset $C$ of allowed items, with value $v_i$, tokens $\ell_i$, budget $B$ and required items $M_{\mathrm{req}}$:

$$
\max_{C \subseteq A_{\mathrm{user}}} \sum_{i \in C} v_i \quad \text{subject to} \quad \sum_{i \in C} \ell_i \le B, \quad M_{\mathrm{req}} \subseteq C
$$

**Example:**

```python
items = [("def:active", 900, 1.0), ("def:revenue", 400, 1.0), ("doc:a", 500, .9),
         ("doc:b", 80, .2), ("doc:hr", 100, .99)]
def pack(budget, denied=("doc:hr",)):
    allowed = [i for i in items if i[0] not in denied]           # policy first
    out, used = [], 0
    for name, tok, _ in sorted(allowed, key=lambda i: (not i[0].startswith("def:"), -i[2])):
        if used + tok <= budget: out.append(name); used += tok
    return out, used
print(pack(1400))  # (['def:active', 'def:revenue', 'doc:b'], 1380)
print(pack(1000))  # (['def:active', 'doc:b'], 980)
```

**Gotchas & Edge Cases:**

- **Required definitions vanish silently:** at budget 1000 `def:revenue` is dropped without an error, as a greedy packer like HG's sketch would do. Fail or re-plan when a required item does not fit.
- **Greedy is not optimal:** score order can strand budget or prefer one large item over several useful ones. Log what was left out.
- **Filter before packing:** telling the model to ignore restricted text does not remove it. Enforce row and column policy in the data layer.
- **Estimated token counts:** characters divided by four is wrong for code and many languages. Count with the model's tokenizer, including message framing and tool schemas.
- **Similarity is not authority:** a wiki paraphrase can outrank the governed definition. Rank by source authority first, then score.
- **Ambiguous terms:** resolve confidently, ask, or refuse. Guessing between two "active customer" definitions yields a clean, wrong number.
- **Cache keys that are too small:** key on intent, user role and definition versions, or a cached bundle crosses access boundaries or goes stale.
- **No provenance, no debugging:** record source, version and retrieval time per item so a bad answer can be reconstructed.
- **Data is not instruction:** retrieved documents and tool output belong in clearly delimited data sections, though delimiters are not a security boundary.
- **Unstable ordering breaks prefix caching:** keep the fixed prefix byte-identical and append variable content after it.
- **Front-loading everything:** just-in-time loading keeps identifiers such as paths or queries and fetches content only when needed.

**See:** [System Prompts and Instruction Hierarchy](../04_llm_training/prompting.md#system-prompts-and-instruction-hierarchy) · [Tool Integration, Schemas, and Error Recovery](harness_loops.md#tool-integration-schemas-and-error-recovery) · **Learn more:** [Effective Context Engineering (Anthropic)](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)

---

### Context Rot, Lost-in-the-Middle, and Token Budgets

**What:** Accuracy can fall as context grows, even below the advertised window. Lost-in-the-middle is the positional case: information at the start or end is used better than information in the middle. A token budget allots the window deliberately.

**Why/When:** Long chats, agent runs full of tool output, many-document RAG and long-document QA.

**Key eq:** Free space in window $W_{\mathrm{ctx}}$. With $n$ turns of $u$ tokens, resending all history processes quadratically many input tokens:

$$
B_{\mathrm{free}} = W_{\mathrm{ctx}} - B_{\mathrm{sys}} - B_{\mathrm{tools}} - B_{\mathrm{hist}} - B_{\mathrm{docs}} - B_{\mathrm{out}}, \qquad \sum_{t=1}^{n} t u = \frac{u n (n+1)}{2}
$$

**Example:**

```python
window, reserve_out = 200_000, 8_000
used = {"system": 3_000, "tools": 40 * 600, "history": 90_000, "docs": 60_000}
free = window - reserve_out - sum(used.values())
print("tools:", used["tools"], "free:", free, "fit_12k:", free // 12_000)  # tools: 24000 free: 15000 fit_12k: 1
raw = sum(2_000 * t for t in range(1, 51))                     # 50 turns, 2k tokens added each turn
compacted = sum(4_000 + 2_000 * ((t - 1) % 10 + 1) for t in range(1, 51))
print("raw_50:", raw, "compact_10:", compacted, "saved:", round(1 - compacted / raw, 2))
# raw_50: 2550000 compact_10: 750000 saved: 0.71
```

**Gotchas & Edge Cases:**

- **Advertised window is not effective window:** RULER found that only half of the tested models claiming 32K or more stayed satisfactory at 32K (2024 paper).
- **Needle tests overstate ability:** models near-perfect on single-fact retrieval still drop on multi-hop tracing and aggregation. Test multi-hop and long-context suites such as LongBench alongside needle tests.
- **Position results are model-specific:** the U-shaped curve was measured on 2023-era models. Sweep depth and length on your model, for example with a needle-in-a-haystack harness.
- **Order the important parts:** put key constraints near the start or end. Placing the query both before and after the documents gave near-perfect synthetic key-value retrieval but barely changed multi-document QA.
- **Distractors add to the length problem:** near-duplicate or outdated passages compete with the right one. Prune before you reorder.
- **Tool schemas are a hidden tax:** the 40 tools above take 24,000 tokens before any work, and overlapping tools also confuse selection.
- **One big tool result can overflow:** only one more 12k result fits here. Truncate, paginate or summarize at the tool boundary.
- **Forgetting output tokens:** reserve room for the answer and for reasoning tokens, or generation is cut off.
- **Cost grows with history:** 50 turns of 2,000 tokens process 2.55M input tokens in total; compacting every 10 turns to a 4,000-token pinned summary cuts that to 750,000 (71% saved). Prompt caching lowers price and latency, not rot.
- **Compaction is lossy:** summaries can drop constraints and exact values. Pin them outside the summarized history.
- **Attention budget is a metaphor:** there is no single token count where quality breaks. Measure the degradation curve.

**See:** [Context Window Management and Compaction](harness_loops.md#context-window-management-and-compaction) · [Attention Sinks and Sliding Window](../03_transformers/attention.md#attention-sinks-and-sliding-window) · **Learn more:** [Lost in the Middle (arXiv:2307.03172)](https://arxiv.org/abs/2307.03172) · [RULER (arXiv:2404.06654)](https://arxiv.org/abs/2404.06654) · [LongBench (arXiv:2308.14508)](https://arxiv.org/abs/2308.14508) · [Needle in a Haystack](https://github.com/gkamradt/needle-in-a-haystack)

---

### Semantic Layers and Governed Enterprise Metrics

**What:** A semantic layer defines entities, joins, dimensions and metrics once, in version-controlled code. An agent asks for a named metric and period; the layer writes the SQL. A schema shows structure, while the layer records what the business means.

**Why/When:** Analytics agents and text-to-SQL over warehouses with many tables and contested terms such as "active customer" or "revenue".

**Key eq:** A metric is an aggregate over filtered entities. Joining order $o$ to $n_o$ child rows before summing repeats its amount $x_o$:

$$
m(g) = \mathrm{agg}\lbrace x : \mathrm{filter}(x), \mathrm{dim}(x) = g \rbrace, \qquad \mathrm{SUM}_{\mathrm{after\ join}} = \sum_o n_o x_o
$$

**Example:**

```python
import sqlite3
q = sqlite3.connect(":memory:").execute
q("CREATE TABLE orders(id INT, amount INT)"); q("CREATE TABLE items(order_id INT)")
q("INSERT INTO orders VALUES (1,100),(2,50)")
q("INSERT INTO items VALUES (1),(1),(1),(2)")
print(q("SELECT SUM(amount) FROM orders").fetchone()[0])  # 150
join = "FROM orders o JOIN items i ON i.order_id = o.id"
print(q("SELECT SUM(o.amount) " + join).fetchone()[0])  # 350
print(q("SELECT SUM(amount) FROM orders WHERE id IN (SELECT order_id FROM items)").fetchone()[0])  # 150
```

**Gotchas & Edge Cases:**

- **Join fan-out runs cleanly:** the SQL returns 350 instead of 150 with no warning. Aggregate before joining, or let the layer own join paths.
- **A document is advice, a tool is a contract:** definitions pasted into the prompt can be ignored. Expose metrics as tools and mark any raw-SQL fallback as ungoverned.
- **Coverage is limited:** unanticipated questions fall outside the modelled metrics. Return an error listing valid metrics and dimensions so the agent can re-plan.
- **Non-additive metrics:** distinct counts and ratios need not sum across groups. A "regions sum to total" test holds only when each entity has exactly one region.
- **Calendar ambiguity:** fiscal vs calendar quarter, time zone and inclusive end dates each change the number. Encode them in the metric.
- **NULL drops rows:** an open-ended subscription has no end date, so `end_date >= x` excludes it. Handle NULL explicitly.
- **Generated SQL still needs access control:** enforce row-level policy in the engine and parameterize tool arguments.
- **Trust can reduce checking:** in one study HG cites, a semantic layer helped early-stopping agents, while careful agents stopped inspecting data and fell from 68% to 31% on affected runs (as of 2026-12).
- **Small documents already help:** HG cites a roughly 2,200-token definition file adding 17–23 points to three frontier models on retail questions (as of 2026-12).
- **Structured context beats bare schema in one study:** GPT-4 answered 16.7% of insurance questions over SQL and 54.2% over a knowledge graph of the same data (HG, a 2023 result).
- **Products differ:** dbt's Semantic Layer, LookML and Cube model these ideas differently (as of 2026-12). Test that two consumers get the same number.

**See:** [Tool Integration, Schemas, and Error Recovery](harness_loops.md#tool-integration-schemas-and-error-recovery) · [Model Context Protocol Architecture and Primitives](protocols.md#model-context-protocol-architecture-and-primitives) · **Learn more:** [Semantic Layer](https://en.wikipedia.org/wiki/Semantic_layer) · [KG vs SQL for LLM QA (arXiv:2311.07509)](https://arxiv.org/abs/2311.07509)

---

### Ontologies, Knowledge Graphs, and Shared World Models

**What:** An ontology is a shared, formal vocabulary of the kinds of things in a domain and how they relate; a knowledge graph states facts in it. A fleet of agents referring to the same concept IDs and versions can detect disagreement instead of hiding it.

**Why/When:** Identity across systems (billing "customer" equals insurance "policy holder"), checking generated queries, and keeping many agents consistent.

**Key eq:** Facts are triples $(h, r, t)$. A validation rule checks each use of property $r$ against its declared types:

$$
\mathrm{valid}(h, r, t) \iff \mathrm{type}(h) \in \mathrm{dom}(r) \land \mathrm{type}(t) \in \mathrm{range}(r)
$$

**Example:**

```python
schema = {"soldByAgent": ("Policy", "Agent")}      # property -> (domain, range)
types = {"p1": "Policy", "c7": "Claim", "amy": "Agent"}
def check(s, p, o):
    if p not in schema: return "unknown property"
    pairs = zip((s, o), schema[p])
    return "; ".join(f"{x} is not a {t}" for x, t in pairs if types.get(x) != t) or "ok"
print(check("p1", "soldByAgent", "amy"))  # ok
print(check("c7", "soldByAgent", "amy"))  # c7 is not a Policy
print(check("p1", "agentOf", "amy"))  # unknown property
```

**Gotchas & Edge Cases:**

- **OWL domain is inference, not validation:** a reasoner concludes that the subject is a Policy rather than rejecting it. Use SHACL or explicit query checks to reject.
- **Open world:** a missing fact means unknown in RDF and OWL, not false. SQL habits give wrong answers here.
- **Different IRIs may be the same thing:** OWL assumes no unique names, and a mistaken `sameAs` merges two entities' facts everywhere.
- **Subclasses:** the toy check compares exact types and would reject a `LifePolicy`. Follow the class hierarchy.
- **Forced agreement:** if two teams mean different things, create two named concepts and ask which is meant.
- **LLM drafts are drafts:** HG cites agent-built ontologies trailing expert references by 13.0 points on AutoOntologyBench (as of 2026-12). Have owners review, and turn competency questions into tests.
- **Hallucinated mappings:** LLM alignment can invent or miss correspondences. Approve any mapping that changes a metric or safety rule.
- **Meaning changes need versions:** a new filter or unit is a major version. Messages between agents should carry concept ID and version.
- **Three kinds of drift:** definitions copied into prompts, data that no longer fits them, and user terms that resolve to nothing. Monitor each.
- **Refusal beats a wrong number:** return "cannot answer" after bounded repair attempts instead of running an invalid query.
- **Over-modelling stalls:** start with a glossary for the contested terms, reuse industry ontologies, and add axioms only when a check needs them.

**See:** [GraphRAG and Structured Knowledge Retrieval](agentic_rag.md#graphrag-and-structured-knowledge-retrieval) · [Multi-Turn and Multi-Agent Shared Memory](memory.md#multi-turn-and-multi-agent-shared-memory) · **Learn more:** [Knowledge Graph](https://en.wikipedia.org/wiki/Knowledge_graph) · [SHACL (Wikipedia)](https://en.wikipedia.org/wiki/SHACL) · [OWL 2 (Wikipedia)](https://en.wikipedia.org/wiki/Web_Ontology_Language)

---

### Context Quality Governance and Anti-Patterns

**What:** Governance records where each input came from, whether the user may see it, and whether its definition was current. Quality is measured on the assembled context itself, not only on the final answer, and definitions are tested like code.

**Why/When:** Regulated or business-critical agents, release checks for retrieval or definition changes, and root-causing wrong answers.

**Key eq:** Assembled set $C$, reviewer-labelled required set $R$:

$$
\mathrm{CP} = \frac{\lvert C \cap R \rvert}{\lvert C \rvert}, \qquad \mathrm{CR} = \frac{\lvert C \cap R \rvert}{\lvert R \rvert}
$$

**Example:**

```python
R = {"def:active@2", "schema:orders", "schema:subs"}
ranked = ["def:active@1", "doc:wiki", "schema:hr", "doc:old", "def:active@2"]   # stale @1 at rank 1
C = set(ranked)
print("exact CP/CR:", round(len(C & R) / len(C), 3), round(len(C & R) / len(R), 3))  # exact CP/CR: 0.2 0.333
print("missing:", sorted(R - C))                               # missing: ['schema:orders', 'schema:subs']
def ap(seq, rel):
    hits = [i + 1 for i, x in enumerate(seq) if x in rel]
    return round(sum((k + 1) / r for k, r in enumerate(hits)) / len(rel), 3)
top = ["def:active@2", "doc:wiki", "schema:orders", "doc:old", "schema:hr"]
buried = ["doc:wiki", "doc:old", "schema:hr", "def:active@2", "schema:orders"]
print("AP top vs buried:", ap(top, R), ap(buried, R))          # AP top vs buried: 0.556 0.217
```

**Gotchas & Edge Cases:**

- **Same name, different metric:** these are plain set ratios. RAGAs context precision is rank-weighted, so do not compare the numbers.
- **Sets ignore order, size and version:** a required item buried mid-window still counts. Put versions in item IDs and check position and tokens separately.
- **Empty sets divide by zero:** define the score for requests that need no context, and apply the same care to relative-error tests with expected value 0.
- **Dumping the full schema:** hundreds of columns crowd out the few that matter. Resolve concepts first, then retrieve tables.
- **Copying definitions into each prompt:** copies drift apart. Reference one registry by ID and version.
- **Asking the model to ignore restricted data:** it is already in the window. Filter by policy before packing.
- **Trusting the layer or ontology blindly:** test behaviour too, such as whether the agent still inspects data before answering.
- **No owner:** unowned definitions decay until agents bypass them. Assign an owner and review unresolved terms.
- **Golden tests go stale:** signed-off values change with data restatements. Pin a data snapshot.
- **Averages hide harm:** a context change can help one agent configuration and hurt another. Slice results by agent and query type.
- **Beyond accuracy:** also track definition coverage of requests, conflicts between agents' versions, and how long superseded definitions stay in use.
- **Audit logs are sensitive:** provenance can contain the restricted content itself. Apply the same access and retention rules.

**See:** [RAG Evaluation and Faithfulness Metrics](../09_evaluation/gen_retrieval_metrics.md#rag-evaluation-and-faithfulness-metrics) · [Evaluation Pitfalls and Goodhart Failure Modes](../09_evaluation/eval_design.md#evaluation-pitfalls-and-goodhart-failure-modes) · [Agent Gateways, Guardrails, and Supply-Chain Risks](patterns_security.md#agent-gateways-guardrails-and-supply-chain-risks) · **Learn more:** [Effective Context Engineering (Anthropic)](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents) · [Semantic Layer](https://en.wikipedia.org/wiki/Semantic_layer)
