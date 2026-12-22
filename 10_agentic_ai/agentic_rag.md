# Agentic RAG
> Scope: retrieval as a controlled loop, multi-hop decomposition, self-reflective and corrective retrieval, graph-structured retrieval · **Related:** [rag.md](rag.md) · [memory.md](memory.md) · [harness_loops.md](harness_loops.md) · **Source:** HG Ch. 18.7 + retrieval-agent literature

### Agentic RAG vs Static Retrieval Pipelines

**What:** A static pipeline retrieves once, then generates. Agentic RAG lets the model or a controller decide whether to retrieve, which source to query, what to ask next and when to stop, based on what came back so far.

**Why/When:** Multi-hop questions, several backends (documents, SQL, web, code) and research assistants. Simple lookups stay cheaper and more predictable with static RAG.

**Key eq:** A sequential decision process with state $s_t$ (question plus evidence), action $a_t$ and step budget $T_{\max}$:

$$
a_t \sim \pi(\cdot \mid s_t), \quad a_t \in \lbrace \mathrm{retrieve}(q_t, \mathrm{source}), \mathrm{answer}, \mathrm{abstain} \rbrace, \quad s_{t+1} = s_t \cup D_t, \quad t \le T_{\max}
$$

**Example:**

```python
index = {"refund window": "30 days.", "refund exceptions": "Sale items are final."}
def run(plan, need, max_steps=4):
    seen, ctx = set(), []
    for step, q in enumerate(plan[:max_steps], 1):
        if q in seen: return "stop: repeated query", step, len(ctx)
        seen.add(q); ctx += [index[q]] if q in index else []
        if len(ctx) >= need: return "answer", step, len(ctx)
    return "abstain", len(plan[:max_steps]), len(ctx)
print(run(["refund window"], need=1))  # ('answer', 1, 1)
print(run(["refund window", "refund exceptions"], need=2))  # ('answer', 2, 2)
print(run(["refunds", "refunds"], need=1))  # ('stop: repeated query', 2, 0)
```

**Gotchas & Edge Cases:**

- **Retrying the same query:** a loop that returns to retrieval without rewriting fetches the same documents. HG's minimal LangGraph listing does this by design. Feed the gap back into the next query and detect repeats.
- **No stop budget:** an unsure sufficiency judge loops until money runs out. Cap steps, tokens and wall-clock, and define what happens at the cap.
- **Answering at the cap:** "generate with what we have" turns missing evidence into a confident answer. Allow abstention and say what was not found.
- **Self-graded sufficiency:** the model that wants to finish also judges whether it can. Validate the judge against labelled cases.
- **Routing errors are silent:** asking the document index for yesterday's news returns plausible old text. Log every route and add fallbacks.
- **Latency and cost multiply:** each round adds a search and at least one model call. Route easy queries to no retrieval or one step, as Adaptive-RAG does with a complexity classifier.
- **Router labels age:** a classifier trained on old traffic misroutes new query types. Monitor the route mix and relabel.
- **Retrieved text can steer the agent:** injected instructions may choose the next query or tool call. Give SQL, web and code tools least privilege.
- **Context piles up:** every round appends passages, many duplicated. Deduplicate by chunk ID and drop what did not help.
- **Prompted is not trained:** Search-R1 learns when and what to search with RL. HG quotes average exact match 0.431 (from base; 0.385 from instruct) against 0.304 for single-retrieval RAG (instruct) on seven QA benchmarks with Qwen2.5-7B (2025 paper), a setup-specific result.

**See:** [Termination Engineering, Escalation, and Loop Economics](harness_loops.md#termination-engineering-escalation-and-loop-economics) · [Least-Privilege Tool Sandboxing and Human Approvals](patterns_security.md#least-privilege-tool-sandboxing-and-human-approvals) · [Environment Output Masking in Agentic RL](../07_rl_for_llms/agentic_rl.md#environment-output-masking-in-agentic-rl) · **Learn more:** [Adaptive-RAG (arXiv:2403.14403)](https://arxiv.org/abs/2403.14403) · [Search-R1 (arXiv:2503.09516)](https://arxiv.org/abs/2503.09516)

---

### Iterative Multi-Hop Retrieval and Decomposition

**What:** Some answers need a chain of facts where the next query depends on the last result. Decomposition splits the question into sub-questions; interleaved methods such as IRCoT alternate one reasoning sentence with one retrieval.

**Why/When:** Bridge and comparison questions, root-cause analysis and literature research, where no single passage matches the whole question.

**Key eq:** Query $q_t$ built from the evidence so far. If hop $t$ succeeds with probability $r_t$, independently, the whole chain succeeds with:

$$
q_t = g(q, D_1, \dots, D_{t-1}), \qquad D_t = \mathrm{Retrieve}(q_t), \qquad P_{\mathrm{chain}} = \prod_{t=1}^{H} r_t
$$

**Example:**

```python
import re
docs = {"d1": "Llama models were released by Meta", "d2": "Meta was founded by Mark Zuckerberg",
        "d3": "Mark Zuckerberg was born in White Plains", "d4": "The founder of the Acme company was born in Oslo"}
def top(q):                                   # toy lexical retriever
    words = lambda s: set(re.findall(r"\w+", s.lower()))
    return max(docs, key=lambda d: len(words(q) & words(docs[d])))
print(top("where was the founder of the company that released Llama born"))  # d4
hops = ["released Llama models", "who founded Meta", "Mark Zuckerberg born"]
print([top(q) for q in hops])  # ['d1', 'd2', 'd3']
print(round(0.9 ** 3, 3))  # 0.729
```

**Gotchas & Edge Cases:**

- **One-shot search picks the look-alike:** the full question shares the most words with the unrelated Acme passage. Retrieve per hop, using entities found in earlier hops.
- **Errors compound:** three hops at 90% each give about 73%. Verify the bridge entity before building on it.
- **Independence is optimistic:** a wrong first entity makes every later hop retrieve confidently about the wrong thing. Keep alternatives when the evidence is ambiguous.
- **Parallel fan-out needs independent parts:** comparisons can run side by side; bridge chains must run in order.
- **Bad decompositions:** dropped constraints (year, region) yield sub-answers to a different question. Carry the constraints into every sub-query.
- **Right answer, wrong chain:** the model may answer from memory and ignore the retrieved hops. Require a citation per hop.
- **Entity ambiguity:** two people share a name and the chain silently switches. Carry disambiguating attributes or IDs.
- **Uncertainty triggers are imperfect:** FLARE retrieves when the upcoming sentence has low-confidence tokens, so a confidently wrong token never triggers a search.
- **Iteration costs a model call per step:** HippoRAG reports single-step graph retrieval as comparable to or better than IRCoT while 10–30x cheaper and 6–13x faster (2024 paper).
- **Gains are reported per setup:** IRCoT improves retrieval by up to 21 points and QA by up to 15 with GPT-3 on four datasets (2022 paper, GPT-3). "Up to" is the best case, not the average.

**See:** [GraphRAG and Structured Knowledge Retrieval](#graphrag-and-structured-knowledge-retrieval) · [Iterative Self-Refinement and Verifier Loops](../08_reasoning/test_time_scaling.md#iterative-self-refinement-and-verifier-loops) · **Learn more:** [IRCoT (arXiv:2212.10509)](https://arxiv.org/abs/2212.10509) · [FLARE (arXiv:2305.06983)](https://arxiv.org/abs/2305.06983)

---

### Self-RAG, CRAG, and Corrective Verification

**What:** Both check retrieval instead of trusting it. Self-RAG trains a model to emit reflection tokens that decide on retrieval and grade relevance, support and usefulness. CRAG adds a separate evaluator that keeps, supplements or replaces retrieved documents.

**Why/When:** Unreliable or incomplete corpora, citation-sensitive answers, and as the pattern behind grade-then-retry nodes in agent graphs.

**Key eq:** CRAG action from per-document scores $s_i$ with thresholds $\tau_{\mathrm{lo}} \lt \tau_{\mathrm{hi}}$:

```math
\mathrm{action} = \begin{cases} \mathrm{Correct} & \max_i s_i \gt \tau_{\mathrm{hi}} \\ \mathrm{Incorrect} & \max_i s_i \lt \tau_{\mathrm{lo}} \\ \mathrm{Ambiguous} & \text{otherwise} \end{cases}
```

**Example:**

```python
def crag(scores, upper=0.5, lower=-0.9):
    if max(scores) > upper: return "correct"      # refine retrieved docs
    if max(scores) < lower: return "incorrect"    # discard, search the web
    return "ambiguous"                            # refined docs + web
print(crag([0.8, -0.95]))  # correct
print(crag([-0.95, -0.99]))  # incorrect
print(crag([0.1, -0.95]))  # ambiguous
print(crag([0.8, -0.95], upper=0.95))  # ambiguous
```

**Gotchas & Edge Cases:**

- **Thresholds are dataset-specific:** the CRAG paper sets them empirically, for example (0.59, -0.99) for PopQA and (0.95, -0.91) for Biography. The same scores then lead to different actions.
- **One good hit hides the junk:** a single score above the upper threshold means Correct. Still filter the other documents before generation.
- **Empty retrieval crashes the rule:** `max([])` raises. Route an empty result to Incorrect or abstain explicitly.
- **The evaluator is a model too:** CRAG's fine-tuned T5-large can be wrong outside its training domain. Audit a sample of each action.
- **Web fallback changes the trust boundary:** it can leak private query text and import injected or low-quality pages. Gate it by policy.
- **Self-RAG is a training method:** prompting a model to "reflect" is not Self-RAG. The paper trains a critic on GPT-4-labelled data, inserts its tokens into the training corpus offline, then trains the generator.
- **Supported is not true:** a sentence can follow from a passage that is outdated or wrong. Check source quality separately.
- **Relevant input does not ensure a correct answer:** CRAG grades documents, not the final output. Add an answer-level check.
- **Reflection adds cost:** segment-wise grading over several passages multiplies generation work. Self-RAG can lower retrieval frequency with a threshold on the retrieve token.
- **Retry loops need an exit:** "regrade until good" never ends when the corpus lacks the answer. Bound retries, then abstain.

**See:** [Production Agent Loops and Verification Engineering](harness_loops.md#production-agent-loops-and-verification-engineering) · [RAG Evaluation and Faithfulness Metrics](../09_evaluation/gen_retrieval_metrics.md#rag-evaluation-and-faithfulness-metrics) · **Learn more:** [Self-RAG (arXiv:2310.11511)](https://arxiv.org/abs/2310.11511) · [CRAG (arXiv:2401.15884)](https://arxiv.org/abs/2401.15884)

---

### GraphRAG and Structured Knowledge Retrieval

**What:** Graph retrieval indexes entities and relations, then follows edges to reach facts that share no words with the query. Microsoft's GraphRAG also pre-summarizes entity communities, so questions about a whole corpus can be answered from summaries.

**Why/When:** Corpus-wide sensemaking ("what are the main themes?"), multi-hop questions over linked entities, and domains that already have a knowledge graph.

**Key eq:** $k$-hop expansion from seed entities, or Personalized PageRank with restart probability $\alpha$, seed distribution $e$ and column-normalized adjacency $P$:

$$
G_q = \bigcup_{v \in \mathrm{seeds}(q)} \mathcal{N}_k(v, G), \qquad r = \alpha e + (1 - \alpha) P r
$$

**Example:**

```python
import numpy as np
A = np.zeros((5, 5))                     # path 0 drug - 1 protein - 2 disease; 3 - 4 unrelated
for i, j in [(0, 1), (1, 2), (3, 4)]:
    A[i, j] = A[j, i] = 1
P = A / A.sum(axis=0)
e = np.array([1.0, 0, 0, 0, 0])          # the query mentions only the drug
r = e.copy()
for _ in range(100):
    r = 0.5 * e + 0.5 * P @ r
print(np.round(r, 3).tolist())  # [0.583, 0.333, 0.083, 0.0, 0.0]
```

**Gotchas & Edge Cases:**

- **Indexing is expensive:** LLM extraction runs over every chunk plus community summaries. The paper reports 281 minutes for a dataset of about 1M tokens with GPT-4-turbo (2024 paper, setup-specific).
- **Chunk size changes the graph:** the paper finds almost twice as many entity references with 600-token chunks as with 2400. Missed entities cannot be traversed later.
- **Entity resolution decides quality:** "IBM" and "International Business Machines" as two nodes break paths, while merging two people with one name invents them.
- **Extracted edges can be hallucinated:** keep the source span on every edge and cite text, not the graph alone.
- **Global is not local:** map-reduce over summaries suits corpus-wide questions. For local ones HG uses vector search, and Microsoft's library also offers an entity-centred local search (as of 2026-12).
- **Community level trades detail for cost:** the paper reports root-level summaries using about 38–43x (over 97%) fewer context tokens than map-reduce over source text, with some loss of detail (2024 paper).
- **Not better on every axis:** the paper's vector baseline wins on directness. Compare on your query mix.
- **Isolated nodes divide by zero:** a node without edges makes its column of $P$ NaN. Add self-loops or send that mass back to the seeds.
- **Expansion explodes at hubs:** one popular entity pulls in half the graph. Cap degree and hops, or rank with PageRank.
- **Updates ripple:** new documents change communities and stale summaries. Plan incremental re-summarization.
- **Summaries can cross permissions:** a community summary may mix restricted and public sources. Partition by access level or filter before summarizing.

**See:** [Ontologies, Knowledge Graphs, and Shared World Models](context_engineering.md#ontologies-knowledge-graphs-and-shared-world-models) · [Memory Storage Architectures and Indexing](memory.md#memory-storage-architectures-and-indexing) · **Learn more:** [GraphRAG (arXiv:2404.16130)](https://arxiv.org/abs/2404.16130) · [HippoRAG (arXiv:2405.14831)](https://arxiv.org/abs/2405.14831)
