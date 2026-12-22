# Agentic AI, RAG, Protocols & Production Systems (`10_agentic_ai/`)

> Scope: RAG & Agentic RAG, memory & context engineering, harnesses/loops/graphs, MCP/A2A/Skills protocols, multi-agent coordination, security, environments/benchmarks, durable AgentOps, and agentic UI. · **Prereqs:** [00_math/README.md](../00_math/README.md) · [04_llm_training/README.md](../04_llm_training/README.md) · [07_rl_for_llms/README.md](../07_rl_for_llms/README.md) · [08_reasoning/README.md](../08_reasoning/README.md) · [09_evaluation/README.md](../09_evaluation/README.md) · **Style Guide:** [STYLE.md](../STYLE.md) · **Source:** HG Part V + agentic engineering literature

## How These Topics Connect

```mermaid
flowchart LR
    RAG["rag.md / agentic_rag.md<br/>Chunk, Hybrid, GraphRAG"]
    MEM["memory.md<br/>Episodic, Semantic, Consolidation"]
    CTX["context_engineering.md<br/>Assembly, Semantic Layers"]
    HL["harness_loops.md<br/>Tools, Compaction, Loops"]
    GR["graph_orchestration.md<br/>State, Reducers, Fan-Out"]
    PR["protocols.md<br/>MCP, Skills, A2A"]
    MA["multi_agent.md<br/>Topologies, Handoffs, Tax"]
    SEC["patterns_security.md<br/>Injection, Least Privilege"]
    ENV["environments_benchmarks.md<br/>OpenEnv, Suites, Legal"]
    OPS["production_agentops.md<br/>Durable, Chaos, FinOps"]
    UI["agentic_ui.md<br/>Streaming, GenUI, HITL"]

    RAG -->|"Retrieved docs"| CTX
    MEM -->|"Recalled state"| CTX
    CTX -->|"Assembled window"| HL
    HL -->|"Wrapped nodes"| GR
    PR -->|"Tools & discovery"| HL
    PR -->|"Agent-to-agent"| MA
    GR -->|"Orchestrated teams"| MA
    SEC -->|"Boundaries & approvals"| HL
    ENV -->|"Eval harnesses"| OPS
    GR -->|"Checkpointed runs"| OPS
    OPS -->|"Live events"| UI
```

## Module Index & Locked Anchors

### [rag.md](rag.md)
[Core RAG Architecture and Failure Points](rag.md#core-rag-architecture-and-failure-points) · [Chunking Strategies and Document Parsing](rag.md#chunking-strategies-and-document-parsing) · [Dense, Sparse, and Hybrid Retrieval](rag.md#dense-sparse-and-hybrid-retrieval) · [Cross-Encoder Reranking and Query Rewriting](rag.md#cross-encoder-reranking-and-query-rewriting) · [Efficient RAG Decoding and RAG vs Fine-Tuning](rag.md#efficient-rag-decoding-and-rag-vs-fine-tuning)

### [agentic_rag.md](agentic_rag.md)
[Agentic RAG vs Static Retrieval Pipelines](agentic_rag.md#agentic-rag-vs-static-retrieval-pipelines) · [Iterative Multi-Hop Retrieval and Decomposition](agentic_rag.md#iterative-multi-hop-retrieval-and-decomposition) · [Self-RAG, CRAG, and Corrective Verification](agentic_rag.md#self-rag-crag-and-corrective-verification) · [GraphRAG and Structured Knowledge Retrieval](agentic_rag.md#graphrag-and-structured-knowledge-retrieval)

### [memory.md](memory.md)
[Taxonomy of Agentic Memory](memory.md#taxonomy-of-agentic-memory) · [Memory Storage Architectures and Indexing](memory.md#memory-storage-architectures-and-indexing) · [Memory Operations and Consolidation](memory.md#memory-operations-and-consolidation) · [Multi-Turn and Multi-Agent Shared Memory](memory.md#multi-turn-and-multi-agent-shared-memory) · [Proactive Memory, RL-Trained Memory, and Evaluation](memory.md#proactive-memory-rl-trained-memory-and-evaluation)

### [context_engineering.md](context_engineering.md)
[Context Assembly as an Engineered Pipeline](context_engineering.md#context-assembly-as-an-engineered-pipeline) · [Context Rot, Lost-in-the-Middle, and Token Budgets](context_engineering.md#context-rot-lost-in-the-middle-and-token-budgets) · [Semantic Layers and Governed Enterprise Metrics](context_engineering.md#semantic-layers-and-governed-enterprise-metrics) · [Ontologies, Knowledge Graphs, and Shared World Models](context_engineering.md#ontologies-knowledge-graphs-and-shared-world-models) · [Context Quality Governance and Anti-Patterns](context_engineering.md#context-quality-governance-and-anti-patterns)

### [harness_loops.md](harness_loops.md)
[Agent Harness Architecture and Minimalism](harness_loops.md#agent-harness-architecture-and-minimalism) · [Context Window Management and Compaction](harness_loops.md#context-window-management-and-compaction) · [Tool Integration, Schemas, and Error Recovery](harness_loops.md#tool-integration-schemas-and-error-recovery) · [Production Agent Loops and Verification Engineering](harness_loops.md#production-agent-loops-and-verification-engineering) · [Termination Engineering, Escalation, and Loop Economics](harness_loops.md#termination-engineering-escalation-and-loop-economics)

### [graph_orchestration.md](graph_orchestration.md)
[Graph Primitives and Execution Semantics](graph_orchestration.md#graph-primitives-and-execution-semantics) · [Core Graph Topologies and Fan-Out Fan-In](graph_orchestration.md#core-graph-topologies-and-fan-out-fan-in) · [Graph State Management, Reducers, and Checkpointing](graph_orchestration.md#graph-state-management-reducers-and-checkpointing) · [Graph Engineering vs Loop Engineering](graph_orchestration.md#graph-engineering-vs-loop-engineering) · [Graph Failure Modes and Anti-Patterns](graph_orchestration.md#graph-failure-modes-and-anti-patterns)

### [protocols.md](protocols.md)
[Model Context Protocol Architecture and Primitives](protocols.md#model-context-protocol-architecture-and-primitives) · [MCP Tool Discovery, Transports, and Security](protocols.md#mcp-tool-discovery-transports-and-security) · [Agent Skills Architecture and Lifecycle](protocols.md#agent-skills-architecture-and-lifecycle) · [Agent-to-Agent Protocol and Discovery](protocols.md#agent-to-agent-protocol-and-discovery) · [MCP vs A2A Composition and Interoperability](protocols.md#mcp-vs-a2a-composition-and-interoperability)

### [multi_agent.md](multi_agent.md)
[Multi-Agent Architectures and Topologies](multi_agent.md#multi-agent-architectures-and-topologies) · [Role Specialization and Context Isolation](multi_agent.md#role-specialization-and-context-isolation) · [Coordination Mechanisms and Handoff Protocols](multi_agent.md#coordination-mechanisms-and-handoff-protocols) · [Multi-Agent Failure Modes and Coordination Tax](multi_agent.md#multi-agent-failure-modes-and-coordination-tax) · [Multi-Agent RL and Process-Centric Teams](multi_agent.md#multi-agent-rl-and-process-centric-teams)

### [patterns_security.md](patterns_security.md)
[Deterministic Workflows vs Autonomous Agent Patterns](patterns_security.md#deterministic-workflows-vs-autonomous-agent-patterns) · [Prompt Injection and Indirect Data-Instruction Mixing](patterns_security.md#prompt-injection-and-indirect-data-instruction-mixing) · [Least-Privilege Tool Sandboxing and Human Approvals](patterns_security.md#least-privilege-tool-sandboxing-and-human-approvals) · [Agent Gateways, Guardrails, and Supply-Chain Risks](patterns_security.md#agent-gateways-guardrails-and-supply-chain-risks) · [Adversarial Red Teaming for Tool-Using Agents](patterns_security.md#adversarial-red-teaming-for-tool-using-agents)

### [environments_benchmarks.md](environments_benchmarks.md)
[Agentic Environment Design and OpenEnv Interfaces](environments_benchmarks.md#agentic-environment-design-and-openenv-interfaces) · [Coding, Web, OS, and Tool-Use Benchmarks](environments_benchmarks.md#coding-web-os-and-tool-use-benchmarks) · [Evaluation Harnesses and Contamination Controls](environments_benchmarks.md#evaluation-harnesses-and-contamination-controls) · [Agent Framework Landscape and Tradeoffs](environments_benchmarks.md#agent-framework-landscape-and-tradeoffs) · [Legal, Compliance, and Audit Trails for Agents](environments_benchmarks.md#legal-compliance-and-audit-trails-for-agents)

### [production_agentops.md](production_agentops.md)
[Failure Models of Long-Running Agents](production_agentops.md#failure-models-of-long-running-agents) · [Durable Execution and Replay-Safe Checkpointing](production_agentops.md#durable-execution-and-replay-safe-checkpointing) · [Chaos Engineering and Fault Injection for Agents](production_agentops.md#chaos-engineering-and-fault-injection-for-agents) · [Release Engineering for Coupled Agent Changes](production_agentops.md#release-engineering-for-coupled-agent-changes) · [Agent FinOps, Caching, SLOs, and Observability](production_agentops.md#agent-finops-caching-slos-and-observability)

### [agentic_ui.md](agentic_ui.md)
[Agentic UI Paradigms Beyond Chat](agentic_ui.md#agentic-ui-paradigms-beyond-chat) · [Streaming Protocols and Real-Time Execution State](agentic_ui.md#streaming-protocols-and-real-time-execution-state) · [Generative UI and Structured Component Rendering](agentic_ui.md#generative-ui-and-structured-component-rendering) · [Human-in-the-Loop Approvals, Trust, and Accessibility](agentic_ui.md#human-in-the-loop-approvals-trust-and-accessibility)

---

## Cross-Cutting Agentic AI Gotchas

- **Naive RAG fails at retrieval before generation:** Poor PDF parsing, mid-table chunk splits, and dense-only search missing exact IDs or error codes poison every downstream answer — combine hybrid BM25 + dense RRF with cross-encoder reranking first.
- **More context does not mean better recall:** Long windows suffer context rot, lost-in-the-middle attention drops, and quadratic/prefill cost; compact stale tool outputs, isolate sub-tasks, and budget tokens explicitly.
- **Prompt instructions are never a security boundary:** Indirect prompt injection inside retrieved pages, emails, or tool results rides the same token stream as system instructions — enforce least-privilege sandboxing, egress controls, and human approval outside the LLM.
- **Reach for workflows before autonomous agents:** Deterministic chains, routers, and evaluators are cheaper, faster, and easier to debug; add open-ended loops only when step count or branching cannot be known up front.
- **Loops without verification and stop budgets burn money:** Always pair retries with external checks, cycle detection on `(tool, args, state_hash)`, step/token/wall-clock caps, and escalation paths for uncertain states.
- **Parallel graph branches clobber shared state:** Hand-rolled merges drop updates without error, while LangGraph raises `InvalidUpdateError`; declare explicit append/merge reducers and persist checkpoints per superstep either way.
- **MCP vs A2A solves different axes:** MCP connects an agent to **tools, resources, and prompts** (vertical); A2A coordinates **opaque peer agents** across frameworks and trust boundaries (horizontal) — compose them rather than overloading one.
- **Multi-agent teams pay a coordination tax:** Extra agents multiply token cost, handoff loss, and correlated errors (telephone-game drift); split roles only when context isolation, parallelism, or distinct permissions justify it.
- **Replaying non-idempotent tool calls duplicates side effects:** Durable execution recovery must wrap external mutations behind idempotency keys and replay saved tool outputs instead of re-invoking live APIs on crash retry.

**Learn more:** [RAG (arXiv:2005.11401)](https://arxiv.org/abs/2005.11401) · [Building Effective AI Agents (Anthropic)](https://www.anthropic.com/research/building-effective-agents) · [Effective Context Engineering (Anthropic)](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents) · [Model Context Protocol](https://modelcontextprotocol.io/docs/getting-started/intro) · [A2A Protocol](https://a2a-protocol.org/latest/) · [OWASP Top 10 for Agentic Apps 2026](https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/) · [Temporal Workflow Execution](https://docs.temporal.io/workflow-execution)
