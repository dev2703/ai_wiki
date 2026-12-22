# Agent Protocols
> Scope: MCP primitives, discovery, transports and security, Agent Skills, A2A discovery and tasks, and how the three compose (as of 2026-12) · **Related:** [harness_loops.md](harness_loops.md) · [multi_agent.md](multi_agent.md) · [patterns_security.md](patterns_security.md) · **Source:** HG Ch. 26–28 + protocol specifications

### Model Context Protocol Architecture and Primitives

**What:** MCP is an open JSON-RPC 2.0 protocol between an AI application (the host) and servers that expose capabilities. The host runs one client per server. Servers offer tools (model-controlled actions), resources (application-selected context) and prompts (user-invoked templates).

**Why/When:** Connects coding agents, desktop assistants and enterprise bots to databases, repositories and SaaS APIs. Revision `2026-07-28` (as of 2026-12) is stateless: each request carries its own protocol version and client capabilities.

**Key eq:** Adapters needed to connect $N$ applications to $M$ tool providers:

$$
C_{\mathrm{bespoke}} = N M, \qquad C_{\mathrm{MCP}} = N + M, \qquad (N, M) = (20, 50):\ 1000 \to 70
$$

**Example:**

```text
→ {"jsonrpc":"2.0","id":7,"method":"tools/call","params":{
     "name":"get_weather","arguments":{"location":"Oslo"},
     "_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28",
       "io.modelcontextprotocol/clientCapabilities":{}}}}
← {"jsonrpc":"2.0","id":7,"result":{"resultType":"complete",
     "content":[{"type":"text","text":"4 C, rain"}],"isError":false}}
```

**Gotchas & Edge Cases:**

- **Handshake-era tutorials:** revisions `2024-11-05` to `2025-11-25` open with `initialize`, and Streamable HTTP (`2025-03-26` to `2025-11-25`) may use `Mcp-Session-Id`. `2026-07-28` removes both, so a client serving old and new servers needs an explicit fallback.
- **A connection is not a conversation:** one `stdio` process may carry unrelated requests. Never infer user, task or capabilities from earlier messages; pass state as explicit server-issued handles.
- **Discovery is optional for clients:** every server must implement `server/discover`, but a client may call a method directly and handle `UnsupportedProtocolVersion` (`-32022`).
- **Not every result is final:** `resultType: "input_required"` asks the client to gather input and retry with `inputResponses`. Treat a missing `resultType` from an older server as `"complete"`.
- **Deprecated client features:** Sampling, Roots and Logging are deprecated in `2026-07-28`. Call model APIs directly, pass paths as arguments, and log to stderr or OpenTelemetry.
- **Two error channels:** unknown tools and malformed requests are JSON-RPC `error` objects, while a failed API call or bad date is a result with `isError: true`. Feed the second back to the model so it can correct itself.
- **Stricter than plain JSON-RPC:** a request `id` must be a non-null string or integer and unique while outstanding. A Streamable HTTP POST body holds one message, so JSON-RPC batch arrays do not work.
- **Primitive choice changes who is in control:** a read exposed as a tool is fetched only when the model decides to call it. A resource is attached by the application, and its text is still untrusted data.
- **Server isolation stops at the model:** a server does not see the conversation or other servers, but the model sees both and can copy one server's output into another's arguments.
- **$N+M$ counts adapters, not quality:** it saves nothing when one side has a single member ($1 + M > M$), and it says nothing about whether tool descriptions are any good.

**See:** [MCP Tool Discovery, Transports, and Security](#mcp-tool-discovery-transports-and-security) · [Tool Integration, Schemas, and Error Recovery](harness_loops.md#tool-integration-schemas-and-error-recovery) · **Learn more:** [MCP introduction](https://modelcontextprotocol.io/docs/getting-started/intro) · [MCP specification 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28) · [JSON-RPC 2.0](https://www.jsonrpc.org/specification) · [MCP repository](https://github.com/modelcontextprotocol/modelcontextprotocol)

---

### MCP Tool Discovery, Transports, and Security

**What:** Clients discover tools with paginated `tools/list`, where each entry carries a name, description and JSON Schema, then invoke them with `tools/call`. The standard transports are `stdio` for local subprocesses and Streamable HTTP for services. Hosts and servers must enforce security; tool metadata grants and restricts nothing.

**Why/When:** Matters whenever a model can call tools from several servers: name collisions, catalog bloat, stale caches, token misuse and injected instructions all enter here (as of 2026-12, revision `2026-07-28`).

**Key eq:** A call by user $u$ to tool $t$ with arguments $a$, and the context cost of a catalog $T$ with $c_t$ tokens per definition:

$$
\mathrm{allow} = \mathrm{schema}(t, a) \wedge \mathrm{authz}(u, t, a) \wedge \mathrm{consent}(u, t, a), \qquad C_{\mathrm{catalog}} = \sum_{t \in T} c_t
$$

**Example:**

```python
servers = {"github": ["search", "create_issue"], "docs": ["search", "fetch"]}
flat = {}                                        # naive registry keyed by tool name
for server, tools in servers.items():
    flat.update({name: server for name in tools})
print(len(flat), flat["search"])  # 3 docs
safe = {f"{s}.{t}": s for s, ts in servers.items() for t in ts}   # host-chosen prefix
print(len(safe), sorted(k for k in safe if k.endswith("search")))  # 4 ['docs.search', 'github.search']
```

**Gotchas & Edge Cases:**

- **Silent name collisions:** names are unique only within one server, so a flat registry overwrites. Prefix with a host-chosen server id, not `serverInfo.name`, and check which characters your model API accepts.
- **Stale or shared caches:** honor `ttlMs` and `cacheScope`, and never serve a `private` list to another user. The list may differ by authorization but not by connection, and change notices require `subscriptions/listen`.
- **Tool poisoning and rug pulls:** descriptions and schemas enter the prompt, so a malicious or updated server can plant instructions there. Review definitions, pin a hash and re-approve on change.
- **Annotations are untrusted hints:** defaults are `readOnlyHint=false`, `destructiveHint=true`, `idempotentHint=false` and `openWorldHint=true`. Never auto-approve on a hint from an untrusted server.
- **Broken streams are not resumable:** re-issuing a `tools/call` with a new id can repeat the side effect, so make mutations idempotent. On HTTP, closing the response stream cancels; `notifications/cancelled` is for `stdio`.
- **`stdout` pollution:** a stray `print` in a `stdio` server corrupts the newline-delimited stream. Write logs to stderr.
- **DNS rebinding on local HTTP:** validate `Origin` (reply 403 when invalid), bind to `127.0.0.1` rather than `0.0.0.0`, and still authenticate callers.
- **Token passthrough:** an HTTP server must accept only tokens issued for its own audience and use a separate credential upstream. `stdio` servers take credentials from the environment instead.
- **Handle hijacking:** a `basket_id` is a name, not a permission. Check the caller against the handle on every call, and keep handles opaque and short-lived.
- **Headers can disagree with the body:** Streamable HTTP mirrors `MCP-Protocol-Version`, `Mcp-Method` and `Mcp-Name`, and the server must reject mismatches. Values mirrored by `x-mcp-header` are visible to intermediaries, so keep secrets out.
- **Schema-valid is not safe:** path traversal, SQL or shell injection and SSRF all pass a `"type": "string"` check. Validate values and sandbox execution.
- **Huge catalogs:** every definition costs tokens and distracts. Retrieve a shortlist first; HG Part V reports a ToolBench plan-retrieve-select study and advises about 15 to 20 candidates.

**See:** [Prompt Injection and Indirect Data-Instruction Mixing](patterns_security.md#prompt-injection-and-indirect-data-instruction-mixing) · [Least-Privilege Tool Sandboxing and Human Approvals](patterns_security.md#least-privilege-tool-sandboxing-and-human-approvals) · [Trajectory Efficiency and Tool-Use Accuracy](../09_evaluation/agentic_metrics.md#trajectory-efficiency-and-tool-use-accuracy) · **Learn more:** [MCP specification 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28) · [MCP security best practices](https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/security_best_practices)

---

### Agent Skills Architecture and Lifecycle

**What:** An Agent Skill is a folder with a `SKILL.md` file: YAML front matter requiring `name` and `description`, then Markdown instructions, plus optional `scripts/`, `references/` and `assets/`. Agents load it by progressive disclosure: metadata first, the body on activation, other files only when needed.

**Why/When:** Packages procedures such as code review, PDF filling or incident triage for reuse without retraining. The format is an open specification (as of 2026-12) that coding and general-purpose agents can share.

**Key eq:** Installed skills $S$, activated skills $A \subseteq S$, files read $F$; metadata $m_s$, body $b_s$, file $r_f$ tokens:

$$
C_{\mathrm{ctx}} = \sum_{s \in S} m_s + \sum_{s \in A} b_s + \sum_{f \in F} r_f
$$

**Example:**

```python
import re
def valid(name, folder):
    ok = re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name) is not None
    return ok and len(name) <= 64 and name == folder
names = ["pdf-processing", "PDF-Processing", "pdf--processing", "-pdf"]
print([valid(n, n) for n in names], valid("pdf", "pdf-tools"))  # [True, False, False, False] False
n, meta, body = 80, 100, 4000                  # installed skills, tokens each
print(n * meta, n * body, n * meta + 2 * body)  # 8000 320000 16000
```

**Gotchas & Edge Cases:**

- **The description is the router:** before activation the model sees little else. State what the skill does and when to use it, with the words users type, within 1024 characters.
- **Strict naming:** `name` is at most 64 characters of lowercase letters, digits and single hyphens, with none leading or trailing, and it must match the folder name.
- **Metadata is not free:** at about 100 tokens each, 80 installed skills cost about 8,000 tokens before any work starts. Remove unused skills.
- **The body loads whole:** keep `SKILL.md` under 500 lines and 5,000 tokens, and move detail into reference files linked one level deep.
- **`allowed-tools` is not a sandbox:** the field is experimental, lists pre-approved tools and varies between clients. Enforce permissions in the harness.
- **A skill is untrusted code:** its instructions and scripts act with the agent's privileges. Install from trusted sources, read every bundled file and dependency, and pin a commit.
- **Run versus read:** a script can execute without its source entering context, which saves tokens and also hides behavior from the model. Say which of the two each file is for.
- **Portable fields are few:** the specification defines no top-level `version` or input schema (an optional `compatibility` field notes required packages or network access). Extra properties go in the `metadata` string map, and HG's richer manifest is illustrative.
- **Lifecycle differs by client:** HG describes discovery, selection, activation, execution, deactivation and learning, but the specification defines loading only. Do not assume loaded text leaves the context, or survives compaction.
- **Self-written skills compound errors:** agent-authored skills need sandbox tests, a capability allow-list and human review before joining the library, or bad ones are retrieved and reused.
- **Skill, tool, fine-tune:** a tool is a callable function, a skill is instructions and resources for using capabilities, and fine-tuning changes weights.

**See:** [Context Window Management and Compaction](harness_loops.md#context-window-management-and-compaction) · [Agent Gateways, Guardrails, and Supply-Chain Risks](patterns_security.md#agent-gateways-guardrails-and-supply-chain-risks) · **Learn more:** [Agent Skills specification](https://agentskills.io/specification) · [Equipping agents with Agent Skills (Anthropic)](https://www.anthropic.com/research/equipping-agents-for-the-real-world-with-agent-skills)

---

### Agent-to-Agent Protocol and Discovery

**What:** A2A is an open protocol for delegating work to another, possibly opaque, agent. The server publishes an Agent Card listing interfaces, capabilities, security schemes and skills. The client sends a Message and receives either a direct Message or a stateful Task that produces Artifacts.

**Why/When:** Used across team, vendor or framework boundaries, such as a procurement agent calling a supplier's agent. Protocol version 1.0 is current (as of 2026-12), with JSON-RPC, gRPC and HTTP+JSON bindings.

**Key eq:** Task states (shorthand for 1.0 wire names `TASK_STATE_*`); interrupted states wait for the client, terminal states accept no more messages:

$$
\mathrm{interrupted} = \lbrace \mathrm{inputRequired}, \mathrm{authRequired} \rbrace, \qquad \mathrm{terminal} = \lbrace \mathrm{completed}, \mathrm{failed}, \mathrm{canceled}, \mathrm{rejected} \rbrace
$$

**Example:**

```text
GET https://agent.example.com/.well-known/agent-card.json
{"name": "DataAnalysisAgent", "version": "1.2.0",
 "description": "Statistics over tabular data",
 "supportedInterfaces": [{"url": "https://agent.example.com/a2a",
   "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}],
 "capabilities": {"streaming": true, "pushNotifications": false},
 "defaultInputModes": ["text/csv"], "defaultOutputModes": ["application/json"],
 "skills": [{"id": "stats", "name": "Statistics", "tags": ["data"],
   "description": "Descriptive statistics and regression"}]}
```

**Gotchas & Edge Cases:**

- **A card is a claim, not proof:** anyone can advertise any skill. Require HTTPS, verify the JWS signature when present, and discover through an allow-listed registry.
- **Mixed-era samples:** `agent.json`, `tasks/send`, `"type"` or `"kind"` part tags and lowercase wire states are pre-1.0. Version 1.0 uses `agent-card.json` and names such as `TASK_STATE_COMPLETED` and `ROLE_USER`.
- **Missing version header:** send `A2A-Version: 1.0`. A server reads an empty value as `0.3`.
- **Send blocks by default:** `returnImmediately` is `false`, so the call waits for a terminal or interrupted state. Set it to `true` for long jobs, then poll, subscribe or register a webhook.
- **Interrupted is not finished:** a loop that waits only for terminal states spins forever on `TASK_STATE_INPUT_REQUIRED` or `TASK_STATE_AUTH_REQUIRED`.
- **Terminal means immutable:** a follow-up to a completed task is a new task in the same `contextId`, optionally citing `referenceTaskIds`.
- **A Task is not guaranteed:** simple requests may return a Message. Handle both response shapes.
- **Retries can duplicate work:** `messageId` deduplication is optional for servers. Reuse the id on retry and make external effects idempotent anyway.
- **Capabilities gate operations:** calling a streaming or push method the card does not declare returns an error. Check the card first.
- **Webhooks cut both ways:** the sending agent should reject private and link-local callback URLs (SSRF). The receiver must authenticate each delivery and should match the task id and tolerate duplicates.
- **`contextId` is not access control:** treat server-generated ids as opaque and authorize every operation against the authenticated caller.
- **Opaque means unverified:** you cannot inspect the remote agent's plan or tool calls. Validate its artifacts as untrusted input.

**See:** [MCP vs A2A Composition and Interoperability](#mcp-vs-a2a-composition-and-interoperability) · [Coordination Mechanisms and Handoff Protocols](multi_agent.md#coordination-mechanisms-and-handoff-protocols) · **Learn more:** [A2A Protocol](https://a2a-protocol.org/latest/)

---

### MCP vs A2A Composition and Interoperability

**What:** MCP connects an agent to tools and data (vertical). A2A connects it to another agent that plans and acts on its own (horizontal). They compose: an orchestrator delegates a task over A2A, and the remote agent fulfils it through its own MCP servers.

**Why/When:** Decides the integration boundary in multi-vendor systems: expose a bounded operation as an MCP tool, and an independently owned agent with its own dialogue and task lifecycle over A2A (as of 2026-12).

**Key eq:** Least-privilege design target for a delegated action (a policy goal that neither protocol computes for you):

$$
P_{\mathrm{effective}} = P_{\mathrm{user}} \cap P_{\mathrm{caller}} \cap P_{\mathrm{callee}}
$$

**Example:**

```python
def accept(token, me, need):              # the check every hop repeats
    return token["aud"] == me and need in token["scope"].split()
to_b = {"aud": "agent-b", "scope": "reports:run db:read"}
print(accept(to_b, "agent-b", "reports:run"))  # True
print(accept(to_b, "mcp-db", "db:read"))  # False
own = {"aud": "mcp-db", "scope": "db:read"}       # agent B obtains its own token
print(accept(own, "mcp-db", "db:read"), accept(own, "mcp-db", "db:write"))  # True False
```

**Gotchas & Edge Cases:**

- **Forwarding the caller's token:** the MCP server must reject a token issued for agent B. B needs its own credential for that server, while carrying the user's identity through an approved delegation flow.
- **Confused deputy:** an agent that acts with its broad service account for any caller escalates privileges. Evaluate the originating user and caller on each request.
- **No transitive tool access:** delegating to B does not expose B's MCP servers to A. Ask for an outcome, or connect A to the tool directly under A's own policy.
- **The boundary is not "dumb versus smart":** an MCP tool may hide a model, and MCP has `input_required` results and a Tasks extension. Choose by who owns plan, state and trust.
- **State mapping is manual:** a bridge must translate MCP `isError` and `input_required` into A2A failure, input or auth states. Collapsing them all into "failed" loses the resume path.
- **Injection crosses both protocols:** text in an MCP resource can steer B, whose artifact then steers A. Keep retrieved text and artifacts in the data role at every hop.
- **Retries multiply:** 3 attempts at each of 3 layers can reach $3^3 = 27$ tool executions. Retry in one layer and propagate deadlines and idempotency keys.
- **Traces break at bridges:** pass a correlation id and `traceparent` across A2A calls and MCP `_meta`, or a failure cannot be attributed.
- **Needless protocol hops:** two functions in one process need a function call, not A2A. Add a network boundary for separate ownership, deployment or trust.
- **Legacy ACP:** HG Part V reports that IBM's Agent Communication Protocol has merged into A2A, so target A2A for new work.

**See:** [Agent-to-Agent Protocol and Discovery](#agent-to-agent-protocol-and-discovery) · [Role Specialization and Context Isolation](multi_agent.md#role-specialization-and-context-isolation) · [Durable Execution and Replay-Safe Checkpointing](production_agentops.md#durable-execution-and-replay-safe-checkpointing) · **Learn more:** [A2A Protocol](https://a2a-protocol.org/latest/) · [MCP security best practices](https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/security_best_practices)
