# Agentic UI
> Scope: interface paradigms, streaming execution state, generative UI, approvals, trust and accessibility for agents · **Related:** [production_agentops.md](production_agentops.md) · [environments_benchmarks.md](environments_benchmarks.md) · [protocols.md](protocols.md) · [patterns_security.md](patterns_security.md) · **Source:** HG Ch. 32 (Part V) + protocol and web platform docs

### Agentic UI Paradigms Beyond Chat

**What:** An agentic UI shows a process as well as an answer: plan, tool calls, changing artifacts and points that need a decision. Common forms are chat with tool cards, canvas panes, workflow graphs, operations dashboards, shared editing and background runs with checkpoints. Task length, autonomy and output type decide the mix.

**Why/When:** Coding agents, research assistants, computer-use agents and monitoring systems, where users must follow, steer or stop work that lasts minutes to days.

**Key eq:** Every view is a projection of one ordered event log $e_{1:t}$ folded into run state:

$$
s_t = \mathrm{reduce}(s_{t-1}, e_t), \qquad \mathrm{view}_t = \mathrm{render}(s_t)
$$

**Example:**

```python
events = [("search", "running"), ("tests", "running"), ("docs", "running"),
          ("tests", "failed"), ("search", "done")]
view = {}
for tool, status in events:
    view[tool] = status                                   # reducer: latest status wins
print(view)        # {'search': 'done', 'tests': 'failed', 'docs': 'running'}
print([t for t, s in view.items() if s == "running"])     # ['docs']
print(len(events), "messages vs", len(view), "lanes")     # 5 messages vs 3 lanes
```

**Gotchas & Edge Cases:**

- **Chat serializes parallel work:** five linear messages can describe three concurrent tools. Give each call or sub-agent its own lane, keyed by ID.
- **Client-only state is lost on reload:** long runs outlive tabs and laptops. Persist events on the server and rebuild the view from a snapshot plus later events.
- **Stop must stop the server:** closing a stream or hiding a spinner may leave the run acting. Send an explicit cancel, then list the effects that already happened.
- **Background runs fail quietly:** without notifications and a stale-run indicator, a stuck agent looks busy. Show the last progress time and what it is waiting for.
- **Co-editing needs versions:** the agent can overwrite a human edit made while it was generating. Base each change on a revision number and surface conflicts.
- **Rerun models repeat side effects:** Streamlit re-executes the script on each interaction (HG Part V, as of 2026-12). Keep agent calls behind stored state so a click does not launch them again.
- **One view cannot serve every audience:** end users need outcomes and decisions, operators need traces, cost and queues. Use progressive disclosure.
- **Displayed reasoning is not proof:** a reasoning summary may omit or misstate why a tool was called. Show the actual arguments, results and diffs.
- **Invented progress destroys trust:** a percentage or ETA for an open-ended loop is a guess. Show completed steps, elapsed time and budget used.

**See:** [Streaming Protocols and Real-Time Execution State](#streaming-protocols-and-real-time-execution-state) · [Graph Primitives and Execution Semantics](graph_orchestration.md#graph-primitives-and-execution-semantics) · [Overthinking, Faithfulness, and Reasoning Failure Modes](../08_reasoning/reasoning_models.md#overthinking-faithfulness-and-reasoning-failure-modes) · **Learn more:** [CopilotKit docs](https://docs.copilotkit.ai/) · [AI SDK docs](https://ai-sdk.dev/docs/introduction)

---

### Streaming Protocols and Real-Time Execution State

**What:** Streaming sends text, tool arguments, results and state changes as events while a run executes. Server-Sent Events (SSE) is a one-way HTTP stream with browser reconnect; WebSocket is bidirectional. AG-UI (as of 2026-12) standardizes agent-to-UI events independently of the transport.

**Why/When:** Token display, live tool cards, shared agent state, interrupts and cancellation in web and mobile agent front ends.

**Key eq:** State arrives as a snapshot followed by ordered JSON Patch deltas $\Delta_t$ (RFC 6902):

$$
s_0 = \mathrm{snapshot}, \qquad s_t = \mathrm{patch}(s_{t-1}, \Delta_t)
$$

**Example:**

```text
RUN_STARTED           threadId=t1 runId=r1
STATE_SNAPSHOT        snapshot={"step":0}
TOOL_CALL_START       toolCallId=c1 toolCallName=search
TOOL_CALL_ARGS        toolCallId=c1 delta={"q":"rot
TOOL_CALL_ARGS        toolCallId=c1 delta=ary encoder"}
TOOL_CALL_END         toolCallId=c1
TOOL_CALL_RESULT      messageId=m2 toolCallId=c1 content=3 hits
STATE_DELTA           delta=[{"op":"replace","path":"/step","value":1}]
TEXT_MESSAGE_START    messageId=m3 role=assistant
TEXT_MESSAGE_CONTENT  messageId=m3 delta=Found three sources.
TEXT_MESSAGE_END      messageId=m3
RUN_FINISHED          threadId=t1 runId=r1 outcome={"type":"success"}
```

**Gotchas & Edge Cases:**

- **Partial arguments are not a tool call:** the first delta above is invalid JSON. Display it if useful, but parse, validate and execute only after the call ends.
- **Reconnect is not resume:** an SSE client sends `Last-Event-ID` only after events carry `id:` lines, and the server must replay what followed. Otherwise the UI has gaps.
- **A reconnecting GET can restart the agent:** HG Part V's example starts the run inside the stream request. Start runs with a `POST` and subscribe by run ID.
- **`EventSource` is limited:** it sends `GET` without custom headers, so prompts and tokens drift into URLs and logs. Use `fetch` streaming or cookie authentication.
- **HTTP/1.1 caps connections:** browsers allow about 6 SSE connections per domain across tabs. Use HTTP/2 or multiplex runs over one stream.
- **Proxies buffer and idle out:** tokens arrive in bursts or the stream drops. Disable response buffering and send `:` comment lines as heartbeats.
- **WebSocket has no backpressure or auto-reconnect:** fast producers can exhaust browser memory. Batch updates (HG Part V suggests 50 to 100 ms), bound queues and implement resume.
- **Deltas must be ordered and complete:** one lost or duplicated patch corrupts state. Sequence events and request a fresh snapshot on any gap.
- **Finished is not succeeded:** AG-UI's `RUN_FINISHED` can carry an `interrupt` outcome awaiting a human, and `RUN_ERROR` ends failed runs. Branch on both.

**See:** [MCP Tool Discovery, Transports, and Security](protocols.md#mcp-tool-discovery-transports-and-security) · [Human-in-the-Loop Approvals, Trust, and Accessibility](#human-in-the-loop-approvals-trust-and-accessibility) · [Disaggregated Serving and Latency SLAs](../05_llm_systems/inference_serving.md#disaggregated-serving-and-latency-slas) · **Learn more:** [AG-UI](https://docs.ag-ui.com/introduction) · [Server-sent events (MDN)](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events) · [WebSockets API (MDN)](https://developer.mozilla.org/en-US/docs/Web/API/WebSockets_API)

---

### Generative UI and Structured Component Rendering

**What:** Generative UI lets a model choose how information is shown: fill a pre-built component, compose several from an approved catalog, or ship HTML that runs in a sandbox. As of 2026-12, A2UI sends declarative component data, and MCP Apps serve `ui://` HTML resources rendered in sandboxed iframes.

**Why/When:** Forms, charts, comparisons, bookings and dashboards that a text reply handles poorly and that the developer cannot fully enumerate in advance.

**Key eq:** Render message $m$ with component $c$, properties $\mathrm{props}$ and requested actions $A(m)$ only if it passes the catalog $\mathcal{C}$, schema $\Sigma_c$ and action allow-list $\mathcal{A}$:

$$
\mathrm{render}(m) \iff c \in \mathcal{C} \wedge \mathrm{valid}(\mathrm{props}, \Sigma_c) \wedge A(m) \subseteq \mathcal{A}
$$

**Example:**

```python
catalog = {"Card": {"title"}, "Button": {"label", "action"}}     # component -> props
def check(kind, props):
    if kind not in catalog: return "unknown component"
    if set(props) - catalog[kind]: return "unknown prop"
    if props.get("action", "reorder") != "reorder": return "blocked action"
    return "ok"
print(check("Card", {"title": "Order 7731"}))                    # ok
print(check("Script", {}))                                       # unknown component
print(check("Card", {"title": "x", "onload": "run()"}))          # unknown prop
print(check("Button", {"label": "Cancel", "action": "pay"}))     # blocked action
```

**Gotchas & Edge Cases:**

- **Schema-valid is not safe:** a well-typed link can use a `javascript:` URL, and a remote image URL can leak data. Validate schemes and destinations, and never inject model HTML into the page.
- **Labels can lie:** a button reading "Cancel" may request payment, as in the last call. Derive wording for consequential actions from the action itself, not from the model.
- **The client is not the authority:** re-authenticate, re-validate and authorize every action on the server, whatever the component allowed.
- **Sandbox flags matter:** `allow-scripts` with `allow-same-origin` on same-origin content lets the frame remove its own sandbox. Use a separate origin, a strict CSP and origin-checked `postMessage`.
- **Host support varies:** MCP Apps is an optional extension (as of 2026-12). Always return a text result that works without the UI.
- **Partial trees arrive while streaming:** components can reference children or data not yet sent. Render placeholders and keep actions disabled until complete.
- **Old conversations need old components:** replaying history after a catalog change breaks rendering. Version the catalog and keep a plain-text fallback.
- **Experimental paths exist:** HG Part V (as of 2026-12) notes the AI SDK labels its React Server Components route experimental and recommends AI SDK UI for production.
- **Generated layouts can be inaccessible:** require names, roles, focus order and keyboard operation from catalog components instead of hoping the model supplies them.

**See:** [Constrained and Grammar-Guided Decoding](../04_llm_training/decoding.md#constrained-and-grammar-guided-decoding) · [Prompt Injection and Indirect Data-Instruction Mixing](patterns_security.md#prompt-injection-and-indirect-data-instruction-mixing) · [Model Context Protocol Architecture and Primitives](protocols.md#model-context-protocol-architecture-and-primitives) · **Learn more:** [A2UI](https://a2ui.org/) · [MCP Apps](https://modelcontextprotocol.io/extensions/apps/overview) · [AI SDK docs](https://ai-sdk.dev/docs/introduction)

---

### Human-in-the-Loop Approvals, Trust, and Accessibility

**What:** Human-in-the-loop design sorts actions into automatic, notify and blocking tiers, then shows the reviewer the exact action, its effect and ways to edit or reject it. Trust comes from checkable evidence, honest uncertainty, undo and history. Status and decisions must work with keyboard and screen reader.

**Why/When:** Payments, messages, deletions, deployments, clinical recommendations and any action whose mistake costs more than a short wait.

**Key eq:** Error probability $p_{\mathrm{err}}$, loss $L$, reviewer miss rate $p_{\mathrm{miss}}$ and review cost $c_{\mathrm{rev}}$; a gate pays off only if:

$$
p_{\mathrm{err}} L (1 - p_{\mathrm{miss}}) \gt c_{\mathrm{rev}}
$$

**Example:**

```python
import hashlib, json
digest = lambda t, a: hashlib.sha256(json.dumps([t, a], sort_keys=True).encode()).hexdigest()
approvals = {"a1": (digest("send", {"to": "ann@x.io"}), 300, True),    # human approved
             "a2": (digest("send", {"to": "bob@x.io"}), 300, False),   # pending human click
             "a3": (digest("send", {"to": "ann@x.io"}), 300, True)}    # human approved
def execute(aid, tool, args, now):
    want, exp, ok = approvals.pop(aid, (None, 0, False))               # revokes on mismatch too
    if not ok or now > exp: return "denied"
    return "sent" if digest(tool, args) == want else "args changed"
print(execute("a1", "send", {"to": "ann@x.io"}, 10), execute("a2", "send", {"to": "bob@x.io"}, 10))  # sent denied
print(execute("a3", "send", {"to": "eve@x.io"}, 10), execute("a3", "send", {"to": "ann@x.io"}, 11))  # args changed denied
print(round(0.02 * 500 * (1 - 0.2), 2), round(0.02 * 500 * (1 - 0.95), 2))  # 8.0 0.5
```

**Gotchas & Edge Cases:**

- **Approval must bind to the arguments:** HG Part V's example executes parameters sent back by the client. Store them server-side, approve their hash, and treat any edit as a new proposal to validate. Popping on mismatch revokes the approval after a tampered attempt (forcing re-approval), whereas [Least-Privilege Tool Sandboxing and Human Approvals](patterns_security.md#least-privilege-tool-sandboxing-and-human-approvals) leaves unrelated approvals intact.
- **Rubber-stamping empties the gate:** at a 95% miss rate the expected benefit drops from `8.0` to `0.5`, below a review cost of 1. Ask less often and highlight what differs.
- **The summary can be injected:** model-written descriptions may hide the real recipient or command. Render tool name, target and arguments from the actual call.
- **Optimistic "approved" is a lie:** show pending until the server confirms, especially for irreversible actions.
- **Pauses must survive restarts:** an in-memory event is lost on deploy or another replica. Persist the pending decision, authenticate the approver and default to deny on expiry.
- **Short timers exclude people:** a 30-second cancel window is hard with a screen reader or motor impairment. Let users extend or disable time limits.
- **Color alone carries no risk level:** red, yellow and green badges need text or icons. Use native buttons first and ARIA where HTML semantics fall short.
- **Streaming floods screen readers:** announce concise status through a polite live region, not every token, and move focus deliberately into a blocking dialog without preselecting Approve.
- **Undo has limits:** a sent message or completed transfer cannot be rewound. Say so before approval, and prefer drafts, dry runs and delayed execution.

**See:** [Least-Privilege Tool Sandboxing and Human Approvals](patterns_security.md#least-privilege-tool-sandboxing-and-human-approvals) · [Durable Execution and Replay-Safe Checkpointing](production_agentops.md#durable-execution-and-replay-safe-checkpointing) · [Legal, Compliance, and Audit Trails for Agents](environments_benchmarks.md#legal-compliance-and-audit-trails-for-agents) · **Learn more:** [MDN: ARIA](https://developer.mozilla.org/en-US/docs/Web/Accessibility/ARIA) · [CopilotKit docs](https://docs.copilotkit.ai/)
