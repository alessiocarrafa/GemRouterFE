# ADR 0002: Codex app-server dynamic tool bridge (Mode B)

- Status: accepted as **experimental**. It is off by default and needs a per-app grant.
- Date: 2026-12-06
- Runtime contract: `codex-cli 0.159.3` (pinned in `src/codex/runtime.ts`)

## Context

GemRouter runs Codex as an isolated, ephemeral, tool-free text model (Mode A). It calls `thread/start` with `dynamicTools: []`, uses a restricted config with shell, apply_patch, web search, apps and MCP disabled, and denies every server request.

Codex app-server is itself an agent loop. External harnesses run their own loops. A Responses or Chat request ends when the model emits tool calls. An app-server turn instead *waits* for the tool result inside the same turn. The question was whether a suspended turn can be safely correlated with the harness's next HTTP request.

## Verified protocol facts (0.159.3)

These were checked against the tag `rust-v0.159.3` of `openai/codex`. Sources were the generated JSON schemas under `codex-rs/app-server-protocol/schema/json`, `codex-rs/protocol/src/dynamic_tools.rs`, `codex-rs/core/src/tools/handlers/dynamic.rs` and `codex-rs/app-server/src/dynamic_tools.rs`. The installed CLI in the development environment was 0.174.0. Its schema was generated with `codex app-server generate-json-schema --experimental` and diffed against 0.159.3. Differences are listed below.

| Fact | Evidence |
| --- | --- |
| `thread/start.dynamicTools` exists and is **experimental**. It needs `capabilities.experimentalApi: true`, which GemRouter already sends. | `#[experimental("thread/start.dynamicTools")]` in `v2/thread.rs` |
| A spec is `{type:"function", name, description, inputSchema, deferLoading?}` or `{type:"namespace", name, description, tools:[function...]}`. Tools are fixed when the thread starts. | `DynamicToolSpec` |
| The server request is `item/tool/call` with params `{threadId, turnId, callId, namespace?, tool, arguments}`. | `DynamicToolCallParams`, `ServerRequest.json` |
| The reply in 0.159.3 is **only** `{contentItems:[inputText or inputImage or inputAudio], success}`. Releases after 0.159.3 (0.174.0) add `structuredContent` and `errorMessage`. GemRouter sends the 0.159.3 form only. | schema diff |
| `inputImage` must be a data URL. Remote URLs are replaced by a failure result. | `app-server/src/dynamic_tools.rs` |
| Core waits on a oneshot channel with **no timeout**. The turn stays suspended until it is answered or the turn is interrupted. Cancellation yields a failed item. | `core/src/tools/handlers/dynamic.rs` (`rx_response.await`) |
| Item notifications use type `dynamicToolCall`. Text streams as `item/agentMessage/delta`. `turn/completed` carries status and `codexErrorInfo`. | `ServerNotification.json` |
| `turn/interrupt {threadId, turnId}` and `turn/steer {threadId, expectedTurnId, input}` exist. | `ClientRequest.json` |
| `thread/inject_items {threadId, items}` appends **raw Responses items** to model-visible history. | `ThreadInjectItemsParams` |

## Decision

Transparent bridging is feasible with the verified protocol and is implemented in `src/agentic/codexBridge.ts`:

1. **A separate process per bridge session.** `CodexAccounts.createBridgeRuntime()` creates a `CodexRuntime` with `bridge: true`. It shares the account's private profile but runs its own app-server process. Mode A runtimes never accept dynamic tools, and a bridge runtime refuses `generate()`. The restricted config, the post-start verification and the read-only, `approvalPolicy: never`, ephemeral thread are identical to Mode A. Only `dynamicTools` differ.
2. **Fail closed.** A bridge process accepts exactly one kind of server request: `item/tool/call` for its own thread and turn, for a tool name that was registered. Any other server request is refused, and so is any item type outside `userMessage | agentMessage | reasoning | contextCompaction | dynamicToolCall | functionCallOutput`, an unregistered tool or a model reroute. Each of these terminates the session.
3. **Lifecycle.**
   - New turn: the gateway calls `thread/start` with the harness's function tools (namespaces kept), then `thread/inject_items` with the prior history (messages, `function_call` and `function_call_output` items, so nothing is flattened), then `turn/start` with the trailing user text. System and developer messages become `developerInstructions`.
   - Tool calls: each `item/tool/call` is recorded with a gateway-minted id. After a short batch window for parallel siblings (`GEMROUTER_CODEX_BRIDGE_BATCH_WINDOW_MS`), the HTTP response ends with `finish_reason: tool_calls`. The JSON-RPC requests stay pending and the turn stays suspended.
   - Continuation: the next request's trailing tool results are matched by call id, app id and history fingerprint. They are answered with `{contentItems, success}`, so Anthropic `is_error` becomes `success:false`. Text the harness sends after its results reaches the same turn via `turn/steer`. Events stream until the next batch or `turn/completed`.
   - Idle reuse: after a completed turn, a request whose history extends the thread's transcript starts a new turn on the same thread.
4. **Correlation and isolation.** Sessions are owned by an app. Call ids are 128-bit random and unguessable. For another app's ids the response is `404` with no existence leak. The gateway also enforces:
   - `409` for duplicate results, a busy session, a changed tool set, a changed model or edited history.
   - `400` for a partial batch.
   - `409 bridge_turn_closed` with the close reason after expiry or cancellation.
5. **Bounds.** The gateway bounds global and per-app sessions and evicts idle sessions first. It also bounds session TTL, tool-result wait (the turn is interrupted, then closed), idle TTL and tool calls per session. A client disconnect while a turn runs interrupts the turn and closes the session.

## Consequences

- The protocol mismatch is resolved without any server-side tool execution. The harness runs every tool. App-server never receives shell, file, network or MCP capabilities.
- The bridge is stateful, so it never falls back to another provider. Sessions are memory-resident and do not survive a gateway restart. After a restart, a request that answers old calls *and* adds a user message starts a fresh thread with the history injected. A request that only answers calls of a lost turn gets an explicit `409` or `404`.
- The bridge supports function tools only. Custom (free-form) tools are rejected, because `DynamicToolSpec` has no free-form variant in 0.159.3. Vision input on the turn is not offered. Tool-result images are supported.
- Each bridge session is one app-server process plus the account's ChatGPT quota. Defaults are 2 sessions globally and 1 per app.

## Evidence and status

- `tests/agentic-codex-bridge.test.ts` tests in-process lifecycle semantics against a simulator of the verified contract, and the real `CodexRuntime` in bridge mode over stdio JSON-RPC. It covers `dynamicTools` on `thread/start`, `inject_items`, tool-call routing and denial of approval requests.
- `tests/agentic-e2e.test.ts` runs Chat Completions through a spawned gateway and a spawned protocol fixture (`tests/helpers/codex-bridge-fixture.mjs`). One app-server thread serves a six-request repair loop with parallel calls. The test also covers duplicate submission, cross-app access, cancellation and idle reuse.
- **Not verified against a live, ChatGPT-authenticated app-server.** That would consume a real account's quota, which this work was not authorized to do. Before enabling Mode B in production, run a supervised live check. Upgrades of the pinned runtime require re-running the schema diff above.

## Mode C (managed Codex agent sessions)

This mode was evaluated and is **not implemented**. In Mode C, GemRouter would itself drive Codex sessions that have real execution environments, approvals and event subscriptions. That turns the gateway into a remote execution control plane: shell and file sandboxes, approval UX and per-user isolation. It needs a separate authorization model and isolated workspaces. It must stay a separate API, not part of the inference surface. The bridge's session manager and the `CodexRuntime` bridge methods are the natural building blocks if it is pursued.
