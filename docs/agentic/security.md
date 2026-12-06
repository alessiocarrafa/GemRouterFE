# Agentic gateway: security model

## Principles

- **No server-side tool execution.** The gateway parses, validates, routes and records tool traffic. It never runs a tool. Tool names carry no authority: a client-declared `bash` or `read_file` is just a function schema forwarded to a model.
- **Default deny.** Tool traffic needs the environment ceiling (`GEMROUTER_AGENTIC_ENABLED`), the runtime switch and a per-app `agentic` grant naming the adapters. Codex Mode B and `/v1/messages` each need their own grant as well.
- **Explicit failure over approximation.** Unsupported features return documented error codes. Parameters that are accepted but not enforced are reported in `x-gemrouter-ignored-parameters`.

## Controls

| Threat | Control |
| --- | --- |
| Cross-app access to sessions or continuation data | Bridge sessions and the continuation store are keyed by app id. Another app's call id returns `404 bridge_session_not_found`, with no existence leak. Cancel endpoints are scoped by app. |
| Tool-result injection and spoofed call ids | Within a request, every result must answer an earlier call in the same conversation (`unknown_tool_call_id`) exactly once (`duplicate_tool_result`), with the same kind. For the stateful bridge, call ids are 128-bit random and minted by the gateway. A result is accepted only for the pending batch of the app's own session, with a matching history fingerprint (`bridge_history_mismatch`), tool set and model. |
| Duplicate execution or submission | Results that were already submitted are refused (`409 tool_result_already_submitted`). The agentic router never hedges, and fallback happens only before any output. |
| Model calling undeclared tools or sending bad arguments | The assembler refuses undeclared tools (`upstream_undeclared_tool`) and strict-schema violations (`upstream_tool_arguments_invalid`). It caps calls per response. |
| Codex capability escalation | Bridge processes keep the Mode A restricted config, a read-only sandbox, `approvalPolicy: never` and ephemeral threads. Any server request other than `item/tool/call` for a registered tool terminates the session, as do disallowed item types and model reroutes. A bridge runtime cannot serve Mode A and the reverse also holds. |
| Resource exhaustion | Body limit (16 MiB, agentic routes only), tool count, schema size and depth, tool-result size, item count, per-provider concurrency, per-request deadline, upstream stream line size, and the existing per-app rate and concurrency limits. Bridge limits: global and per-app session caps with idle eviction, session TTL, tool-result wait, idle TTL and tool calls per session. |
| Hung or orphaned sessions | A client disconnect aborts upstream requests and interrupts running Codex turns. Timers close expired sessions and record tombstones, so late results get an explicit `bridge_turn_closed`. Shutdown closes all bridge sessions. |
| Secret leakage | Provider keys come only from `apiKeyEnv`. Inline keys and credentials in URLs fail startup. Upstream error messages are truncated and key-shaped strings are redacted. Codex stderr is drained, never forwarded. Audit details contain no prompt or tool content. |
| Retention of source code and documents | `GEMROUTER_AGENTIC_LOG_CONTENT` defaults to `none`: interactions keep message, tool and result counts and tool names only. `redacted` keeps redacted text excerpts. `full` keeps everything. |
| Untrusted tool output | Tool results are passed to the model as data, never interpreted by the gateway. Remote image URLs in tool results are rejected; only base64 is accepted. |
| Reasoning disclosure | Gemini `thought` parts and Codex reasoning items are never emitted to clients. Opaque continuation is forwarded only to the provider family that produced it. |

## Operational guidance

- Grant the smallest set of `providers`. Use `toolAllowlist` for apps with a fixed tool vocabulary.
- Keep `GEMROUTER_CODEX_BRIDGE_ENABLED=false` until a supervised live validation has been done with the pinned runtime. Each bridge session spawns an app-server process and consumes the account's quota.
- After a Codex runtime upgrade, re-run the schema diff described in [ADR 0002](../adr/0002-codex-dynamic-tool-bridge.md) before re-enabling Mode B.
- Treat `/admin/agentic` as operator-only. It exposes app ids, session states and error codes, never prompts or keys.
