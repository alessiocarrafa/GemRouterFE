# Agentic gateway: compatibility report

Status as of 2026-12-06. *Verified* means demonstrated by an automated test or a recorded run listed here. *Experimental* means implemented and fixture-tested but behind an extra flag or not yet proven live. *Untested* means implemented against documented formats with no real-client run. *Unsupported* means explicitly rejected.

## Evidence

| Evidence | What it shows |
| --- | --- |
| `tests/agentic-protocol.test.ts` (13 tests) | Parsing and serialization for Chat, Responses and Messages, stream event order, strict validation, policies, the continuation store and Responses namespaces |
| `tests/agentic-providers.test.ts` (8 tests) | OpenAI-compatible SSE tool deltas across chunk boundaries, truncation, 429 and unreachable upstreams, Ollama NDJSON, Gemini declarations and thought-signature restore, router eligibility and fallback |
| `tests/agentic-codex-bridge.test.ts` (8 tests) | Suspended-turn correlation, parallel batches, failed results, duplicates, spoofing, cross-app access, cancellation, expiry, history injection, capacity and eviction, capability escalation, and the real `CodexRuntime` bridge mode over stdio |
| `tests/agentic-e2e.test.ts` (11 checks) | A spawned gateway fixing a failing test in a temporary repository over Chat (streaming), Responses, Messages (streaming, failed tool), Gemini and Codex Mode B. It also covers isolation, cancellation, error codes, the kill switch and retention. |
| Manual run with Codex CLI 0.174.0 | `codex exec` with an isolated `CODEX_HOME` and `wire_api = "responses"` against the gateway, backed by `scripts/agentic-harness-probe.ts`. Codex completed a four-tool-call `exec_command` loop and the repository's test went from failing to passing. This run found that Codex sends `namespace` tools and `client_metadata`; both are now supported. |
| Full suite | 260 tests passing (219 existing, 41 new, including `tests/agentic-app-policy.test.ts`). `tsc --noEmit` is clean. |

## Feature status

| Feature | Status |
| --- | --- |
| Chat Completions: `tools`, `tool_choice`, `parallel_tool_calls`, `tool_calls`, `role:tool`, `finish_reason:tool_calls`, streamed tool deltas | Verified (fixtures and E2E) |
| Chat Completions: custom tools (`type:custom`) | Verified for parsing and serialization; routed only to models declaring `customTools` |
| Responses: function and custom items, outputs, lifecycle events, `namespace` tools | Verified (Codex CLI 0.174.0 run and E2E) |
| Responses: `reasoning` input items | Accepted as opaque, forwarded only to the issuing provider family. Currently no adapter consumes them. |
| Responses: `previous_response_id`, `item_reference`, `conversation`, `background`, stored or retrieved responses, cancellation by id | Unsupported (explicit 400). Bridge sessions can be cancelled with `DELETE /v1/agentic/sessions/:id`. |
| Responses: hosted tools (`web_search`, `file_search`, `code_interpreter`, `computer_use`, `local_shell`, `mcp`, `image_generation`) | Unsupported (explicit 400) |
| Anthropic Messages: tools, `tool_use`, `tool_result` with `is_error`, `tool_choice`, streaming, `count_tokens` (estimate) | Verified with fixtures and E2E |
| Anthropic Messages: thinking blocks, server or versioned tools, documents, citations | Unsupported (explicit 400) |
| Gemini native function calling, parallel calls, `toolConfig`, thought signatures | Fixture-verified through the real Gemini client, key pool and ledger. No live Gemini run. `FunctionCallingConfig` field names come from long-standing API usage; the current reference page could not be read verbatim. |
| NVIDIA NIM tool calling | Untested live. Uses the OpenAI-compatible adapter, which is fixture-verified, and only the models the operator lists in `GEMROUTER_NVIDIA_TOOL_MODELS`. |
| Generic OpenAI-compatible (vLLM, llama.cpp, LM Studio, LocalAI, Strata) | Adapter verified against an OpenAI-format mock. Individual servers untested. |
| Ollama native tools | Untested live. Request and response shapes follow docs.ollama.com/capabilities/tool-calling (object `arguments`, `tool_name` results). Forced `tool_choice` is rejected because Ollama has none. |
| Codex Mode B dynamic tool bridge | Experimental. Verified against fixtures that follow the 0.159.3 schema. Not validated against a live ChatGPT-authenticated app-server. |
| Codex Mode C managed sessions | Not implemented; evaluated in ADR 0002 |
| Claude Code, OpenCode, Cline, Roo Code, Aider, LangChain | Untested with the real clients. Claude Code is not installed in this environment. |
| Official OpenAI API or Sign in with ChatGPT as a generic API credential | Not implemented. A ChatGPT subscription is never used as a generic API key. Codex access stays inside the official app-server runtime. |

## Known limitations and technical debt

- **Buffered streaming for Gemini agentic requests.** The adapter uses non-streaming `generateContent` and emits the result as one burst (`x-gemrouter-streaming-mode: buffered`). Native `streamGenerateContent` with function calls is not implemented.
- **In-memory state.** The continuation store (Gemini signatures) and bridge sessions do not survive a restart. Gemini conversations that continue after a restart may end with `gemini_thought_signature_missing`. Bridge turns that were suspended during a restart get `409` or `404`. A new user message starts a fresh thread with the history injected.
- **Advisory parameters.** `parallel_tool_calls:false` on backends without that control, `tool_result.is_error` on OpenAI-compatible and Ollama backends, and `reasoning_effort` on models without declared efforts are reported, not enforced.
- **Bridge batch window.** Parallel siblings are grouped by a short quiet window. A late sibling is delivered in the next response, which stays correct but costs an extra round trip.
- **Bridge history fingerprint.** It ignores assistant prose and system or developer text. A harness that rewrites earlier user messages or tool ids mid-turn gets `bridge_history_mismatch`.
- **Responses output.** The `opaque` output item type exists, but no adapter currently returns reasoning items. Responses `include: ["reasoning.encrypted_content"]` is accepted and reported as ignored.
- **Usage.** Usage is upstream-measured where the provider reports it. Otherwise it is estimated (`source: estimated` internally). The Chat and Responses wire formats cannot mark estimates.
- **Duplicate shapes.** The legacy text path and the agentic path both serialize Chat and Responses objects. Consolidating them would remove that duplication but needs a careful migration of legacy behaviour.
- **Client-reported tool latency.** The dashboard shows the bridge's issue-to-result latency as a proxy. Stateless adapters have no per-call timing.
