# Agentic gateway: repository audit and roadmap

This audit was made on 2026-12-06 from commit `2f6b512`, before the agentic gateway was added. The source code was treated as the source of truth.

## Findings

### Explicit tool-calling restrictions

| Location | Restriction |
| --- | --- |
| `src/lib/openai.ts` `parseChatCompletionsRequest` / `parseResponsesRequest` | Any non-empty `tools` failed with `Tool calling is not supported on this router surface`. |
| `src/codex/request.ts` | `tools` or a `tool_choice` other than `none` failed with `Codex inference does not expose tools`. |
| `src/codex/runtime.ts` | Mode A started `thread/start` with `dynamicTools: []` and a restricted config (shell, apply_patch, unified exec, JS REPL, browser, computer use, connectors, multi-agent, hooks, skills, image tools and web search disabled). Every server request was refused and the inference rejected. Item types other than `userMessage`, `agentMessage`, `reasoning` and `contextCompaction` aborted the turn. |

### Message roles and content types

- `LLMMessage` is `{role: system|user|assistant, content: string, images?}`. `developer` is folded into `system`. There is no `tool` role, no tool calls, no tool results and no opaque continuation.
- Content parts: text and `image_url` / `input_image`. Any other part type throws.
- Legacy `/v1/responses` maps every input item to role and content. Typed items (`function_call` and the rest) are rejected indirectly through role and content parsing. **`previous_response_id` is silently ignored**, which the documentation does not mention. The response always reports `tools: []` and `parallel_tool_calls: false`.
- `LLMResponse.finishReason` has no `tool_calls`.

### Provider protocol limitations

- **Gemini:** `buildGeminiGenerationBody` builds text-only `contents`. Function declarations, function calls and responses, `toolConfig` and thought signatures are absent. Chat streaming is buffered.
- **NVIDIA:** OpenAI-compatible upstream, but `toOpenAiMessages` sends text only. The router can *hedge* (race) a parallel NVIDIA attempt against Gemini. That is fine for text and unsafe for tool calls, because two attempts would produce duplicate, ambiguous calls.
- **Ollama:** an inventory-driven router plus a local vision and embeddings client. No tools are sent.
- **Codex:** one inference per runtime at a time (`generating` flag). Buffered streaming. The runtime version is pinned to `0.159.3`, while the development machine has CLI `0.174.0`.

### Streaming

Chat SSE uses `llm.streamChat`. Gemini and Codex deliver buffered text (`bufferedStream`). The documentation says so. Usage is estimated from text length for everything except Codex.

### Sessions and accounts

Codex accounts are `account-1` to `account-3`, each with its own private `CODEX_HOME` and runtime. App pinning and account fallback are on quota depletion only. Text sessions are keyed by `sessionNamespace` and are not stateful for tools.

### Security boundaries already in place, all preserved

These boundaries were kept:

- Per-app keys stored as SHA-256 hashes, origin allowlists, per-minute rate limits and concurrency slots.
- Admin cookie sessions with CSRF for mutations.
- Credentials never logged in admission audits.
- The Codex private profile validated outside application and backup trees, with no symlinks and mode `0700`.
- A minimal child environment for Codex, and the restricted config verified through `config/read`.

### Tests

The suite had 219 passing tests: unit tests, plus HTTP fixtures that spawn the router with mocked Gemini and NVIDIA upstreams and a Codex stdio fixture. There was no tool-calling coverage.

### Documentation compared with code

- `docs/api.md` correctly documents tool rejection and buffered streaming.
- `previous_response_id` being ignored is undocumented. The legacy Responses output echoing `tools: []` is likewise undocumented.
- `docs/architecture-workflow.md` is in Italian and accurate at the level it describes.

### Breaking-change risks identified

- Changing the legacy text path would alter behaviour that existing apps rely on: Gemini scheduler fallback, NVIDIA hedging and usage estimation.
- Raising the body limit globally would widen the attack surface for text clients.
- Silently ignoring parameters would hide behaviour changes.

## Decisions taken

A separate agentic subsystem (`src/agentic/`) is selected only for tool traffic or for models only it serves. Minimal, additive hooks were added to `src/llm/types.ts` (`agenticBody`, `rawParts`, `rawFinishReason`), the Gemini client, `CodexRuntime` (bridge mode), `CodexAccounts`, `AppStore` (the `agentic` policy), `src/index.ts` (routes) and the dashboard. See [ADR 0001](../adr/0001-canonical-agentic-protocol.md) and [ADR 0002](../adr/0002-codex-dynamic-tool-bridge.md).

## Roadmap and status

| Phase | Scope | Status |
| --- | --- | --- |
| 0 | Audit; pinned Codex schema inspection; dynamic tools lifecycle proof of concept | Done. The lifecycle was proven with protocol fixtures, not live. |
| 1 | Canonical protocol, validation, assembler and stream events | Done |
| 2 | Chat Completions tools; Gemini, NVIDIA, Ollama and generic OpenAI-compatible adapters; capability-aware router | Done. Live upstreams are untested; see the compatibility report. |
| 3 | Responses tools: function, custom and namespace items, lifecycle events | Done. Verified with Codex CLI 0.174.0. |
| 4 | Codex dynamic tool bridge: sessions, correlation, cancellation, expiry | Done and experimental. Not validated against a live account. |
| 5 | Anthropic Messages adapter; native streaming for declared upstreams | Done. Gemini streaming in the agentic path stays buffered. Claude Code itself is untested. |
| 6 | Dashboard section, kill switches, retention policy, documentation | Done |
| Next | Live validation of Mode B; real Claude Code, OpenCode and Cline runs; native Gemini streaming for tool calls; a persistent continuation store; an OpenAI Responses upstream adapter (keeps reasoning items); tool-call latency reported by clients; Mode C design | Open |
