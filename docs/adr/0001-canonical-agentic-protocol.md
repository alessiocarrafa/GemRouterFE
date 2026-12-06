# ADR 0001: Canonical agentic protocol

- Status: accepted (implemented in `src/agentic/`)
- Date: 2026-12-06

## Context

GemRouter's inference contract was string-based. `LLMMessage` carries `role` and `content`. Only `system`, `user` and `assistant` exist, and `developer` is folded into `system`. `LLMResponse` carries text and a finish reason limited to `stop | length | content_filter`. `src/lib/openai.ts` rejected every non-empty `tools` array, and `src/codex/request.ts` rejected tools for Codex. Streaming is buffered for Gemini and Codex.

External harnesses (Codex CLI, Claude Code, OpenCode, Cline, Aider, LangChain) need structured tool definitions, tool calls with stable ids, tool results, multiple calls per response and streamed argument deltas. They also use three wire formats: Chat Completions, Responses and Anthropic Messages.

Extending `LLMMessage` in place would have touched every provider. That includes the Gemini scheduler, NVIDIA hedging and Ollama inventory routing. It would also risk regressions for existing text clients.

## Decision

1. **A separate, provider-independent canonical model** lives in `src/agentic/protocol.ts`:
   - The conversation is an ordered list of items: `message` (role `system | developer | user | assistant`, text and image parts), `tool_call`, `tool_result` (`success | error`, text and image content) and `opaque` (provider-owned continuation such as Responses `reasoning` items).
   - Tools are `function` (JSON Schema parameters, `strict`, optional Responses `namespace`) or `custom` (free-form input, optional grammar).
   - `tool_choice` is `auto | none | required | {tool}`. `parallel_tool_calls` is kept as a client preference.
   - Responses have output items `message | tool_call | opaque`, a finish reason (`stop | length | tool_calls | content_filter`), `completed | incomplete`, usage with cached and reasoning tokens and its source (`upstream | estimated`), `ignoredParameters` and `streamingMode`.
   - Streaming events form a discriminated union: `response.created`, `output_item.added/done`, `text.delta/done`, `tool_call.input.delta`, `tool_call.done`, `usage`, `response.completed` and `response.failed`.
2. **One assembler** (`ResponseAssembler`) is the only way providers emit events. It assigns output indices and mints unguessable gateway call ids (`call_` + 128 random bits). It maps flattened namespaced names back. When the response closes, it validates tool names against the declared tools and enforces the per-response tool-call limit. It also validates strict-schema arguments. `response.completed` is emitted only after the upstream finished.
3. **Surface adapters** (`adapters/chat.ts`, `adapters/responses.ts`, `adapters/anthropic.ts`) are pure parse and serialize functions plus stream encoders. They raise `AgenticError` with a stable code for anything they cannot express faithfully. They never approximate.
4. **Text-only traffic keeps the legacy path.** A request switches to the agentic gateway only when it carries tool traffic or names a model reachable only through an agentic adapter. Existing request and response shapes, headers and fallback behaviour are unchanged for everything else.
5. **Provider-specific continuation stays opaque.** Gemini thought signatures and Gemini function-call ids are kept in a bounded, per-app `ContinuationStore` keyed by gateway call id. They are restored when a stateless client echoes only `{id, name, arguments}`. Opaque items are forwarded only to the provider family that issued them. Gateway-generated text never exposes reasoning parts.

## Consequences

- Translation is explicit per surface and per provider, and the tests cover it (`tests/agentic-protocol.test.ts`, `tests/agentic-providers.test.ts`).
- Responses `namespace` tools, which Codex CLI 0.174 sends, are native on the Responses surface and on the Codex bridge. Providers without namespaces see `namespace__name`. The assembler maps that back.
- A provider can accept some parameters without being able to enforce them. Examples are `parallel_tool_calls: false` and Anthropic `is_error` on OpenAI-compatible backends. They are reported in `x-gemrouter-ignored-parameters` and never dropped silently. Capabilities a request cannot do without are hard requirements and produce `capability_unsupported`. Examples are function tools, custom tools, forced tool choice, vision, tool-result images and structured outputs.
- Two code paths exist for text. The legacy path keeps its semantics (Gemini scheduler, NVIDIA hedging, Ollama inventory). The agentic path never hedges, because duplicate tool calls would be ambiguous. It falls back only before output and only without tool history.

## Alternatives considered

- **Extending `LLMMessage` and the existing router.** Rejected. It would have changed provider behaviour that existing text applications depend on, and the router's parallel NVIDIA hedging is unsafe for tool calls.
- **Prompt-based tool emulation for text-only providers.** Rejected by requirement. Text-only models are never offered as tool-capable.
- **Adopting a third-party gateway library** (for example a LiteLLM-style translation layer). Rejected. It would add a Python or large dependency, it cannot reuse GemRouter's key pool, quota ledger or app policy, and protocol fidelity, such as Responses namespaces and Codex dynamic tools, would be harder to control. The implementation adds no new runtime dependency.
