# Agentic gateway: tool calling for external agent harnesses

GemRouter can transport tool-calling conversations between external agent harnesses and tool-capable models. Examples of harnesses are Codex CLI, Claude Code, OpenCode, Cline, Aider and LangChain. **Tools always run in the harness.** The gateway handles protocol translation, routing, authentication, limits and audit. It never executes a tool, and declaring a tool named `shell`, `bash`, `read_file` or `apply_patch` grants the gateway nothing.

The feature is off by default. Plain text requests keep their existing path and behaviour. [Design: canonical protocol](adr/0001-canonical-agentic-protocol.md) · [Design: Codex bridge](adr/0002-codex-dynamic-tool-bridge.md) · [Security](agentic/security.md) · [Compatibility report](agentic/compatibility.md)

## Enable it

1. Set `GEMROUTER_AGENTIC_ENABLED=true`. For the Anthropic surface, also set `GEMROUTER_AGENTIC_ANTHROPIC_ENABLED=true`.
2. Declare tool-capable models. GemRouter never assumes a backend supports tools.
   - **Gemini:** set `GEMROUTER_AGENTIC_GEMINI_MODELS=gemini-3.8-flash,...`. These use native `generateContent` function calling through the existing key pool and quota ledger.
   - **NVIDIA NIM:** set `GEMROUTER_NVIDIA_TOOL_MODELS=<upstream ids you validated>`.
   - **OpenAI-compatible or Ollama servers** (vLLM, llama.cpp, LM Studio, LocalAI, Strata LLM and similar): declare them in `GEMROUTER_AGENTIC_PROVIDERS_PATH` (a JSON file) or inline in `GEMROUTER_AGENTIC_PROVIDERS`.
   - **Codex Mode B:** set `GEMROUTER_CODEX_BRIDGE_ENABLED=true`. It requires `GEMROUTER_CODEX_ENABLED=true`. This mode is experimental; read the [ADR](adr/0002-codex-dynamic-tool-bridge.md) first.
3. Grant the app. Agentic access is denied until an app has an `agentic` policy:

```bash
curl -fsS -X PUT "$GEMROUTER_URL/admin/apps/$APP_ID" \
  -H "Authorization: Bearer $GEMROUTER_ADMIN_TOKEN" -H "Content-Type: application/json" \
  -d '{"agentic":{"enabled":true,"providers":["vllm","gemini-api"],"toolAllowlist":[],"codexBridge":false,"messagesSurface":true,
       "maxToolsPerRequest":64,"maxToolCallsPerResponse":16}}'
```

| Policy field | Meaning |
| --- | --- |
| `enabled` | Master switch for tool traffic for this app. |
| `providers` | Agentic adapters the app may use: `gemini-api`, `nvidia` or a declared provider id. An empty list allows none. Codex is controlled by `codexBridge` together with the existing `codexEnabled` grant. |
| `toolAllowlist` | Exact names or `prefix*`. When empty, any valid tool name is accepted. |
| `maxToolsPerRequest`, `maxToolCallsPerResponse` | These can only tighten the gateway limits. |
| `codexBridge` | Allows Mode B for Codex models. |
| `messagesSurface` | Allows `/v1/messages`. |

The app must also be granted the model ids, as for text. Send `"agentic": null` to remove all grants.

Operators can switch tool calling, `/v1/messages` and the Codex bridge off at runtime from the dashboard (**ADM.04A Agentic Gateway**) or with `POST /admin/agentic/settings {"enabled":false}`. Runtime switches can only narrow what the environment allows.

### Declaring OpenAI-compatible and Ollama backends

```json
[
  { "id": "vllm", "label": "vLLM coder", "kind": "openai-chat", "baseUrl": "http://127.0.0.1:8000/v1", "apiKeyEnv": "VLLM_API_KEY",
    "timeoutMs": 300000, "maxConcurrency": 4,
    "capabilities": { "functionTools": true, "parallelToolCalls": true, "toolChoiceRequired": true, "toolChoiceNamed": true,
                      "streaming": "native", "streamingToolArguments": true },
    "models": [ { "id": "qwen3-coder", "upstreamId": "Qwen/Qwen3-Coder-30B-A3B-Instruct" },
                { "id": "tiny", "capabilities": { "functionTools": false } } ] },
  { "id": "local", "kind": "ollama", "baseUrl": "http://127.0.0.1:11434",
    "capabilities": { "functionTools": true, "streaming": "native" }, "models": [ { "id": "qwen3:14b" } ] }
]
```

Public model ids are `<provider>/<model>` (for example `vllm/qwen3-coder`) unless a model sets `publicId`. Keys come from `apiKeyEnv` only. Inline keys and credentials in URLs are rejected at startup. Capabilities that are not declared stay false. To confirm what a model really does, run one tool request against it and inspect `x-gemrouter-backend-model` and the returned `tool_calls`.

## Client surfaces

| Route | Wire format | Tool features |
| --- | --- | --- |
| `POST /v1/chat/completions` | OpenAI Chat Completions | `tools` (function and custom), `tool_choice`, `parallel_tool_calls`, assistant `tool_calls`, `role:"tool"` with `tool_call_id`, `finish_reason:"tool_calls"`, streamed `delta.tool_calls` |
| `POST /v1/responses` | OpenAI Responses | `function`, `custom` and `namespace` tools. Input items `message`, `function_call`, `function_call_output`, `custom_tool_call`, `custom_tool_call_output` and `reasoning` (opaque). Lifecycle events from `response.created` through `response.completed`, `response.incomplete` or `response.failed` |
| `POST /v1/messages` | Anthropic Messages | `tools`, `tool_choice` (`auto`, `any`, `tool`, `none`, `disable_parallel_tool_use`), `tool_use` and `tool_result` (`is_error`), streamed `content_block_*` with `input_json_delta` |
| `POST /v1/messages/count_tokens` | Anthropic | Local **estimate** of `input_tokens` |
| `GET /v1/agentic/models` | GemRouter | Capability matrix filtered to the app |
| `GET /v1/agentic/sessions`, `DELETE /v1/agentic/sessions/:id` | GemRouter | List or cancel the app's own Codex bridge sessions |

The gateway routes a Chat or Responses request to the agentic path when the request declares tools or carries tool calls or results. It also does so when the request names a model that only an agentic adapter serves. Otherwise the legacy text path is used unchanged.

**Response headers:**

| Header | Content |
| --- | --- |
| `x-gemrouter-backend` | Adapter id |
| `x-gemrouter-backend-model` | Upstream model id |
| `x-gemrouter-ignored-parameters` | Accepted but not enforceable, for example `parallel_tool_calls`, `tool_result.is_error` or `reasoning_effort` |
| `x-gemrouter-fallback-reason` | `agentic_fallback_from:<model>` |
| `x-gemrouter-streaming-mode` | `native` or `buffered` |

**Continuation is stateless.** Send the full conversation on every request. The gateway stores provider-only continuation data in a per-app memory store keyed by the call ids it minted. That data covers Gemini thought signatures and Gemini call ids, and lasts 6 hours. `previous_response_id`, `item_reference`, `conversation` and `background` are rejected explicitly.

## Capability matrix (default adapters)

| Adapter | Function tools | Custom tools | Parallel calls | `parallel_tool_calls:false` | Forced and named `tool_choice` | Strict schemas | Structured output | Vision | Tool-result images | Tool error flag | Streaming |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gemini-api` | yes | no | yes | advisory | yes / yes | gateway-validated | no | yes (inline base64) | no | yes (`error` key) | buffered |
| `nvidia` (preset) | yes | no | yes | advisory | yes / yes | gateway-validated | no | no | no | advisory | native, argument deltas |
| Declared `openai-chat` | declared | declared | declared | declared | declared | declared or gateway | declared | declared | no | advisory | declared |
| Declared `ollama` | declared | no | as returned | advisory | **no** (rejected) | gateway-validated | declared | declared (base64) | no | advisory | native NDJSON, whole calls |
| `codex-bridge` (Mode B) | yes | no | yes | advisory | no / no | gateway-validated | no | no | yes (data URL) | yes (`success:false`) | native text, whole calls |

*Advisory* means the parameter is accepted and reported in `x-gemrouter-ignored-parameters`, not enforced. *Gateway-validated* means that for a tool marked `strict`, the gateway checks the model's arguments against the JSON Schema. A violation becomes `502 upstream_tool_arguments_invalid` instead of being forwarded. The schema validator supports `type`, `enum`, `const`, `required`, `properties`, `additionalProperties`, `items`, `anyOf`, `oneOf`, `allOf`, local `$ref`, string length, bounded `pattern`, numeric bounds and array bounds. Other keywords are ignored.

`GET /admin/agentic` and the dashboard show the live matrix and per-adapter counters.

## Routing rules

- The requested model must be served by an agentic adapter, the app must be granted both the model and the adapter, and the model must satisfy every requirement of the request. Otherwise the request fails with `404 model_not_agentic`, `403 model_not_allowed`, `403 provider_not_allowed` or `400 capability_unsupported`. A tool request is never downgraded to a text-only model.
- Fallback uses `GEMROUTER_AGENTIC_FALLBACK_MODELS`, in order. It happens only after a retryable failure (429, 5xx, unreachable), only before any output reached the client, only to models that satisfy the same requirements, and only when the conversation has no tool history. The Codex bridge never falls back.
- The agentic router never hedges. Parallel duplicate attempts would produce ambiguous duplicate tool calls.

## Harness configuration

Replace `$GEMROUTER_URL` and `$GEMROUTER_APP_KEY`. The compatibility report lists what has been verified.

**Codex CLI** (verified with 0.174.0 against a scripted model): add this to `~/.codex/config.toml`, or use a separate `CODEX_HOME`:

```toml
model = "vllm/qwen3-coder"
model_provider = "gemrouter"
web_search = "disabled"

[model_providers.gemrouter]
name = "GemRouter"
base_url = "http://127.0.0.1:4024/v1"
env_key = "GEMROUTER_APP_KEY"
wire_api = "responses"
```

Codex declares `exec_command`, `write_stdin`, `request_user_input`, `view_image`, goal tools and a `multi_agent_v1` namespace. Grant enough tools in `toolAllowlist`, or leave it empty. An unknown model id makes Codex print `Model metadata ... not found`. This warning is harmless.

**Claude Code** (protocol-tested with fixtures; the real CLI is untested):

```bash
export ANTHROPIC_BASE_URL="$GEMROUTER_URL"
export ANTHROPIC_AUTH_TOKEN="$GEMROUTER_APP_KEY"
export ANTHROPIC_MODEL="vllm/qwen3-coder"
export ANTHROPIC_SMALL_FAST_MODEL="vllm/qwen3-coder"
```

The app needs `messagesSurface: true`. Thinking blocks, server tools and `document` blocks are rejected explicitly. The `thinking` parameter is ignored and reported.

**OpenCode, Cline, Roo Code, Aider, LangChain and other OpenAI-compatible clients** (untested): use base URL `$GEMROUTER_URL/v1`, the app key as API key and the public model id. For example, OpenCode uses `"provider": {"gemrouter": {"npm": "@ai-sdk/openai-compatible", "options": {"baseURL": "http://127.0.0.1:4024/v1"}, "models": {"vllm/qwen3-coder": {}}}}`. Aider uses `--openai-api-base $GEMROUTER_URL/v1 --model openai/vllm/qwen3-coder`. LangChain uses `ChatOpenAI(base_url=..., api_key=..., model=...).bind_tools(...)`.

To check a harness locally without credentials, run `node --import tsx scripts/agentic-harness-probe.ts <dir>`. It starts an isolated gateway with a scripted model that drives a shell-tool repair plan and logs every upstream request.

## Migration

- Nothing changes for existing apps. Text requests keep their path, headers, usage accounting and fallback behaviour.
- Tool requests previously failed with `400` and the message `Tool calling is not supported on this router surface`. With the gateway disabled, they now fail with `400 tool_calling_disabled`. With the gateway enabled, an app without a grant gets `403 agentic_not_enabled`. Update clients that matched on the old message.
- `POST /v1/chat/completions`, `/chat/completions`, `/v1/responses` and `/v1/messages` accept bodies up to `GEMROUTER_AGENTIC_MAX_BODY_BYTES` (16 MiB by default), but only when the gateway is enabled. Otherwise Fastify's 1 MiB default still applies.
- Interaction telemetry for agentic requests stores a structural summary by default (`GEMROUTER_AGENTIC_LOG_CONTENT=none`). Set `redacted` or `full` only when retaining source code and documents is acceptable.

## Error codes (agentic)

| Status | Codes |
| --- | --- |
| 400 | `tool_calling_disabled`, `invalid_tool_name`, `invalid_tool_schema`, `tool_schema_too_large`, `duplicate_tool_name`, `unknown_tool_choice`, `unknown_tool_call_id`, `duplicate_tool_result`, `tool_result_kind_mismatch`, `capability_unsupported`, `unsupported_builtin_tool`, `unsupported_input_item`, `unsupported_content_block`, `legacy_functions_unsupported`, `tool_results_incomplete`, `bridge_nothing_to_continue`, `unanswered_tool_call` |
| 403 | `agentic_not_enabled`, `provider_not_allowed`, `model_not_allowed`, `tool_not_allowed`, `too_many_tools`, `surface_not_enabled` |
| 404 | `model_not_agentic`, `bridge_session_not_found` |
| 409 | `tool_result_already_submitted`, `bridge_history_mismatch`, `bridge_tools_changed`, `bridge_model_changed`, `bridge_session_busy`, `bridge_turn_closed`, `tool_result_out_of_order` |
| 413 | Body over the configured limit |
| 429 | `upstream_rate_limited`, `provider_concurrency_exhausted`, `bridge_capacity_exhausted`, `bridge_app_session_limit`, `codex_quota_depleted` |
| 502 / 503 / 504 | `upstream_*` (including `upstream_undeclared_tool`, `upstream_tool_arguments_invalid` and `upstream_incomplete_stream`), `gemini_thought_signature_missing` (400), `codex_*`, `upstream_timeout` |

After a streamed response has started, a failure arrives in the surface's own error event. For Chat Completions that is an error chunk without `[DONE]`. Responses sends `response.failed`, and Messages sends `event: error`. A stream never ends with a success event unless the upstream finished.
