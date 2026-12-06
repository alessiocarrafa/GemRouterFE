/**
 * Canonical, provider-independent agentic protocol.
 *
 * Every surface adapter (Chat Completions, Responses, Anthropic Messages) parses
 * into these types and every provider adapter consumes them. Nothing here is
 * string-flattened: tool calls, tool results and opaque provider continuation
 * data keep their identity end to end. See docs/adr/0001-canonical-agentic-protocol.md.
 */

export type JsonValue = null | boolean | number | string | JsonValue[] | { [key: string]: JsonValue };
export type JsonSchema = Record<string, unknown>;

/** Opaque, provider-scoped continuation data. Never interpreted outside its provider adapter. */
export interface ProviderMetadata {
  /** Gemini `thoughtSignature` attached to a functionCall part. */
  geminiThoughtSignature?: string;
  /** Upstream tool call id when the provider issued one distinct from the gateway id. */
  upstreamCallId?: string;
}

export type ContentPart =
  | { type: 'text'; text: string }
  | {
    type: 'image';
    source: { kind: 'base64'; mediaType: string; data: string } | { kind: 'url'; url: string };
    detail?: 'auto' | 'low' | 'high';
  };

export type MessageRole = 'system' | 'developer' | 'user' | 'assistant';

export interface MessageItem {
  type: 'message';
  role: MessageRole;
  content: ContentPart[];
}

export type ToolKind = 'function' | 'custom';

export interface ToolCall {
  /** Stable identifier the client echoes back with the result. */
  id: string;
  kind: ToolKind;
  name: string;
  /** Responses API tool namespace (function tools only). */
  namespace?: string;
  /** Function tools: the raw JSON argument string. Custom tools: free-form input text. */
  input: string;
  providerMetadata?: ProviderMetadata;
}

export interface ToolCallItem {
  type: 'tool_call';
  call: ToolCall;
}

export type ToolResultContent =
  | { type: 'text'; text: string }
  | { type: 'image'; mediaType: string; data: string };

export interface ToolResultItem {
  type: 'tool_result';
  callId: string;
  kind: ToolKind;
  /** `error` when the harness reported a failed execution (Anthropic `is_error`, Codex `success:false`). */
  status: 'success' | 'error';
  content: ToolResultContent[];
}

/**
 * Provider-issued opaque reasoning/continuation item (e.g. Responses `reasoning` with
 * `encrypted_content`). Forwarded verbatim only to the provider family that issued it.
 */
export interface OpaqueItem {
  type: 'opaque';
  provider: string;
  payload: JsonValue;
}

export type CanonicalItem = MessageItem | ToolCallItem | ToolResultItem | OpaqueItem;

export interface FunctionTool {
  type: 'function';
  name: string;
  /** Responses API `namespace` grouping; providers without namespaces see `qualifiedToolName`. */
  namespace?: string;
  namespaceDescription?: string;
  description?: string;
  parameters: JsonSchema;
  strict: boolean;
}

export interface CustomTool {
  type: 'custom';
  name: string;
  description?: string;
  /** Absent or `text` means unconstrained free-form input. */
  format?: { type: 'text' } | { type: 'grammar'; syntax: 'lark' | 'regex'; definition: string };
}

export type CanonicalTool = FunctionTool | CustomTool;

export type ToolChoice =
  | { type: 'auto' }
  | { type: 'none' }
  | { type: 'required' }
  | { type: 'tool'; name: string };

export type ResponseFormat =
  | { type: 'text' }
  | { type: 'json_object' }
  | { type: 'json_schema'; name: string; schema: JsonSchema; strict: boolean };

export type Surface = 'chat' | 'responses' | 'messages';

export interface CanonicalRequest {
  model: string;
  items: CanonicalItem[];
  tools: CanonicalTool[];
  toolChoice: ToolChoice;
  /** Client preference. Providers that cannot enforce `false` report it in `ignoredParameters`. */
  parallelToolCalls: boolean;
  maxOutputTokens?: number;
  temperature?: number;
  topP?: number;
  stop?: string[];
  responseFormat?: ResponseFormat;
  reasoningEffort?: string;
  stream: boolean;
  user?: string;
  surface: Surface;
  /** Responses API `previous_response_id`; only stateful providers can honour it. */
  previousResponseId?: string;
}

export type FinishReason = 'stop' | 'length' | 'tool_calls' | 'content_filter';

export interface CanonicalUsage {
  inputTokens: number;
  outputTokens: number;
  totalTokens: number;
  cachedInputTokens?: number;
  reasoningTokens?: number;
  source: 'upstream' | 'estimated';
}

export type OutputItem =
  | { type: 'message'; id: string; text: string }
  | { type: 'tool_call'; id: string; call: ToolCall }
  | { type: 'opaque'; id: string; provider: string; payload: JsonValue };

export interface CanonicalResponse {
  id: string;
  model: string;
  provider: string;
  createdAt: number;
  output: OutputItem[];
  status: 'completed' | 'incomplete';
  finishReason: FinishReason;
  usage?: CanonicalUsage;
  /** Parameters accepted but not enforceable by the serving provider. */
  ignoredParameters: string[];
  /** Streaming fidelity of the serving provider. */
  streamingMode: 'native' | 'buffered';
}

/**
 * Canonical streaming events. Output indices are assigned by ResponseAssembler and are
 * stable for the lifetime of a response. `response.completed` is only emitted after the
 * upstream operation actually finished.
 */
export type CanonicalStreamEvent =
  | { type: 'response.created'; id: string; model: string; provider: string; createdAt: number }
  | { type: 'output_item.added'; outputIndex: number; item: { type: 'message'; id: string } | { type: 'tool_call'; id: string; kind: ToolKind; name: string; namespace?: string } | { type: 'opaque'; id: string; provider: string } }
  | { type: 'text.delta'; outputIndex: number; delta: string }
  | { type: 'text.done'; outputIndex: number; text: string }
  | { type: 'tool_call.input.delta'; outputIndex: number; callId: string; delta: string }
  | { type: 'tool_call.done'; outputIndex: number; call: ToolCall }
  | { type: 'output_item.done'; outputIndex: number; item: OutputItem }
  | { type: 'usage'; usage: CanonicalUsage }
  | { type: 'response.completed'; response: CanonicalResponse }
  | { type: 'response.failed'; error: { code: string; message: string; statusCode: number } };

/** Wire name for providers without tool namespaces: `namespace__name`. */
export function qualifiedToolName(tool: { name: string; namespace?: string }): string {
  return tool.namespace ? `${tool.namespace}__${tool.name}` : tool.name;
}

/** Description for providers without namespaces: the namespace description is kept as guidance. */
export function flatToolDescription(tool: CanonicalTool): string | undefined {
  if (tool.type !== 'function' || !tool.namespaceDescription) return tool.description;
  return tool.description ? `${tool.namespaceDescription}\n\n${tool.description}` : tool.namespaceDescription;
}

export function textOf(parts: ContentPart[]): string {
  return parts.filter((part): part is { type: 'text'; text: string } => part.type === 'text').map((part) => part.text).join('\n');
}

export function toolResultText(content: ToolResultContent[]): string {
  return content.filter((part): part is { type: 'text'; text: string } => part.type === 'text').map((part) => part.text).join('\n');
}

export function requestHasToolTraffic(request: Pick<CanonicalRequest, 'items' | 'tools'>): boolean {
  return request.tools.length > 0 || request.items.some((item) => item.type === 'tool_call' || item.type === 'tool_result');
}
