import { randomBytes } from 'node:crypto';

import { AgenticError } from './errors.js';
import { qualifiedToolName } from './protocol.js';
import type {
  CanonicalResponse,
  CanonicalStreamEvent,
  CanonicalTool,
  CanonicalUsage,
  FinishReason,
  JsonValue,
  OutputItem,
  ProviderMetadata,
  ToolCall,
  ToolKind,
} from './protocol.js';
import { checkFunctionArguments, type AgenticLimits } from './validation.js';

export function mintId(prefix: string): string {
  return `${prefix}_${randomBytes(16).toString('hex')}`;
}

interface OpenToolCall {
  outputIndex: number;
  call: ToolCall;
}

/**
 * Turns provider-specific upstream fragments into the canonical event sequence and the
 * final CanonicalResponse. Every provider adapter drives one of these so all surfaces
 * observe identical ordering, ids and validation.
 */
export class ResponseAssembler {
  readonly id: string;
  readonly createdAt = Math.floor(Date.now() / 1000);
  private readonly pending: CanonicalStreamEvent[] = [];
  private readonly output: OutputItem[] = [];
  private openText: { outputIndex: number; id: string; text: string } | null = null;
  private readonly openCalls = new Map<string, OpenToolCall>();
  private readonly toolsByName: Map<string, CanonicalTool>;
  private toolCallCount = 0;
  private finished = false;
  private usage: CanonicalUsage | undefined;

  constructor(private readonly options: {
    model: string;
    provider: string;
    tools: CanonicalTool[];
    limits: AgenticLimits;
    streamingMode: 'native' | 'buffered';
    ignoredParameters?: string[];
    responseId?: string;
  }) {
    this.id = options.responseId ?? mintId('resp');
    this.toolsByName = new Map(options.tools.map((tool) => [qualifiedToolName(tool), tool]));
    this.pending.push({ type: 'response.created', id: this.id, model: options.model, provider: options.provider, createdAt: this.createdAt });
  }

  /** Events produced since the previous drain, in order. */
  drain(): CanonicalStreamEvent[] {
    return this.pending.splice(0, this.pending.length);
  }

  textDelta(delta: string): void {
    if (this.finished || !delta) return;
    if (!this.openText) {
      const id = mintId('msg');
      this.openText = { outputIndex: this.output.length, id, text: '' };
      this.output.push({ type: 'message', id, text: '' });
      this.pending.push({ type: 'output_item.added', outputIndex: this.openText.outputIndex, item: { type: 'message', id } });
    }
    this.openText.text += delta;
    this.pending.push({ type: 'text.delta', outputIndex: this.openText.outputIndex, delta });
  }

  private closeText(): void {
    const open = this.openText;
    if (!open) return;
    this.openText = null;
    const item: OutputItem = { type: 'message', id: open.id, text: open.text };
    this.output[open.outputIndex] = item;
    this.pending.push({ type: 'text.done', outputIndex: open.outputIndex, text: open.text });
    this.pending.push({ type: 'output_item.done', outputIndex: open.outputIndex, item });
  }

  /**
   * Opens a tool call. `key` is the provider's correlation handle (stream index or
   * upstream id). The gateway always mints its own unguessable call id.
   */
  toolCallBegin(key: string, info: { kind: ToolKind; name: string; metadata?: ProviderMetadata; callId?: string }): string {
    if (this.finished) throw new AgenticError('upstream_protocol_error', 'Tool call after response end.', 502);
    if (this.openCalls.has(key)) throw new AgenticError('upstream_protocol_error', 'Duplicate upstream tool call handle.', 502);
    this.toolCallCount += 1;
    if (this.toolCallCount > this.options.limits.maxToolCallsPerResponse) {
      throw new AgenticError('too_many_tool_calls', `The model requested more than ${this.options.limits.maxToolCallsPerResponse} tool calls in one response.`, 502);
    }
    this.closeText();
    // Providers see `namespace__name`; clients get the declared namespace and name back.
    const declared = this.toolsByName.get(info.name);
    const namespace = declared?.type === 'function' ? declared.namespace : undefined;
    const call: ToolCall = { id: info.callId ?? mintId('call'), kind: info.kind, name: namespace ? declared!.name : info.name, input: '',
      ...(namespace ? { namespace } : {}), ...(info.metadata ? { providerMetadata: { ...info.metadata } } : {}) };
    const outputIndex = this.output.length;
    this.output.push({ type: 'tool_call', id: call.id, call });
    this.openCalls.set(key, { outputIndex, call });
    this.pending.push({ type: 'output_item.added', outputIndex, item: { type: 'tool_call', id: call.id, kind: call.kind, name: call.name, ...(namespace ? { namespace } : {}) } });
    return call.id;
  }

  hasToolCall(key: string): boolean { return this.openCalls.has(key); }

  toolCallInputDelta(key: string, delta: string): void {
    const open = this.openCalls.get(key);
    if (!open) throw new AgenticError('upstream_protocol_error', 'Tool argument delta for unknown call.', 502);
    if (!delta) return;
    open.call.input += delta;
    this.pending.push({ type: 'tool_call.input.delta', outputIndex: open.outputIndex, callId: open.call.id, delta });
  }

  toolCallMetadata(key: string, metadata: ProviderMetadata): void {
    const open = this.openCalls.get(key);
    if (!open) return;
    open.call.providerMetadata = { ...open.call.providerMetadata, ...metadata };
  }

  /** Convenience for providers that deliver complete calls (Gemini, Ollama, buffered upstreams). */
  completeToolCall(info: { kind: ToolKind; name: string; input: string; metadata?: ProviderMetadata; callId?: string }): string {
    const key = `complete:${this.toolCallCount}:${info.name}`;
    const id = this.toolCallBegin(key, info);
    this.toolCallInputDelta(key, info.input);
    return id;
  }

  opaque(provider: string, payload: JsonValue): void {
    this.closeText();
    const id = mintId('rs');
    const item: OutputItem = { type: 'opaque', id, provider, payload };
    const outputIndex = this.output.length;
    this.output.push(item);
    this.pending.push({ type: 'output_item.added', outputIndex, item: { type: 'opaque', id, provider } });
    this.pending.push({ type: 'output_item.done', outputIndex, item });
  }

  setUsage(usage: CanonicalUsage): void {
    this.usage = usage;
  }

  private closeCalls(): void {
    const ordered = [...this.openCalls.values()].sort((left, right) => left.outputIndex - right.outputIndex);
    for (const open of ordered) {
      const tool = this.toolsByName.get(qualifiedToolName(open.call));
      if (!tool || tool.type !== open.call.kind) {
        throw new AgenticError('upstream_undeclared_tool', `The model called undeclared ${open.call.kind} tool "${open.call.name}".`, 502);
      }
      if (tool.type === 'function') {
        const checked = checkFunctionArguments(open.call.input, tool.parameters, tool.strict);
        if (!checked.ok && tool.strict) {
          throw new AgenticError('upstream_tool_arguments_invalid', `Strict tool "${tool.name}" received invalid arguments: ${checked.reason}.`, 502);
        }
      }
      const item: OutputItem = { type: 'tool_call', id: open.call.id, call: { ...open.call } };
      this.output[open.outputIndex] = item;
      this.pending.push({ type: 'tool_call.done', outputIndex: open.outputIndex, call: { ...open.call } });
      this.pending.push({ type: 'output_item.done', outputIndex: open.outputIndex, item });
    }
    this.openCalls.clear();
  }

  finish(input: { finishReason: FinishReason; usage?: CanonicalUsage }): CanonicalResponse {
    if (this.finished) throw new AgenticError('upstream_protocol_error', 'Response finished twice.', 502);
    this.closeText();
    this.closeCalls();
    this.finished = true;
    const hasCalls = this.output.some((item) => item.type === 'tool_call');
    const finishReason: FinishReason = hasCalls && input.finishReason === 'stop' ? 'tool_calls' : input.finishReason;
    const usage = input.usage ?? this.usage;
    if (usage) this.pending.push({ type: 'usage', usage });
    if (!hasCalls && !this.output.some((item) => item.type === 'message' && item.text.length > 0) && finishReason === 'stop') {
      throw new AgenticError('upstream_empty_response', 'The provider returned neither text nor tool calls.', 502, 'api_error', null, true);
    }
    const response: CanonicalResponse = {
      id: this.id,
      model: this.options.model,
      provider: this.options.provider,
      createdAt: this.createdAt,
      output: [...this.output],
      status: finishReason === 'length' || finishReason === 'content_filter' ? 'incomplete' : 'completed',
      finishReason,
      ...(usage ? { usage } : {}),
      ignoredParameters: [...(this.options.ignoredParameters ?? [])],
      streamingMode: this.options.streamingMode,
    };
    this.pending.push({ type: 'response.completed', response });
    return response;
  }
}

/** Drain a canonical event stream into its final response; rethrows provider failures. */
export async function collectResponse(events: AsyncIterable<CanonicalStreamEvent>): Promise<CanonicalResponse> {
  for await (const event of events) {
    if (event.type === 'response.completed') return event.response;
    if (event.type === 'response.failed') throw new AgenticError(event.error.code, event.error.message, event.error.statusCode);
  }
  throw new AgenticError('upstream_incomplete_stream', 'The provider stream ended without completion.', 502, 'api_error', null, true);
}

export function estimateTokens(text: string): number {
  return Math.max(1, Math.ceil(text.length / 4));
}
