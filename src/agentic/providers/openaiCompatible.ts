import { ResponseAssembler, estimateTokens } from '../assembler.js';
import type { ModelCapabilities } from '../capabilities.js';
import { AgenticError } from '../errors.js';
import type { CanonicalItem, CanonicalRequest, CanonicalStreamEvent, CanonicalUsage, ContentPart, FinishReason } from '../protocol.js';
import { flatToolDescription, qualifiedToolName, textOf, toolResultText } from '../protocol.js';
import { abortError, readLines, Semaphore, upstreamHttpError } from './http.js';
import { deadlineSignal, type AgenticCallContext, type AgenticModel, type AgenticProvider } from './types.js';

export interface OpenAICompatibleConfig {
  id: string;
  label: string;
  baseUrl: string;
  apiKey?: string;
  timeoutMs: number;
  maxConcurrency: number;
  /** Whether to request `stream_options.include_usage` on native streams. */
  streamUsage: boolean;
  /** Map `developer` to `system`; most non-OpenAI servers reject the developer role. */
  developerAsSystem: boolean;
  models: AgenticModel[];
}

type Json = Record<string, unknown>;

function contentParts(parts: ContentPart[], allowImages: boolean): string | Json[] {
  if (!parts.some((part) => part.type === 'image')) return textOf(parts);
  return parts.map((part) => {
    if (part.type === 'text') return { type: 'text', text: part.text };
    if (!allowImages) throw new AgenticError('capability_unsupported', 'This model does not accept images.', 400);
    const url = part.source.kind === 'base64' ? `data:${part.source.mediaType};base64,${part.source.data}` : part.source.url;
    return { type: 'image_url', image_url: { url, ...(part.detail ? { detail: part.detail } : {}) } };
  });
}

/** Canonical items -> OpenAI Chat Completions messages, preserving tool call ids and order. */
export function toOpenAIMessages(items: CanonicalItem[], caps: ModelCapabilities, developerAsSystem: boolean): Json[] {
  const messages: Json[] = [];
  let assistant: Json | null = null;
  const closeAssistant = () => { assistant = null; };
  for (const item of items) {
    if (item.type === 'opaque') continue; // Opaque continuation belongs to another provider family.
    if (item.type === 'message') {
      if (item.role === 'assistant') {
        assistant = { role: 'assistant', content: textOf(item.content) || null };
        messages.push(assistant);
        continue;
      }
      closeAssistant();
      const role = item.role === 'developer' && developerAsSystem ? 'system' : item.role;
      messages.push({ role, content: contentParts(item.content, caps.vision && item.role === 'user') });
      continue;
    }
    if (item.type === 'tool_call') {
      if (!assistant) {
        assistant = { role: 'assistant', content: null };
        messages.push(assistant);
      }
      const current = assistant as Json;
      const calls = (current.tool_calls as Json[] | undefined) ?? [];
      calls.push(item.call.kind === 'custom'
        ? { id: item.call.id, type: 'custom', custom: { name: item.call.name, input: item.call.input } }
        : { id: item.call.id, type: 'function', function: { name: qualifiedToolName(item.call), arguments: item.call.input || '{}' } });
      current.tool_calls = calls;
      continue;
    }
    closeAssistant();
    if (item.content.some((part) => part.type === 'image')) {
      throw new AgenticError('capability_unsupported', 'This model does not accept images in tool results.', 400);
    }
    messages.push({ role: 'tool', tool_call_id: item.callId, content: toolResultText(item.content) });
  }
  return messages;
}

export function buildOpenAIChatBody(request: CanonicalRequest, model: AgenticModel, options: { stream: boolean; streamUsage: boolean; developerAsSystem: boolean }): Json {
  const caps = model.capabilities;
  const body: Json = {
    model: model.upstreamId,
    messages: toOpenAIMessages(request.items, caps, options.developerAsSystem),
    stream: options.stream,
  };
  if (options.stream && options.streamUsage) body.stream_options = { include_usage: true };
  if (request.tools.length > 0) {
    body.tools = request.tools.map((tool) => tool.type === 'function'
      ? { type: 'function', function: { name: qualifiedToolName(tool), ...(flatToolDescription(tool) ? { description: flatToolDescription(tool) } : {}), parameters: tool.parameters,
        ...(tool.strict && caps.strictSchemas === 'native' ? { strict: true } : {}) } }
      : { type: 'custom', custom: { name: tool.name, ...(tool.description ? { description: tool.description } : {}), ...(tool.format ? { format: tool.format.type === 'grammar'
        ? { type: 'grammar', grammar: { syntax: tool.format.syntax, definition: tool.format.definition } } : { type: 'text' } } : {}) } });
    const choice = request.toolChoice;
    body.tool_choice = choice.type === 'tool'
      ? (request.tools.find((tool) => tool.name === choice.name)?.type === 'custom'
        ? { type: 'custom', custom: { name: choice.name } } : { type: 'function', function: { name: choice.name } })
      : choice.type;
    if (caps.parallelToolCallsControl) body.parallel_tool_calls = request.parallelToolCalls;
  }
  if (request.maxOutputTokens !== undefined) body.max_tokens = request.maxOutputTokens;
  if (request.temperature !== undefined) body.temperature = request.temperature;
  if (request.topP !== undefined) body.top_p = request.topP;
  if (request.stop) body.stop = request.stop;
  if (request.reasoningEffort && caps.reasoningEfforts.includes(request.reasoningEffort)) body.reasoning_effort = request.reasoningEffort;
  if (request.responseFormat && request.responseFormat.type !== 'text') {
    body.response_format = request.responseFormat.type === 'json_object' ? { type: 'json_object' }
      : { type: 'json_schema', json_schema: { name: request.responseFormat.name, schema: request.responseFormat.schema, strict: request.responseFormat.strict } };
  }
  return body;
}

function finishReasonOf(raw: unknown): FinishReason {
  if (raw === 'length') return 'length';
  if (raw === 'content_filter') return 'content_filter';
  if (raw === 'tool_calls' || raw === 'function_call') return 'tool_calls';
  return 'stop';
}

function usageOf(raw: unknown): CanonicalUsage | undefined {
  if (!raw || typeof raw !== 'object') return undefined;
  const usage = raw as Json;
  const input = Number(usage.prompt_tokens);
  const output = Number(usage.completion_tokens);
  if (!Number.isFinite(input) || !Number.isFinite(output)) return undefined;
  const cached = Number((usage.prompt_tokens_details as Json | undefined)?.cached_tokens);
  const reasoning = Number((usage.completion_tokens_details as Json | undefined)?.reasoning_tokens);
  return { inputTokens: input, outputTokens: output, totalTokens: Number.isFinite(Number(usage.total_tokens)) ? Number(usage.total_tokens) : input + output,
    ...(Number.isFinite(cached) ? { cachedInputTokens: cached } : {}), ...(Number.isFinite(reasoning) ? { reasoningTokens: reasoning } : {}), source: 'upstream' };
}

export function estimatedUsage(request: CanonicalRequest, outputText: string): CanonicalUsage {
  const input = estimateTokens(JSON.stringify(request.items) + JSON.stringify(request.tools));
  const output = estimateTokens(outputText);
  return { inputTokens: input, outputTokens: output, totalTokens: input + output, source: 'estimated' };
}

export function createOpenAICompatibleProvider(config: OpenAICompatibleConfig, fetchImpl: typeof fetch = fetch): AgenticProvider {
  const semaphore = new Semaphore(config.maxConcurrency);
  const stats = { requests: 0, failures: 0, toolCalls: 0, lastError: null as string | null, lastSuccessAt: null as string | null };

  return {
    id: config.id,
    kind: 'openai-chat',
    label: config.label,
    enabled: () => config.models.length > 0,
    models: () => config.models,
    diagnostics: () => ({ id: config.id, kind: 'openai-chat', baseUrl: config.baseUrl.replace(/\/\/[^/@]*@/, '//'), inFlight: semaphore.inFlight,
      maxConcurrency: config.maxConcurrency, ...stats }),
    async *stream(request: CanonicalRequest, model: AgenticModel, context: AgenticCallContext): AsyncGenerator<CanonicalStreamEvent, void, void> {
      const release = semaphore.tryAcquire();
      if (!release) throw new AgenticError('provider_concurrency_exhausted', `${config.id} is at its concurrency limit.`, 429, 'rate_limit_error', null, true);
      stats.requests += 1;
      const native = model.capabilities.streaming === 'native';
      const signal = deadlineSignal(context.signal, context.deadline, config.timeoutMs);
      const assembler = new ResponseAssembler({ model: model.id, provider: config.id, tools: request.tools, limits: context.limits,
        streamingMode: native ? 'native' : 'buffered', ignoredParameters: context.ignoredParameters });
      let text = '';
      try {
        const body = JSON.stringify(buildOpenAIChatBody(request, model, { stream: native, streamUsage: config.streamUsage, developerAsSystem: config.developerAsSystem }));
        let response: Response;
        try {
          response = await fetchImpl(`${config.baseUrl.replace(/\/$/, '')}/chat/completions`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', ...(config.apiKey ? { Authorization: `Bearer ${config.apiKey}` } : {}) },
            body,
            signal,
          });
        } catch {
          throw signal.aborted ? abortError(signal, Date.now() >= context.deadline) : new AgenticError('upstream_unreachable', `${config.id} is unreachable.`, 502, 'api_error', null, true);
        }
        if (!response.ok) throw await upstreamHttpError(config.id, response);
        yield* assembler.drain();

        if (!native) {
          const payload = await response.json().catch(() => null) as Json | null;
          const choice = (payload?.choices as Json[] | undefined)?.[0];
          const message = choice?.message as Json | undefined;
          if (!message) throw new AgenticError('upstream_protocol_error', `${config.id} returned no message.`, 502, 'api_error', null, true);
          if (typeof message.content === 'string') { text += message.content; assembler.textDelta(message.content); }
          for (const call of (message.tool_calls as Json[] | undefined) ?? []) {
            const fn = call.function as Json | undefined;
            const custom = call.custom as Json | undefined;
            if (fn && typeof fn.name === 'string') assembler.completeToolCall({ kind: 'function', name: fn.name, input: typeof fn.arguments === 'string' ? fn.arguments : JSON.stringify(fn.arguments ?? {}) });
            else if (custom && typeof custom.name === 'string') assembler.completeToolCall({ kind: 'custom', name: custom.name, input: String(custom.input ?? '') });
            else throw new AgenticError('upstream_protocol_error', `${config.id} returned a malformed tool call.`, 502);
            stats.toolCalls += 1;
          }
          assembler.finish({ finishReason: finishReasonOf(choice?.finish_reason), usage: usageOf(payload?.usage) ?? estimatedUsage(request, text) });
          yield* assembler.drain();
          stats.lastSuccessAt = new Date().toISOString();
          return;
        }

        let finishReason: FinishReason = 'stop';
        let usage: CanonicalUsage | undefined;
        let sawDone = false;
        let sawFinish = false;
        try {
          for await (const line of readLines(response.body)) {
            if (!line.startsWith('data:')) continue;
            const data = line.slice(5).trim();
            if (!data) continue;
            if (data === '[DONE]') { sawDone = true; break; }
            let chunk: Json;
            try { chunk = JSON.parse(data) as Json; } catch { throw new AgenticError('upstream_protocol_error', `${config.id} sent malformed stream data.`, 502); }
            if (chunk.error) throw new AgenticError('upstream_stream_error', `${config.id} reported a stream error.`, 502);
            usage = usageOf(chunk.usage) ?? usage;
            const choice = (chunk.choices as Json[] | undefined)?.[0];
            if (!choice) continue;
            const delta = (choice.delta ?? {}) as Json;
            if (typeof delta.content === 'string' && delta.content) { text += delta.content; assembler.textDelta(delta.content); }
            for (const call of (delta.tool_calls as Json[] | undefined) ?? []) {
              const key = `idx:${String(call.index ?? 0)}`;
              const fn = call.function as Json | undefined;
              const custom = call.custom as Json | undefined;
              if (!assembler.hasToolCall(key)) {
                const name = fn?.name ?? custom?.name;
                if (typeof name !== 'string' || !name) throw new AgenticError('upstream_protocol_error', `${config.id} streamed a tool call without a name.`, 502);
                assembler.toolCallBegin(key, { kind: custom ? 'custom' : 'function', name });
                stats.toolCalls += 1;
              }
              const piece = fn?.arguments ?? custom?.input;
              if (typeof piece === 'string') assembler.toolCallInputDelta(key, piece);
            }
            if (choice.finish_reason) { finishReason = finishReasonOf(choice.finish_reason); sawFinish = true; }
            yield* assembler.drain();
          }
        } catch (error) {
          if (error instanceof AgenticError) throw error;
          throw signal.aborted ? abortError(signal, Date.now() >= context.deadline) : new AgenticError('upstream_stream_error', `${config.id} stream failed.`, 502);
        }
        // Some servers omit [DONE]; EOF after a finish_reason is complete. EOF without either is truncation.
        if (!sawDone && !sawFinish) {
          throw new AgenticError('upstream_incomplete_stream', `${config.id} closed the stream before finishing.`, 502);
        }
        assembler.finish({ finishReason, usage: usage ?? estimatedUsage(request, text) });
        yield* assembler.drain();
        stats.lastSuccessAt = new Date().toISOString();
      } catch (error) {
        stats.failures += 1;
        stats.lastError = error instanceof AgenticError ? error.code : 'unknown';
        throw error;
      } finally {
        release();
      }
    },
  };
}
