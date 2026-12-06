import { ResponseAssembler } from '../assembler.js';
import { AgenticError } from '../errors.js';
import type { CanonicalItem, CanonicalRequest, CanonicalStreamEvent, CanonicalUsage } from '../protocol.js';
import { flatToolDescription, qualifiedToolName, textOf, toolResultText } from '../protocol.js';
import { abortError, readLines, Semaphore, upstreamHttpError } from './http.js';
import { estimatedUsage } from './openaiCompatible.js';
import { deadlineSignal, type AgenticCallContext, type AgenticModel, type AgenticProvider } from './types.js';

type Json = Record<string, unknown>;

export interface OllamaAgenticConfig {
  id: string;
  label: string;
  baseUrl: string;
  timeoutMs: number;
  maxConcurrency: number;
  models: AgenticModel[];
}

/**
 * Canonical items -> Ollama /api/chat messages. Ollama has no tool call ids, so the
 * result is linked by `tool_name`, taken from the call it answers.
 */
export function toOllamaMessages(items: CanonicalItem[], allowImages: boolean): Json[] {
  const messages: Json[] = [];
  const callNames = new Map<string, string>();
  let assistant: Json | null = null;
  for (const item of items) {
    if (item.type === 'opaque') continue;
    if (item.type === 'message') {
      const images = item.content.flatMap((part) => part.type === 'image' ? [part] : []);
      if (images.length > 0 && !allowImages) throw new AgenticError('capability_unsupported', 'This model does not accept images.', 400);
      if (images.some((image) => image.source.kind !== 'base64')) throw new AgenticError('capability_unsupported', 'Ollama accepts only inline base64 images.', 400);
      const message: Json = { role: item.role === 'developer' ? 'system' : item.role, content: textOf(item.content),
        ...(images.length > 0 ? { images: images.map((image) => image.source.kind === 'base64' ? image.source.data : '') } : {}) };
      messages.push(message);
      assistant = item.role === 'assistant' ? message : null;
      continue;
    }
    if (item.type === 'tool_call') {
      if (item.call.kind !== 'function') throw new AgenticError('capability_unsupported', 'Ollama supports function tools only.', 400);
      let args: unknown;
      try { args = item.call.input.trim() ? JSON.parse(item.call.input) : {}; } catch {
        throw new AgenticError('invalid_tool_call_arguments', `Tool call ${item.call.id} arguments are not valid JSON.`, 400);
      }
      callNames.set(item.call.id, qualifiedToolName(item.call));
      if (!assistant) { assistant = { role: 'assistant', content: '' }; messages.push(assistant); }
      const calls = (assistant.tool_calls as Json[] | undefined) ?? [];
      calls.push({ type: 'function', function: { index: calls.length, name: qualifiedToolName(item.call), arguments: args } });
      assistant.tool_calls = calls;
      continue;
    }
    assistant = null;
    if (item.content.some((part) => part.type === 'image')) throw new AgenticError('capability_unsupported', 'Ollama tool results accept text only.', 400);
    messages.push({ role: 'tool', tool_name: callNames.get(item.callId) ?? '', content: toolResultText(item.content) });
  }
  return messages;
}

export function buildOllamaBody(request: CanonicalRequest, model: AgenticModel): Json {
  if (request.toolChoice.type === 'required' || request.toolChoice.type === 'tool') {
    throw new AgenticError('capability_unsupported', 'Ollama cannot force a tool call (no tool_choice).', 400, 'invalid_request_error', 'tool_choice');
  }
  const options: Json = {};
  if (request.temperature !== undefined) options.temperature = request.temperature;
  if (request.topP !== undefined) options.top_p = request.topP;
  if (request.maxOutputTokens !== undefined) options.num_predict = request.maxOutputTokens;
  if (request.stop) options.stop = request.stop;
  const functionTools = request.tools.filter((tool) => tool.type === 'function');
  return {
    model: model.upstreamId,
    messages: toOllamaMessages(request.items, model.capabilities.vision),
    stream: model.capabilities.streaming === 'native',
    // tool_choice "none": declaring no tools is the faithful equivalent on Ollama.
    ...(request.toolChoice.type !== 'none' && functionTools.length > 0 ? { tools: functionTools.map((tool) => ({ type: 'function', function: {
      name: qualifiedToolName(tool), ...(flatToolDescription(tool) ? { description: flatToolDescription(tool) } : {}), parameters: tool.parameters } })) } : {}),
    ...(request.responseFormat?.type === 'json_schema' ? { format: request.responseFormat.schema } : request.responseFormat?.type === 'json_object' ? { format: 'json' } : {}),
    ...(Object.keys(options).length > 0 ? { options } : {}),
  };
}

export function createOllamaAgenticProvider(config: OllamaAgenticConfig, fetchImpl: typeof fetch = fetch): AgenticProvider {
  const semaphore = new Semaphore(config.maxConcurrency);
  const stats = { requests: 0, failures: 0, toolCalls: 0, lastError: null as string | null };
  return {
    id: config.id,
    kind: 'ollama',
    label: config.label,
    enabled: () => config.models.length > 0,
    models: () => config.models,
    diagnostics: () => ({ id: config.id, kind: 'ollama', baseUrl: config.baseUrl, inFlight: semaphore.inFlight, maxConcurrency: config.maxConcurrency, ...stats }),
    async *stream(request: CanonicalRequest, model: AgenticModel, context: AgenticCallContext): AsyncGenerator<CanonicalStreamEvent, void, void> {
      const release = semaphore.tryAcquire();
      if (!release) throw new AgenticError('provider_concurrency_exhausted', `${config.id} is at its concurrency limit.`, 429, 'rate_limit_error', null, true);
      stats.requests += 1;
      const signal = deadlineSignal(context.signal, context.deadline, config.timeoutMs);
      const assembler = new ResponseAssembler({ model: model.id, provider: config.id, tools: request.tools, limits: context.limits,
        streamingMode: model.capabilities.streaming, ignoredParameters: context.ignoredParameters });
      let text = '';
      try {
        const body = JSON.stringify(buildOllamaBody(request, model));
        let response: Response;
        try {
          response = await fetchImpl(`${config.baseUrl.replace(/\/$/, '')}/api/chat`, {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body, signal,
          });
        } catch {
          throw signal.aborted ? abortError(signal, Date.now() >= context.deadline) : new AgenticError('upstream_unreachable', `${config.id} is unreachable.`, 502, 'api_error', null, true);
        }
        if (!response.ok) throw await upstreamHttpError(config.id, response);
        yield* assembler.drain();
        let final: Json | null = null;
        const consume = (chunk: Json) => {
          if (typeof chunk.error === 'string') throw new AgenticError('upstream_stream_error', `${config.id} reported an error.`, 502);
          const message = (chunk.message ?? {}) as Json;
          if (typeof message.content === 'string' && message.content) { text += message.content; assembler.textDelta(message.content); }
          for (const call of (message.tool_calls as Json[] | undefined) ?? []) {
            const fn = (call.function ?? {}) as Json;
            if (typeof fn.name !== 'string') throw new AgenticError('upstream_protocol_error', `${config.id} returned a tool call without a name.`, 502);
            assembler.completeToolCall({ kind: 'function', name: fn.name, input: typeof fn.arguments === 'string' ? fn.arguments : JSON.stringify(fn.arguments ?? {}) });
            stats.toolCalls += 1;
          }
          if (chunk.done === true) final = chunk;
        };
        try {
          if (model.capabilities.streaming === 'native') {
            for await (const line of readLines(response.body)) {
              if (!line.trim()) continue;
              let chunk: Json;
              try { chunk = JSON.parse(line) as Json; } catch { throw new AgenticError('upstream_protocol_error', `${config.id} sent malformed NDJSON.`, 502); }
              consume(chunk);
              yield* assembler.drain();
              if (final) break;
            }
          } else {
            consume(await response.json() as Json);
          }
        } catch (error) {
          if (error instanceof AgenticError) throw error;
          throw signal.aborted ? abortError(signal, Date.now() >= context.deadline) : new AgenticError('upstream_stream_error', `${config.id} stream failed.`, 502);
        }
        const done = final as Json | null;
        if (!done) throw new AgenticError('upstream_incomplete_stream', `${config.id} closed the stream before done.`, 502);
        const promptTokens = Number(done.prompt_eval_count);
        const evalTokens = Number(done.eval_count);
        const usage: CanonicalUsage = Number.isFinite(promptTokens) && Number.isFinite(evalTokens)
          ? { inputTokens: promptTokens, outputTokens: evalTokens, totalTokens: promptTokens + evalTokens, source: 'upstream' }
          : estimatedUsage(request, text);
        assembler.finish({ finishReason: done.done_reason === 'length' ? 'length' : 'stop', usage });
        yield* assembler.drain();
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
