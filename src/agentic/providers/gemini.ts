import { ResponseAssembler } from '../assembler.js';
import { AgenticError } from '../errors.js';
import type { CanonicalItem, CanonicalRequest, CanonicalStreamEvent, ProviderMetadata } from '../protocol.js';
import { flatToolDescription, qualifiedToolName, textOf, toolResultText } from '../protocol.js';
import type { LLMClient, LLMOptions, LLMResponse } from '../../llm/types.js';
import { LLMProviderError } from '../../llm/errors.js';
import { estimatedUsage } from './openaiCompatible.js';
import type { AgenticCallContext, AgenticModel, AgenticProvider, ContinuationStore } from './types.js';

type Json = Record<string, unknown>;

/** Gemini's documented name rule: start with a letter or underscore. */
const GEMINI_NAME = /^[a-zA-Z_][a-zA-Z0-9_.:-]{0,63}$/;

function responsePayload(content: ReturnType<typeof toolResultText>, failed: boolean): Json {
  let parsed: unknown;
  try { parsed = JSON.parse(content); } catch { parsed = undefined; }
  const value = parsed !== undefined ? parsed : content;
  // Documented convention: a failed function execution uses the "error" key.
  return failed ? { error: value } : { result: value };
}

/**
 * Canonical items -> generateContent `contents`. Consecutive calls share one model turn,
 * consecutive results share one user turn, and each functionCall part gets its
 * thought signature back from the client echo or the per-app continuation store.
 */
export function toGeminiContents(items: CanonicalItem[], recall: (callId: string) => ProviderMetadata | undefined): { contents: Json[]; system: string[] } {
  const contents: Json[] = [];
  const system: string[] = [];
  const callInfo = new Map<string, { name: string; upstreamId?: string }>();
  const push = (role: 'user' | 'model', part: Json) => {
    const last = contents[contents.length - 1];
    if (last && last.role === role) (last.parts as Json[]).push(part);
    else contents.push({ role, parts: [part] });
  };
  for (const item of items) {
    if (item.type === 'opaque') continue;
    if (item.type === 'message') {
      if (item.role === 'system' || item.role === 'developer') { const text = textOf(item.content); if (text) system.push(text); continue; }
      const role = item.role === 'assistant' ? 'model' : 'user';
      for (const part of item.content) {
        if (part.type === 'text') { if (part.text) push(role, { text: part.text }); continue; }
        if (part.source.kind !== 'base64') throw new AgenticError('capability_unsupported', 'Gemini agentic requests accept inline base64 images only.', 400);
        push(role, { inlineData: { mimeType: part.source.mediaType, data: part.source.data } });
      }
      continue;
    }
    if (item.type === 'tool_call') {
      if (item.call.kind !== 'function') throw new AgenticError('capability_unsupported', 'Gemini supports function tools only.', 400);
      let args: unknown;
      try { args = item.call.input.trim() ? JSON.parse(item.call.input) : {}; } catch {
        throw new AgenticError('invalid_tool_call_arguments', `Tool call ${item.call.id} arguments are not valid JSON.`, 400);
      }
      const metadata = { ...recall(item.call.id), ...item.call.providerMetadata };
      callInfo.set(item.call.id, { name: qualifiedToolName(item.call), upstreamId: metadata.upstreamCallId });
      push('model', {
        functionCall: { name: qualifiedToolName(item.call), args, ...(metadata.upstreamCallId ? { id: metadata.upstreamCallId } : {}) },
        ...(metadata.geminiThoughtSignature ? { thoughtSignature: metadata.geminiThoughtSignature } : {}),
      });
      continue;
    }
    const call = callInfo.get(item.callId);
    if (!call) throw new AgenticError('unknown_tool_call_id', `Tool result references unknown call "${item.callId}".`, 400);
    if (item.content.some((part) => part.type === 'image')) throw new AgenticError('capability_unsupported', 'Gemini tool results accept text only here.', 400);
    push('user', { functionResponse: { name: call.name, ...(call.upstreamId ? { id: call.upstreamId } : {}),
      response: responsePayload(toolResultText(item.content), item.status === 'error') } });
  }
  return { contents, system };
}

export function buildGeminiAgenticBody(request: CanonicalRequest, recall: (callId: string) => ProviderMetadata | undefined): Json {
  if (request.tools.some((tool) => tool.type !== 'function')) throw new AgenticError('capability_unsupported', 'Gemini supports function tools only.', 400, 'invalid_request_error', 'tools');
  for (const tool of request.tools) {
    if (!GEMINI_NAME.test(qualifiedToolName(tool))) throw new AgenticError('invalid_tool_name', `Tool name "${tool.name}" must start with a letter or underscore for Gemini.`, 400, 'invalid_request_error', 'tools');
  }
  const { contents, system } = toGeminiContents(request.items, recall);
  const body: Json = { contents };
  if (system.length > 0) body.systemInstruction = { parts: [{ text: system.join('\n\n') }] };
  if (request.tools.length > 0) {
    body.tools = [{ functionDeclarations: request.tools.map((tool) => ({ name: qualifiedToolName(tool), ...(flatToolDescription(tool) ? { description: flatToolDescription(tool) } : {}),
      parametersJsonSchema: tool.type === 'function' ? tool.parameters : {} })) }];
    const choice = request.toolChoice;
    body.toolConfig = { functionCallingConfig: choice.type === 'none' ? { mode: 'NONE' }
      : choice.type === 'required' ? { mode: 'ANY' }
        : choice.type === 'tool' ? { mode: 'ANY', allowedFunctionNames: [choice.name] } : { mode: 'AUTO' } };
  }
  const generationConfig: Json = {};
  if (request.topP !== undefined) generationConfig.topP = request.topP;
  if (request.stop) generationConfig.stopSequences = request.stop;
  if (Object.keys(generationConfig).length > 0) body.generationConfig = generationConfig;
  return body;
}

type GeminiPart = { text?: string; thought?: boolean; thoughtSignature?: string; functionCall?: { name?: string; args?: unknown; id?: string } };

export function createGeminiAgenticProvider(input: {
  client: Pick<LLMClient, 'chat'>;
  models: () => AgenticModel[];
  enabled: () => boolean;
}): AgenticProvider {
  const stats = { requests: 0, failures: 0, toolCalls: 0, lastError: null as string | null };
  return {
    id: 'gemini-api',
    kind: 'gemini',
    label: 'Gemini API (generateContent)',
    enabled: input.enabled,
    models: input.models,
    diagnostics: () => ({ id: 'gemini-api', kind: 'gemini', streaming: 'buffered', ...stats }),
    async *stream(request: CanonicalRequest, model: AgenticModel, context: AgenticCallContext): AsyncGenerator<CanonicalStreamEvent, void, void> {
      stats.requests += 1;
      const store: ContinuationStore = context.continuation;
      const body = buildGeminiAgenticBody(request, (callId) => store.recall(context.appId, callId));
      const assembler = new ResponseAssembler({ model: model.id, provider: 'gemini-api', tools: request.tools, limits: context.limits,
        streamingMode: 'buffered', ignoredParameters: context.ignoredParameters });
      // The text message only sizes quota admission; the request body is `agenticBody`.
      const admission = JSON.stringify(body.contents).slice(0, 2_000_000);
      const options: LLMOptions = {
        model: model.upstreamId,
        allowedModelIds: [model.upstreamId],
        maxTokens: request.maxOutputTokens,
        temperature: request.temperature,
        backendPreference: 'gemini-api',
        resetSession: true,
        signal: context.signal,
        deadline: context.deadline,
        // Reasoning effort maps to Gemini thinking levels; thought parts themselves are never requested.
        thinking: { includeThoughts: false, ...(request.reasoningEffort && model.capabilities.reasoningEfforts.includes(request.reasoningEffort)
          ? { thinkingLevel: request.reasoningEffort as NonNullable<LLMOptions['thinking']>['thinkingLevel'] } : {}) },
        agenticBody: body,
      };
      let response: LLMResponse;
      try {
        response = await input.client.chat([{ role: 'user', content: admission }], options);
      } catch (error) {
        stats.failures += 1;
        if (error instanceof LLMProviderError) {
          stats.lastError = error.code;
          const status = error.options.statusCode ?? 502;
          throw new AgenticError(error.code, error.message, status === 429 ? 429 : status >= 500 ? 502 : status, undefined, null, error.options.fallbackEligible === true);
        }
        if (context.signal.aborted) throw new AgenticError('request_cancelled', 'The request was cancelled.', 499, 'api_error');
        stats.lastError = 'gemini_agentic_failed';
        throw new AgenticError('upstream_unavailable', 'Gemini request failed.', 502, 'api_error', null, true);
      }
      yield* assembler.drain();
      const raw = (response.rawFinishReason ?? '').toUpperCase();
      if (raw === 'MISSING_THOUGHT_SIGNATURE') {
        throw new AgenticError('gemini_thought_signature_missing', 'Gemini rejected the history: a thought signature is missing. Continue the conversation through the same gateway within the continuation TTL, or start a new conversation.', 400);
      }
      if (raw === 'MALFORMED_FUNCTION_CALL' || raw === 'UNEXPECTED_TOOL_CALL') {
        throw new AgenticError('upstream_malformed_tool_call', `Gemini ended with ${raw}.`, 502);
      }
      let text = '';
      for (const part of (response.rawParts ?? []) as GeminiPart[]) {
        if (part.thought === true) continue; // Never expose model reasoning.
        if (part.functionCall) {
          const name = part.functionCall.name;
          if (typeof name !== 'string') throw new AgenticError('upstream_protocol_error', 'Gemini returned a function call without a name.', 502);
          const metadata: ProviderMetadata = {
            ...(part.thoughtSignature ? { geminiThoughtSignature: part.thoughtSignature } : {}),
            ...(part.functionCall.id ? { upstreamCallId: part.functionCall.id } : {}),
          };
          const callId = assembler.completeToolCall({ kind: 'function', name, input: JSON.stringify(part.functionCall.args ?? {}) });
          store.remember(context.appId, callId, metadata);
          stats.toolCalls += 1;
          continue;
        }
        if (typeof part.text === 'string' && part.text) { text += part.text; assembler.textDelta(part.text); }
      }
      const usage = response.usage?.promptTokens != null && response.usage.completionTokens != null
        ? { inputTokens: response.usage.promptTokens, outputTokens: response.usage.completionTokens,
          totalTokens: response.usage.totalTokens ?? response.usage.promptTokens + response.usage.completionTokens, source: 'upstream' as const }
        : estimatedUsage(request, text);
      assembler.finish({ finishReason: response.finishReason ?? 'stop', usage });
      yield* assembler.drain();
    },
  };
}
