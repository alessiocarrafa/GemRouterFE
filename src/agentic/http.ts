import type { FastifyReply, FastifyRequest } from 'fastify';

import { AnthropicStreamEncoder, anthropicError, parseMessagesRequest, toAnthropicMessage } from './adapters/anthropic.js';
import { ChatStreamEncoder, parseChatRequest, toChatCompletion } from './adapters/chat.js';
import { sseData, sseEvent } from './adapters/common.js';
import { ResponsesStreamEncoder, parseResponsesRequest, toResponsesObject } from './adapters/responses.js';
import { estimateTokens } from './assembler.js';
import { advisoryGaps } from './capabilities.js';
import type { CodexBridge } from './codexBridge.js';
import type { AgenticConfig } from './config.js';
import { AgenticError } from './errors.js';
import { effectiveLimits, enforceToolPolicy, type AppAgenticPolicy } from './policy.js';
import type { CanonicalItem, CanonicalRequest, CanonicalResponse, CanonicalStreamEvent, Surface } from './protocol.js';
import { textOf, toolResultText } from './protocol.js';
import type { ContinuationStore } from './providers/types.js';
import type { AgenticRouter, RoutePlanEntry } from './router.js';

type Json = Record<string, unknown>;

export interface AgenticApp { id: string; name: string; agentic?: AppAgenticPolicy }

export interface AgenticInteraction {
  requestId: string;
  app: AgenticApp;
  route: string;
  surface: Surface;
  model: string;
  provider: string | null;
  backendModel: string | null;
  status: 'succeeded' | 'failed';
  statusCode: number;
  prompt: string;
  response: string;
  usage?: { prompt_tokens: number; completion_tokens: number; total_tokens: number };
  finishReason?: string;
  fallbackReason?: string;
  error?: string;
  toolCalls: number;
  toolResults: number;
  latencyMs: number;
}

export interface AgenticGatewayDeps {
  config: AgenticConfig;
  router: AgenticRouter;
  bridge: CodexBridge | null;
  continuation: ContinuationStore;
  isModelAllowed: (app: AgenticApp, modelId: string) => boolean;
  defaultModel: () => string;
  audit: (event: { type: string; requestId: string; appId: string; route: string; model?: string; statusCode: number; latencyMs: number; details?: Json }) => void;
  record: (interaction: AgenticInteraction) => void;
  /** Runtime kill switches; the env configuration is the ceiling. */
  runtime: { enabled: boolean; messagesSurface: boolean; codexBridge: boolean };
}

const SECRET_PATTERN = /\b(?:sk|rk|pk|nvapi|ghp|gho|github_pat|xox[abp]|AIza)[-_A-Za-z0-9]{8,}\b|\b[A-Za-z0-9+/]{40,}={0,2}\b/g;

export function redactSecrets(text: string): string {
  return text.replace(SECRET_PATTERN, '[redacted]');
}

function summarize(items: CanonicalItem[], tools: CanonicalRequest['tools']): string {
  const counts = { messages: 0, toolCalls: 0, toolResults: 0 };
  for (const item of items) {
    if (item.type === 'message') counts.messages += 1;
    else if (item.type === 'tool_call') counts.toolCalls += 1;
    else if (item.type === 'tool_result') counts.toolResults += 1;
  }
  return `[agentic request: ${counts.messages} messages, ${counts.toolCalls} tool calls, ${counts.toolResults} tool results; tools: ${tools.map((tool) => tool.name).join(', ') || 'none'}]`;
}

function retainedPrompt(retention: AgenticConfig['contentRetention'], request: CanonicalRequest): string {
  if (retention === 'none') return summarize(request.items, request.tools);
  if (retention === 'redacted') return `${summarize(request.items, request.tools)}\n${redactSecrets(request.items.map((item) => item.type === 'message'
    ? `${item.role}: ${textOf(item.content)}` : item.type === 'tool_call' ? `tool_call ${item.call.name}` : item.type === 'tool_result' ? `tool_result (${toolResultText(item.content).length} chars)` : '').join('\n')).slice(0, 8_000)}`;
  return request.items.map((item) => item.type === 'message' ? `${item.role}: ${textOf(item.content)}`
    : item.type === 'tool_call' ? `tool_call ${item.call.name}(${item.call.input})` : item.type === 'tool_result' ? `tool_result ${item.callId}: ${toolResultText(item.content)}` : '').join('\n');
}

function retainedResponse(retention: AgenticConfig['contentRetention'], response: CanonicalResponse): string {
  const calls = response.output.filter((item) => item.type === 'tool_call').map((item) => item.type === 'tool_call' ? item.call.name : '');
  const text = response.output.map((item) => item.type === 'message' ? item.text : '').join('');
  if (retention === 'none') return `[agentic response: ${text.length} chars text, tool calls: ${calls.join(', ') || 'none'}]`;
  if (retention === 'redacted') return `${redactSecrets(text).slice(0, 8_000)}${calls.length ? `\n[tool calls: ${calls.join(', ')}]` : ''}`;
  return `${text}${calls.length ? `\n[tool calls: ${response.output.map((item) => item.type === 'tool_call' ? `${item.call.name}(${item.call.input})` : '').filter(Boolean).join(', ')}]` : ''}`;
}

function errorBody(surface: Surface, error: AgenticError): Json {
  if (surface === 'messages') return anthropicError(error.type, error.message);
  return { error: { message: error.message, type: error.type, code: error.code, param: error.param } };
}

/** Does this request need the agentic gateway? Tool traffic always does; agentic-only models do too. */
export function wantsAgentic(isAgenticBody: boolean, model: unknown, agenticOnlyModel: (id: string) => boolean): boolean {
  return isAgenticBody || (typeof model === 'string' && agenticOnlyModel(model));
}

export function createAgenticGateway(deps: AgenticGatewayDeps) {
  const { config, router } = deps;

  function policyFor(app: AgenticApp, surface: Surface): AppAgenticPolicy {
    if (!config.enabled || !deps.runtime.enabled) {
      throw new AgenticError('tool_calling_disabled', 'Tool calling is not enabled on this gateway.', 400, 'invalid_request_error', 'tools');
    }
    const policy = app.agentic;
    if (!policy?.enabled) throw new AgenticError('agentic_not_enabled', `Agentic requests are not enabled for app ${app.name}.`, 403, 'permission_error');
    if (surface === 'messages' && (!config.anthropicSurfaceEnabled || !deps.runtime.messagesSurface || !policy.messagesSurface)) {
      throw new AgenticError('surface_not_enabled', 'The Anthropic Messages surface is not enabled for this app.', 403, 'permission_error');
    }
    return { ...policy, codexBridge: policy.codexBridge && config.codexBridge.enabled && deps.runtime.codexBridge };
  }

  function parse(surface: Surface, body: unknown, policy: AppAgenticPolicy): { request: CanonicalRequest; ignored: string[]; includeUsageChunk: boolean; echo: Json } {
    const limits = effectiveLimits(config.limits, policy);
    if (surface === 'chat') {
      const parsed = parseChatRequest(body, deps.defaultModel(), limits);
      return { request: parsed.request, ignored: parsed.ignoredParameters, includeUsageChunk: parsed.includeUsageChunk, echo: {} };
    }
    if (surface === 'responses') {
      const parsed = parseResponsesRequest(body, deps.defaultModel(), limits);
      return { request: parsed.request, ignored: parsed.ignoredParameters, includeUsageChunk: false, echo: parsed.echo };
    }
    const parsed = parseMessagesRequest(body, deps.defaultModel(), limits);
    return { request: parsed.request, ignored: parsed.ignoredParameters, includeUsageChunk: false, echo: {} };
  }

  async function handle(surface: Surface, request: FastifyRequest, reply: FastifyReply, app: AgenticApp): Promise<FastifyReply> {
    const startedAt = Date.now();
    const route = request.routeOptions.url ?? request.url.split('?')[0];
    let canonical: CanonicalRequest | null = null;
    let served: RoutePlanEntry | null = null;
    let fallbackFrom: string | undefined;
    const finish = (statusCode: number, response: CanonicalResponse | null, error: AgenticError | null) => {
      const toolCalls = response?.output.filter((item) => item.type === 'tool_call').length ?? 0;
      deps.audit({ type: error ? 'agentic.request.error' : 'agentic.request', requestId: request.id, appId: app.id, route, model: canonical?.model,
        statusCode, latencyMs: Date.now() - startedAt, details: { surface, provider: served?.provider.id ?? null, backendModel: served?.model.upstreamId ?? null,
          stream: canonical?.stream ?? false, toolCalls, tools: canonical?.tools.length ?? 0, finishReason: response?.finishReason ?? null,
          ignoredParameters: response?.ignoredParameters ?? [], fallbackFrom: fallbackFrom ?? null, ...(error ? { code: error.code } : {}) } });
      if (!canonical) return;
      deps.record({ requestId: request.id, app, route, surface, model: canonical.model, provider: served?.provider.id ?? null,
        backendModel: served?.model.upstreamId ?? null, status: error ? 'failed' : 'succeeded', statusCode,
        prompt: retainedPrompt(config.contentRetention, canonical), response: response ? retainedResponse(config.contentRetention, response) : '',
        ...(response?.usage ? { usage: { prompt_tokens: response.usage.inputTokens, completion_tokens: response.usage.outputTokens, total_tokens: response.usage.totalTokens } } : {}),
        ...(response ? { finishReason: response.finishReason } : {}), ...(fallbackFrom ? { fallbackReason: `agentic_fallback_from:${fallbackFrom}` } : {}),
        ...(error ? { error: `${error.code}: ${error.message}` } : {}), toolCalls,
        toolResults: canonical.items.filter((item) => item.type === 'tool_result').length, latencyMs: Date.now() - startedAt });
    };

    const controller = new AbortController();
    const onClose = () => { if (!reply.raw.writableFinished) controller.abort(new AgenticError('request_cancelled', 'Client disconnected.', 499)); };
    reply.raw.on('close', onClose);
    let headersSent = false;
    try {
      const policy = policyFor(app, surface);
      const parsed = parse(surface, request.body, policy);
      canonical = parsed.request;
      enforceToolPolicy(canonical, policy, effectiveLimits(config.limits, policy));
      const { plan } = router.plan(canonical, policy, (modelId) => deps.isModelAllowed(app, modelId));
      const context = { appId: app.id, requestId: request.id, signal: controller.signal, deadline: startedAt + config.requestTimeoutMs,
        limits: effectiveLimits(config.limits, policy), continuation: deps.continuation };
      const events = router.execute(canonical, plan, context, parsed.ignored);

      const applyHeaders = (ignored: string[], streamingMode: string) => {
        if (served) {
          reply.header('x-gemrouter-backend', served.provider.id);
          reply.header('x-gemrouter-backend-model', served.model.upstreamId);
        }
        if (fallbackFrom) reply.header('x-gemrouter-fallback-reason', `agentic_fallback_from:${fallbackFrom}`);
        if (ignored.length > 0) reply.header('x-gemrouter-ignored-parameters', ignored.join(','));
        reply.header('x-gemrouter-streaming-mode', streamingMode);
      };

      if (!canonical.stream) {
        let response: CanonicalResponse | null = null;
        for await (const event of events) {
          if (event.type === 'response.created') { served = event.servedBy ?? served; fallbackFrom = event.fallbackFrom ?? fallbackFrom; }
          if (event.type === 'response.completed') response = event.response;
        }
        if (!response) throw new AgenticError('upstream_incomplete_stream', 'The provider ended without a response.', 502);
        applyHeaders(response.ignoredParameters, response.streamingMode);
        const payload = surface === 'chat' ? toChatCompletion(response) : surface === 'responses' ? toResponsesObject(response, parsed.echo) : toAnthropicMessage(response);
        finish(200, response, null);
        return reply.code(200).send(payload);
      }

      const chat = surface === 'chat' ? new ChatStreamEncoder(parsed.includeUsageChunk) : null;
      const responses = surface === 'responses' ? new ResponsesStreamEncoder(parsed.echo) : null;
      const messages = surface === 'messages' ? new AnthropicStreamEncoder() : null;
      const write = async (chunk: string) => {
        if (reply.raw.writableEnded || reply.raw.destroyed) throw new AgenticError('request_cancelled', 'Client disconnected.', 499);
        if (!reply.raw.write(chunk)) {
          await new Promise<void>((resolve) => {
            const done = () => { reply.raw.off('drain', done); reply.raw.off('close', done); resolve(); };
            reply.raw.once('drain', done);
            reply.raw.once('close', done);
          });
        }
      };
      const encode = (event: CanonicalStreamEvent): string => {
        if (chat) return chat.encode(event).map((payload) => sseData(payload)).join('');
        if (responses) return responses.encode(event).map((entry) => sseEvent(entry.event, entry.data)).join('');
        return messages!.encode(event).map((entry) => sseEvent(entry.event, entry.data)).join('');
      };
      let final: CanonicalResponse | null = null;
      try {
        for await (const event of events) {
          if (!headersSent) {
            if (event.type === 'response.created') { served = event.servedBy ?? served; fallbackFrom = event.fallbackFrom ?? fallbackFrom; }
            // Streaming headers precede completion: report the same advisory gaps the router computed for this model.
            const routed = canonical;
            applyHeaders([...new Set([...parsed.ignored, ...(served ? advisoryGaps(served.model.capabilities, routed) : [])])],
              served?.model.capabilities.streaming ?? 'buffered');
            reply.hijack();
            reply.raw.writeHead(200, { ...reply.getHeaders() as Record<string, string>, 'Content-Type': 'text/event-stream; charset=utf-8',
              'Cache-Control': 'no-cache, no-transform', Connection: 'keep-alive', 'X-Accel-Buffering': 'no', 'x-request-id': request.id });
            headersSent = true;
          }
          if (event.type === 'response.completed') final = event.response;
          const chunk = encode(event);
          if (chunk) await write(chunk);
        }
        if (chat) await write('data: [DONE]\n\n');
        reply.raw.end();
        finish(200, final, null);
        return reply;
      } catch (error) {
        const agentic = error instanceof AgenticError ? error : new AgenticError('stream_failed', 'The stream failed.', 502, 'api_error');
        if (!headersSent) throw agentic;
        if (!reply.raw.writableEnded && !reply.raw.destroyed) {
          const failed: CanonicalStreamEvent = { type: 'response.failed', error: { code: agentic.code, message: agentic.message, statusCode: agentic.statusCode } };
          const chunk = chat ? sseData(errorBody('chat', agentic)) : encode(failed);
          reply.raw.write(chunk);
          reply.raw.end();
        }
        finish(agentic.statusCode, null, agentic);
        return reply;
      }
    } catch (error) {
      const agentic = error instanceof AgenticError ? error : new AgenticError('agentic_internal_error', 'Internal agentic gateway error.', 500, 'api_error');
      finish(agentic.statusCode, null, agentic);
      if (headersSent || reply.sent) return reply;
      if (served) reply.header('x-gemrouter-backend', served.provider.id);
      return reply.code(agentic.statusCode === 499 ? 499 : agentic.statusCode).send(errorBody(surface, agentic));
    } finally {
      reply.raw.off('close', onClose);
    }
  }

  /** Anthropic count_tokens: an explicitly labelled local estimate. */
  function countTokens(app: AgenticApp, body: unknown): Json {
    const policy = policyFor(app, 'messages');
    const parsed = parseMessagesRequest({ max_tokens: 1, ...(body && typeof body === 'object' ? body : {}) }, deps.defaultModel(), effectiveLimits(config.limits, policy));
    return { input_tokens: estimateTokens(JSON.stringify(parsed.request.items) + JSON.stringify(parsed.request.tools)) };
  }

  function capabilityMatrix(filter?: (modelId: string) => boolean): Json[] {
    return router.catalog().filter((entry) => !filter || filter(entry.model.id)).map((entry) => ({
      id: entry.model.id, provider: entry.provider.id, providerKind: entry.provider.kind, upstreamModel: entry.model.upstreamId,
      capabilities: entry.model.capabilities,
    }));
  }

  function status(): Json {
    return {
      enabled: config.enabled && deps.runtime.enabled,
      configured: { enabled: config.enabled, anthropicSurface: config.anthropicSurfaceEnabled, codexBridge: config.codexBridge.enabled },
      runtime: { ...deps.runtime },
      contentRetention: config.contentRetention,
      limits: config.limits,
      fallbackModels: config.fallbackModels,
      providers: router.providerList().map((provider) => ({ id: provider.id, kind: provider.kind, label: provider.label, enabled: provider.enabled(),
        models: provider.models().length, diagnostics: provider.diagnostics() })),
      capabilityMatrix: capabilityMatrix(),
      router: router.stats,
      bridge: deps.bridge ? { ...deps.bridge.diagnostics(), sessions: deps.bridge.listSessions() } : null,
      continuationEntries: deps.continuation.size,
      unsupported: [
        'Hosted/built-in tools (web_search, file_search, code_interpreter, computer_use, local_shell, mcp) are rejected explicitly.',
        'Custom (free-form) tools are only routed to models declaring customTools.',
        'previous_response_id and stored responses are not supported (stateless continuation only).',
        'Anthropic thinking blocks and server tools are rejected.',
      ],
    };
  }

  return { handle, countTokens, capabilityMatrix, status };
}

export type AgenticGateway = ReturnType<typeof createAgenticGateway>;
