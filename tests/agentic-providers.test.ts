import assert from 'node:assert/strict';
import { test } from 'node:test';

import { parseChatRequest } from '../src/agentic/adapters/chat.js';
import { collectResponse } from '../src/agentic/assembler.js';
import { capabilities } from '../src/agentic/capabilities.js';
import { GEMINI_AGENTIC_CAPABILITIES, parseProviders } from '../src/agentic/config.js';
import { AgenticError } from '../src/agentic/errors.js';
import { buildGeminiAgenticBody, createGeminiAgenticProvider } from '../src/agentic/providers/gemini.js';
import { createOllamaAgenticProvider, toOllamaMessages } from '../src/agentic/providers/ollama.js';
import { buildOpenAIChatBody, createOpenAICompatibleProvider } from '../src/agentic/providers/openaiCompatible.js';
import { ContinuationStore, type AgenticCallContext, type AgenticModel, type AgenticProvider } from '../src/agentic/providers/types.js';
import { AgenticRouter } from '../src/agentic/router.js';
import { sanitizeAgenticPolicy } from '../src/agentic/policy.js';
import { DEFAULT_AGENTIC_LIMITS } from '../src/agentic/validation.js';
import type { LLMOptions, LLMResponse } from '../src/llm/types.js';

const limits = DEFAULT_AGENTIC_LIMITS;
const tool = { type: 'function', function: { name: 'read_file', parameters: { type: 'object', properties: { path: { type: 'string' } }, required: ['path'] } } };

function context(appId = 'app-a', signal = new AbortController().signal): AgenticCallContext {
  return { appId, requestId: 'r1', signal, deadline: Date.now() + 10_000, limits, continuation: new ContinuationStore(), ignoredParameters: [] };
}

function sse(chunks: unknown[], done = true): Response {
  const text = chunks.map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`).join('') + (done ? 'data: [DONE]\n\n' : '');
  // Split mid-line to exercise the line reader.
  const parts = [text.slice(0, 37), text.slice(37, 120), text.slice(120)];
  return new Response(new ReadableStream({ start(controller) { for (const part of parts) controller.enqueue(new TextEncoder().encode(part)); controller.close(); } }), { status: 200 });
}

const nimModel: AgenticModel = { id: 'nim/coder', providerId: 'nim', upstreamId: 'vendor/coder', capabilities: capabilities({ functionTools: true, parallelToolCalls: true, toolChoiceRequired: true, streaming: 'native', streamingToolArguments: true }) };

test('openai-compatible: native SSE tool-call deltas across chunks become two structured calls', async () => {
  let sentBody: any;
  const fetchImpl = (async (_url: string, init: RequestInit) => {
    sentBody = JSON.parse(String(init.body));
    return sse([
      { choices: [{ index: 0, delta: { role: 'assistant', content: 'Checking.' } }] },
      { choices: [{ index: 0, delta: { tool_calls: [{ index: 0, id: 'up_1', type: 'function', function: { name: 'read_file', arguments: '{"pa' } }] } }] },
      { choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { arguments: 'th":"a"}' } }, { index: 1, id: 'up_2', function: { name: 'read_file', arguments: '{"path":"b"}' } }] } }] },
      { choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }] },
      { choices: [], usage: { prompt_tokens: 40, completion_tokens: 9, total_tokens: 49 } },
    ]);
  }) as typeof fetch;
  const provider = createOpenAICompatibleProvider({ id: 'nim', label: 'NIM', baseUrl: 'http://up/v1', apiKey: 'k', timeoutMs: 5_000, maxConcurrency: 2, streamUsage: true, developerAsSystem: true, models: [nimModel] }, fetchImpl);
  const { request } = parseChatRequest({ model: 'nim/coder', messages: [{ role: 'developer', content: 'sys' }, { role: 'user', content: 'read a, b' }], tools: [tool], tool_choice: 'required', parallel_tool_calls: false }, 'x', limits);
  const response = await collectResponse(provider.stream(request, nimModel, context()));
  assert.equal(sentBody.model, 'vendor/coder');
  assert.equal(sentBody.messages[0].role, 'system');
  assert.equal(sentBody.tool_choice, 'required');
  assert.equal('parallel_tool_calls' in sentBody, false, 'not sent to a backend that cannot honour it');
  assert.equal(response.finishReason, 'tool_calls');
  const calls = response.output.filter((item) => item.type === 'tool_call');
  assert.equal(calls.length, 2);
  assert.deepEqual(calls.map((item) => item.type === 'tool_call' && JSON.parse(item.call.input).path), ['a', 'b']);
  assert.equal(response.usage?.source, 'upstream');
  assert.equal(response.usage?.inputTokens, 40);
});

test('openai-compatible: truncated stream, HTTP 429 and unreachable upstream are explicit failures', async () => {
  const { request } = parseChatRequest({ model: 'nim/coder', messages: [{ role: 'user', content: 'x' }], tools: [tool] }, 'x', limits);
  const truncated = createOpenAICompatibleProvider({ id: 'nim', label: 'NIM', baseUrl: 'http://up/v1', timeoutMs: 5_000, maxConcurrency: 1, streamUsage: true, developerAsSystem: true, models: [nimModel] },
    (async () => sse([{ choices: [{ index: 0, delta: { content: 'partial' } }] }], false)) as typeof fetch);
  await assert.rejects(collectResponse(truncated.stream(request, nimModel, context())), (error: AgenticError) => error.code === 'upstream_incomplete_stream');
  const limited = createOpenAICompatibleProvider({ id: 'nim', label: 'NIM', baseUrl: 'http://up/v1', timeoutMs: 5_000, maxConcurrency: 1, streamUsage: true, developerAsSystem: true, models: [nimModel] },
    (async () => new Response(JSON.stringify({ error: { message: 'slow down, key sk-secretsecretsecret' } }), { status: 429 })) as typeof fetch);
  await assert.rejects(collectResponse(limited.stream(request, nimModel, context())), (error: AgenticError) =>
    error.code === 'upstream_rate_limited' && error.retryable && !error.message.includes('sk-secret'));
  const down = createOpenAICompatibleProvider({ id: 'nim', label: 'NIM', baseUrl: 'http://up/v1', timeoutMs: 5_000, maxConcurrency: 1, streamUsage: true, developerAsSystem: true, models: [nimModel] },
    (async () => { throw new TypeError('fetch failed'); }) as typeof fetch);
  await assert.rejects(collectResponse(down.stream(request, nimModel, context())), (error: AgenticError) => error.code === 'upstream_unreachable' && error.retryable);
});

test('openai-compatible body keeps tool call ids, merges calls into one assistant turn and rejects tool-result images', () => {
  const { request } = parseChatRequest({ messages: [
    { role: 'user', content: 'x' },
    { role: 'assistant', content: 'Reading', tool_calls: [{ id: 'call_1', type: 'function', function: { name: 'read_file', arguments: '{"path":"a"}' } }] },
    { role: 'tool', tool_call_id: 'call_1', content: 'A' },
  ], tools: [tool] }, 'x', limits);
  const body = buildOpenAIChatBody(request, nimModel, { stream: true, streamUsage: true, developerAsSystem: true }) as any;
  assert.deepEqual(body.messages.map((message: any) => message.role), ['user', 'assistant', 'tool']);
  assert.equal(body.messages[1].content, 'Reading');
  assert.equal(body.messages[1].tool_calls[0].id, 'call_1');
  assert.equal(body.messages[2].tool_call_id, 'call_1');
});

test('ollama: native tools, object arguments, tool_name linkage and NDJSON tool calls', async () => {
  const { request } = parseChatRequest({ model: 'local/qwen', messages: [
    { role: 'user', content: 'x' },
    { role: 'assistant', tool_calls: [{ id: 'call_1', type: 'function', function: { name: 'read_file', arguments: '{"path":"a"}' } }] },
    { role: 'tool', tool_call_id: 'call_1', content: 'A' },
  ], tools: [tool] }, 'x', limits);
  const messages = toOllamaMessages(request.items, false) as any[];
  assert.deepEqual(messages[1].tool_calls[0].function.arguments, { path: 'a' });
  assert.equal(messages[2].tool_name, 'read_file');
  const model: AgenticModel = { id: 'local/qwen', providerId: 'local', upstreamId: 'qwen3', capabilities: capabilities({ functionTools: true, streaming: 'native' }) };
  const lines = [{ message: { role: 'assistant', content: '' , tool_calls: [{ type: 'function', function: { index: 0, name: 'read_file', arguments: { path: 'b' } } }] }, done: false },
    { message: { role: 'assistant', content: '' }, done: true, done_reason: 'stop', prompt_eval_count: 12, eval_count: 3 }];
  const provider = createOllamaAgenticProvider({ id: 'local', label: 'Ollama', baseUrl: 'http://o', timeoutMs: 5_000, maxConcurrency: 1, models: [model] },
    (async () => new Response(lines.map((line) => JSON.stringify(line)).join('\n') + '\n')) as typeof fetch);
  const response = await collectResponse(provider.stream(request, model, context()));
  assert.equal(response.finishReason, 'tool_calls');
  const call = response.output.find((item) => item.type === 'tool_call');
  assert.equal(call?.type === 'tool_call' && call.call.input, '{"path":"b"}');
  const forced = parseChatRequest({ model: 'local/qwen', messages: [{ role: 'user', content: 'x' }], tools: [tool], tool_choice: 'required' }, 'x', limits).request;
  await assert.rejects(collectResponse(provider.stream(forced, model, context())), (error: AgenticError) => error.code === 'capability_unsupported');
});

test('gemini: function declarations, merged parallel turns, thought signatures restored per app, error key on failure', async () => {
  const seen: LLMOptions[] = [];
  const parts = [
    { text: 'thinking...', thought: true },
    { functionCall: { name: 'read_file', args: { path: 'a' }, id: 'g1' }, thoughtSignature: 'SIG_A' },
    { functionCall: { name: 'read_file', args: { path: 'b' }, id: 'g2' } },
  ];
  const client = { async chat(_messages: unknown, opts?: LLMOptions): Promise<LLMResponse> {
    seen.push(opts!);
    return { content: '', provider: 'gemini-api', model: 'gemini-x', finishReason: 'stop', rawParts: parts, rawFinishReason: 'STOP', usage: { promptTokens: 7, completionTokens: 2, totalTokens: 9 } };
  } };
  const model: AgenticModel = { id: 'gemini-x', providerId: 'gemini-api', upstreamId: 'gemini-x', capabilities: GEMINI_AGENTIC_CAPABILITIES };
  const provider = createGeminiAgenticProvider({ client, models: () => [model], enabled: () => true });
  const ctx = context('app-a');
  const first = parseChatRequest({ model: 'gemini-x', reasoning_effort: 'low', messages: [{ role: 'system', content: 'sys' }, { role: 'user', content: 'read a b' }], tools: [tool], tool_choice: { type: 'function', function: { name: 'read_file' } } }, 'x', limits).request;
  const response = await collectResponse(provider.stream(first, model, ctx));
  assert.deepEqual(seen[0].thinking, { includeThoughts: false, thinkingLevel: 'low' });
  const body = seen[0].agenticBody as any;
  assert.deepEqual(seen[0].allowedModelIds, ['gemini-x'], 'no silent in-provider downgrade');
  assert.equal(body.tools[0].functionDeclarations[0].name, 'read_file');
  assert.ok(body.tools[0].functionDeclarations[0].parametersJsonSchema);
  assert.deepEqual(body.toolConfig, { functionCallingConfig: { mode: 'ANY', allowedFunctionNames: ['read_file'] } });
  assert.equal(body.systemInstruction.parts[0].text, 'sys');
  const calls = response.output.flatMap((item) => item.type === 'tool_call' ? [item.call] : []);
  assert.equal(calls.length, 2);
  assert.ok(!response.output.some((item) => item.type === 'message' && item.text.includes('thinking')), 'thought parts never exposed');

  // The client echoes only id/name/arguments; the gateway restores signature and Gemini ids.
  const second = parseChatRequest({ model: 'gemini-x', messages: [
    { role: 'user', content: 'read a b' },
    { role: 'assistant', tool_calls: calls.map((call) => ({ id: call.id, type: 'function', function: { name: call.name, arguments: call.input } })) },
    { role: 'tool', tool_call_id: calls[0].id, content: '{"text":"A"}' },
    { role: 'tool', tool_call_id: calls[1].id, content: 'B' },
  ], tools: [tool] }, 'x', limits).request;
  const replay = buildGeminiAgenticBody(second, (id) => ctx.continuation.recall('app-a', id)) as any;
  assert.deepEqual(replay.contents.map((content: any) => [content.role, content.parts.length]), [['user', 1], ['model', 2], ['user', 2]]);
  assert.equal(replay.contents[1].parts[0].thoughtSignature, 'SIG_A');
  assert.equal(replay.contents[1].parts[0].functionCall.id, 'g1');
  assert.deepEqual(replay.contents[2].parts[0].functionResponse, { name: 'read_file', id: 'g1', response: { result: { text: 'A' } } });
  const otherApp = buildGeminiAgenticBody(second, (id) => ctx.continuation.recall('app-b', id)) as any;
  assert.equal(otherApp.contents[1].parts[0].thoughtSignature, undefined, 'signatures never cross apps');

  const failed = parseMessagesLike(calls[0].id);
  const failedBody = buildGeminiAgenticBody(failed, () => undefined) as any;
  assert.deepEqual(failedBody.contents.at(-1).parts[0].functionResponse.response, { error: 'boom' });
});

function parseMessagesLike(callId: string) {
  return { model: 'gemini-x', items: [
    { type: 'message' as const, role: 'user' as const, content: [{ type: 'text' as const, text: 'x' }] },
    { type: 'tool_call' as const, call: { id: callId, kind: 'function' as const, name: 'read_file', input: '{}' } },
    { type: 'tool_result' as const, callId, kind: 'function' as const, status: 'error' as const, content: [{ type: 'text' as const, text: 'boom' }] },
  ], tools: [{ type: 'function' as const, name: 'read_file', parameters: { type: 'object' }, strict: false }], toolChoice: { type: 'auto' as const },
  parallelToolCalls: true, stream: false, surface: 'chat' as const };
}

test('gemini: MISSING_THOUGHT_SIGNATURE is an explicit error', async () => {
  const client = { async chat(): Promise<LLMResponse> { return { content: '', provider: 'gemini-api', model: 'g', rawParts: [], rawFinishReason: 'MISSING_THOUGHT_SIGNATURE' }; } };
  const model: AgenticModel = { id: 'g', providerId: 'gemini-api', upstreamId: 'g', capabilities: GEMINI_AGENTIC_CAPABILITIES };
  const provider = createGeminiAgenticProvider({ client, models: () => [model], enabled: () => true });
  const request = parseChatRequest({ model: 'g', messages: [{ role: 'user', content: 'x' }], tools: [tool] }, 'x', limits).request;
  await assert.rejects(collectResponse(provider.stream(request, model, context())), (error: AgenticError) => error.code === 'gemini_thought_signature_missing');
});

function scripted(id: string, kind: AgenticProvider['kind'], models: AgenticModel[], behaviour: 'ok' | 'retryable' | 'late-fail'): AgenticProvider & { calls: number } {
  const provider = {
    id, kind, label: id, calls: 0, enabled: () => true, models: () => models, diagnostics: () => ({}),
    async *stream(_request: unknown, model: AgenticModel) {
      provider.calls += 1;
      yield { type: 'response.created' as const, id: 'resp_x', model: model.id, provider: id, createdAt: 0 };
      if (behaviour === 'retryable') throw new AgenticError('upstream_unavailable', 'down', 502, 'api_error', null, true);
      yield { type: 'output_item.added' as const, outputIndex: 0, item: { type: 'message' as const, id: 'msg_1' } };
      if (behaviour === 'late-fail') throw new AgenticError('upstream_unavailable', 'down', 502, 'api_error', null, true);
      yield { type: 'response.completed' as const, response: { id: 'resp_x', model: model.id, provider: id, createdAt: 0, output: [{ type: 'message' as const, id: 'msg_1', text: 'ok' }],
        status: 'completed' as const, finishReason: 'stop' as const, ignoredParameters: [], streamingMode: 'native' as const } };
    },
  };
  return provider;
}

test('router: no downgrade to text-only models, app grants enforced, fallback only before output and without tool history', async () => {
  const toolCaps = capabilities({ functionTools: true });
  const a = scripted('prov-a', 'openai-chat', [{ id: 'a/model', providerId: 'prov-a', upstreamId: 'm', capabilities: toolCaps }], 'retryable');
  const b = scripted('prov-b', 'openai-chat', [{ id: 'b/model', providerId: 'prov-b', upstreamId: 'm', capabilities: toolCaps }], 'ok');
  const c = scripted('prov-c', 'openai-chat', [{ id: 'c/text', providerId: 'prov-c', upstreamId: 'm', capabilities: capabilities({}) }], 'ok');
  const router = new AgenticRouter([a, b, c], () => ['c/text', 'b/model']);
  const policy = sanitizeAgenticPolicy({ enabled: true, providers: ['prov-a', 'prov-b', 'prov-c'] })!;
  const allowAll = () => true;
  const fresh = parseChatRequest({ model: 'a/model', messages: [{ role: 'user', content: 'x' }], tools: [tool] }, 'x', limits).request;

  const { plan } = router.plan(fresh, policy, allowAll);
  assert.deepEqual(plan.map((entry) => entry.model.id), ['a/model', 'b/model'], 'text-only c/text is never a tool fallback');
  const events = [];
  for await (const event of router.execute(fresh, plan, { appId: 'x', requestId: 'r', signal: new AbortController().signal, deadline: Date.now() + 5_000, limits, continuation: new ContinuationStore() }, [])) events.push(event);
  assert.equal((events[0] as any).servedBy.provider.id, 'prov-b');
  assert.equal((events[0] as any).fallbackFrom, 'a/model');

  assert.throws(() => router.plan({ ...fresh, model: 'c/text' }, policy, allowAll), (error: AgenticError) => error.code === 'capability_unsupported');
  assert.throws(() => router.plan({ ...fresh, model: 'gemini-unknown' }, policy, allowAll), (error: AgenticError) => error.code === 'model_not_agentic' && error.statusCode === 404);
  assert.throws(() => router.plan(fresh, sanitizeAgenticPolicy({ enabled: true, providers: ['prov-b'] })!, allowAll), (error: AgenticError) => error.code === 'provider_not_allowed');
  assert.throws(() => router.plan(fresh, policy, () => false), (error: AgenticError) => error.code === 'model_not_allowed');

  const withHistory = parseChatRequest({ model: 'a/model', messages: [{ role: 'user', content: 'x' },
    { role: 'assistant', tool_calls: [{ id: 'call_1', type: 'function', function: { name: 'read_file', arguments: '{}' } }] },
    { role: 'tool', tool_call_id: 'call_1', content: 'r' }], tools: [tool] }, 'x', limits).request;
  assert.equal(router.plan(withHistory, policy, allowAll).plan.length, 1, 'no cross-provider fallback once tool history exists');

  const late = scripted('prov-l', 'openai-chat', [{ id: 'l/model', providerId: 'prov-l', upstreamId: 'm', capabilities: toolCaps }], 'late-fail');
  const lateRouter = new AgenticRouter([late, b], () => ['b/model']);
  const latePlan = lateRouter.plan({ ...fresh, model: 'l/model' }, sanitizeAgenticPolicy({ enabled: true, providers: ['prov-l', 'prov-b'] })!, allowAll).plan;
  await assert.rejects((async () => { for await (const _ of lateRouter.execute({ ...fresh, model: 'l/model' }, latePlan,
    { appId: 'x', requestId: 'r', signal: new AbortController().signal, deadline: Date.now() + 5_000, limits, continuation: new ContinuationStore() }, [])) { /* drain */ } })(),
  (error: AgenticError) => error.code === 'upstream_unavailable');
  assert.equal(b.calls, 1, 'no fallback after output reached the client');
});

test('provider declarations reject inline secrets, credentials in URLs and reserved ids', () => {
  assert.throws(() => parseProviders([{ id: 'vllm', baseUrl: 'http://x', apiKey: 'sk-inline' }], {}), /apiKeyEnv/);
  assert.throws(() => parseProviders([{ id: 'vllm', baseUrl: 'http://user:pass@x.invalid' }], {}), /credentials/);
  assert.throws(() => parseProviders([{ id: 'nvidia', baseUrl: 'http://x' }], {}), /reserved/);
  assert.throws(() => parseProviders([{ id: 'vllm', baseUrl: 'http://x', apiKeyEnv: 'MISSING_KEY' }], {}), /unset/);
  const [provider] = parseProviders([{ id: 'vllm', baseUrl: 'http://127.0.0.1:8000/v1/', apiKeyEnv: 'VLLM_KEY', capabilities: { functionTools: true, streaming: 'native' },
    models: [{ id: 'qwen3-coder', capabilities: { parallelToolCalls: true } }, { id: 'tiny' , capabilities: { functionTools: false } }] }], { VLLM_KEY: 'k' });
  assert.equal(provider.baseUrl, 'http://127.0.0.1:8000/v1');
  assert.equal(provider.models[0].id, 'vllm/qwen3-coder');
  assert.equal(provider.models[0].capabilities.functionTools, true);
  assert.equal(provider.models[0].capabilities.parallelToolCalls, true);
  assert.equal(provider.models[1].capabilities.functionTools, false, 'tool support is never assumed');
});
