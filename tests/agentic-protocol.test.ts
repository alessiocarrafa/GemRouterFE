import assert from 'node:assert/strict';
import { test } from 'node:test';

import { AnthropicStreamEncoder, parseMessagesRequest, toAnthropicMessage } from '../src/agentic/adapters/anthropic.js';
import { ChatStreamEncoder, isAgenticChatBody, parseChatRequest, toChatCompletion } from '../src/agentic/adapters/chat.js';
import { ResponsesStreamEncoder, isAgenticResponsesBody, parseResponsesRequest, toResponsesObject } from '../src/agentic/adapters/responses.js';
import { ResponseAssembler, collectResponse } from '../src/agentic/assembler.js';
import { advisoryGaps, capabilities, deriveRequirements, missingRequirements } from '../src/agentic/capabilities.js';
import { AgenticError } from '../src/agentic/errors.js';
import { redactSecrets } from '../src/agentic/http.js';
import { enforceToolPolicy, sanitizeAgenticPolicy, toolNameAllowed } from '../src/agentic/policy.js';
import type { CanonicalStreamEvent, CanonicalTool } from '../src/agentic/protocol.js';
import { ContinuationStore } from '../src/agentic/providers/types.js';
import { DEFAULT_AGENTIC_LIMITS, checkFunctionArguments, validateAgainstSchema } from '../src/agentic/validation.js';

const limits = DEFAULT_AGENTIC_LIMITS;
const readFile = { type: 'function', function: { name: 'read_file', description: 'Read a file', parameters: { type: 'object', properties: { path: { type: 'string' } }, required: ['path'], additionalProperties: false }, strict: true } };

function code(fn: () => unknown): string {
  try { fn(); } catch (error) { assert.ok(error instanceof AgenticError, String(error)); return error.code; }
  assert.fail('expected an AgenticError');
}

test('chat: tool definitions, assistant tool_calls and tool results keep ids and order', () => {
  const { request, includeUsageChunk } = parseChatRequest({
    model: 'm', stream: true, stream_options: { include_usage: true }, parallel_tool_calls: false, tools: [readFile], tool_choice: 'required',
    messages: [
      { role: 'developer', content: 'Be terse.' },
      { role: 'user', content: 'Read a and b' },
      { role: 'assistant', content: null, tool_calls: [
        { id: 'call_a', type: 'function', function: { name: 'read_file', arguments: '{"path":"a"}' } },
        { id: 'call_b', type: 'function', function: { name: 'read_file', arguments: '{"path":"b"}' } }] },
      { role: 'tool', tool_call_id: 'call_b', content: 'B' },
      { role: 'tool', tool_call_id: 'call_a', content: [{ type: 'text', text: 'A' }] },
    ],
  }, 'default', limits);
  assert.equal(includeUsageChunk, true);
  assert.equal(request.parallelToolCalls, false);
  assert.deepEqual(request.toolChoice, { type: 'required' });
  assert.deepEqual(request.items.map((item) => item.type === 'message' ? `msg:${item.role}` : item.type === 'tool_call' ? `call:${item.call.id}` : item.type === 'tool_result' ? `result:${item.callId}` : 'opaque'),
    ['msg:developer', 'msg:user', 'call:call_a', 'call:call_b', 'result:call_b', 'result:call_a']);
  assert.equal(request.tools[0].type === 'function' && request.tools[0].strict, true);
});

test('chat: explicit compatibility errors instead of silent approximation', () => {
  assert.equal(code(() => parseChatRequest({ messages: [{ role: 'user', content: 'x' }], functions: [] }, 'm', limits)), 'legacy_functions_unsupported');
  assert.equal(code(() => parseChatRequest({ messages: [{ role: 'user', content: 'x' }], n: 2 }, 'm', limits)), 'unsupported_parameter');
  assert.equal(code(() => parseChatRequest({ messages: [{ role: 'tool', tool_call_id: 'call_x', content: 'spoof' }] }, 'm', limits)), 'unknown_tool_call_id');
  assert.equal(code(() => parseChatRequest({ messages: [{ role: 'user', content: 'x' }], tools: [{ type: 'function', function: { name: 'bad name!' } }] }, 'm', limits)), 'invalid_tool_name');
  assert.equal(code(() => parseChatRequest({ messages: [{ role: 'user', content: 'x' }], tools: [readFile, readFile] }, 'm', limits)), 'duplicate_tool_name');
  assert.equal(code(() => parseChatRequest({ messages: [{ role: 'user', content: 'x' }], tools: [readFile], tool_choice: { type: 'function', function: { name: 'other' } } }, 'm', limits)), 'unknown_tool_choice');
  const huge = { type: 'function', function: { name: 'big', parameters: { type: 'object', properties: { x: { type: 'string', description: 'y'.repeat(70_000) } } } } };
  assert.equal(code(() => parseChatRequest({ messages: [{ role: 'user', content: 'x' }], tools: [huge] }, 'm', limits)), 'tool_schema_too_large');
  assert.equal(code(() => parseChatRequest({ messages: [
    { role: 'user', content: 'x' },
    { role: 'assistant', tool_calls: [{ id: 'call_1', type: 'function', function: { name: 'read_file', arguments: '{}' } }] },
    { role: 'tool', tool_call_id: 'call_1', content: 'one' }, { role: 'tool', tool_call_id: 'call_1', content: 'again' }] }, 'm', limits)), 'duplicate_tool_result');
});

test('chat: agentic detection leaves plain text requests on the legacy path', () => {
  assert.equal(isAgenticChatBody({ messages: [{ role: 'user', content: 'hi' }] }), false);
  assert.equal(isAgenticChatBody({ messages: [{ role: 'user', content: 'hi' }], tools: [], tool_choice: 'none' }), false);
  assert.equal(isAgenticChatBody({ messages: [{ role: 'user', content: 'hi' }], tools: [readFile] }), true);
  assert.equal(isAgenticChatBody({ messages: [{ role: 'tool', tool_call_id: 'x', content: '' }] }), true);
  assert.equal(isAgenticResponsesBody({ input: 'hi' }), false);
  assert.equal(isAgenticResponsesBody({ input: [{ type: 'function_call_output', call_id: 'x', output: '' }] }), true);
});

test('responses: function and custom tool items round-trip; hosted tools are rejected', () => {
  const { request, echo } = parseResponsesRequest({
    model: 'm', instructions: 'sys', tools: [{ type: 'function', name: 'shell', parameters: { type: 'object', properties: { cmd: { type: 'string' } } } },
      { type: 'custom', name: 'apply_patch', description: 'patch', format: { type: 'grammar', syntax: 'lark', definition: 'start: /.+/' } }],
    input: [
      { role: 'user', content: [{ type: 'input_text', text: 'go' }] },
      { type: 'reasoning', id: 'rs_1', encrypted_content: 'opaque', summary: [] },
      { type: 'function_call', call_id: 'call_1', name: 'shell', arguments: '{"cmd":"ls"}' },
      { type: 'function_call_output', call_id: 'call_1', output: 'a.txt' },
      { type: 'custom_tool_call', call_id: 'call_2', name: 'apply_patch', input: '*** Begin Patch' },
      { type: 'custom_tool_call_output', call_id: 'call_2', output: 'ok' },
    ],
  }, 'default', limits);
  assert.deepEqual(request.items.map((item) => item.type), ['message', 'message', 'opaque', 'tool_call', 'tool_result', 'tool_call', 'tool_result']);
  assert.equal(request.tools[1].type, 'custom');
  assert.deepEqual(deriveRequirements(request).sort(), ['custom_tools', 'function_tools']);
  assert.equal(echo.parallel_tool_calls, true);
  assert.equal(code(() => parseResponsesRequest({ input: 'x', tools: [{ type: 'web_search' }] }, 'm', limits)), 'unsupported_builtin_tool');
  assert.equal(code(() => parseResponsesRequest({ input: [{ type: 'item_reference', id: 'x' }] }, 'm', limits)), 'unsupported_input_item');
  assert.equal(code(() => parseResponsesRequest({ input: 'x', background: true }, 'm', limits)), 'unsupported_parameter');
});

test('anthropic: tool_use/tool_result with is_error; server tools and thinking blocks rejected', () => {
  const { request } = parseMessagesRequest({
    model: 'm', max_tokens: 100, system: [{ type: 'text', text: 'sys' }],
    tools: [{ name: 'Read', input_schema: { type: 'object', properties: { file_path: { type: 'string' } } } }],
    tool_choice: { type: 'auto', disable_parallel_tool_use: true },
    messages: [
      { role: 'user', content: 'read it' },
      { role: 'assistant', content: [{ type: 'text', text: 'Reading.' }, { type: 'tool_use', id: 'toolu_1', name: 'Read', input: { file_path: 'a' } }] },
      { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_1', is_error: true, content: 'ENOENT' }, { type: 'text', text: 'try again' }] },
    ],
  }, 'default', limits);
  assert.equal(request.parallelToolCalls, false);
  const result = request.items.find((item) => item.type === 'tool_result');
  assert.equal(result?.type === 'tool_result' && result.status, 'error');
  assert.deepEqual(advisoryGaps(capabilities({ functionTools: true }), request), ['parallel_tool_calls', 'tool_result.is_error']);
  assert.deepEqual(advisoryGaps(capabilities({ functionTools: true, toolResultErrorFlag: true, parallelToolCallsControl: true }), request), []);
  assert.equal(code(() => parseMessagesRequest({ max_tokens: 1, messages: [{ role: 'user', content: 'x' }], tools: [{ type: 'bash_20250124', name: 'bash' }] }, 'm', limits)), 'unsupported_builtin_tool');
  assert.equal(code(() => parseMessagesRequest({ max_tokens: 1, messages: [{ role: 'assistant', content: [{ type: 'thinking', thinking: 'x', signature: 's' }] }] }, 'm', limits)), 'unsupported_content_block');
  assert.equal(code(() => parseMessagesRequest({ messages: [{ role: 'user', content: 'x' }] }, 'm', limits)), 'invalid_parameter');
});

const tools: CanonicalTool[] = [
  { type: 'function', name: 'read_file', parameters: { type: 'object', properties: { path: { type: 'string' } }, required: ['path'], additionalProperties: false }, strict: true },
  { type: 'custom', name: 'apply_patch' },
];

function assemble(build: (asm: ResponseAssembler) => void): CanonicalStreamEvent[] {
  const asm = new ResponseAssembler({ model: 'm', provider: 'p', tools, limits: { ...limits, maxToolCallsPerResponse: 3 }, streamingMode: 'native' });
  build(asm);
  return asm.drain();
}

test('assembler: ordered events, finish_reason tool_calls, strict argument validation and limits', () => {
  const events = assemble((asm) => {
    asm.textDelta('Let me look.');
    asm.toolCallBegin('0', { kind: 'function', name: 'read_file' });
    asm.toolCallInputDelta('0', '{"path":');
    asm.toolCallInputDelta('0', '"a"}');
    asm.completeToolCall({ kind: 'custom', name: 'apply_patch', input: '*** Begin Patch' });
    asm.finish({ finishReason: 'stop' });
  });
  assert.deepEqual(events.map((event) => event.type), ['response.created', 'output_item.added', 'text.delta', 'text.done', 'output_item.done',
    'output_item.added', 'tool_call.input.delta', 'tool_call.input.delta', 'output_item.added', 'tool_call.input.delta',
    'tool_call.done', 'output_item.done', 'tool_call.done', 'output_item.done', 'response.completed']);
  const done = events.at(-1);
  assert.ok(done?.type === 'response.completed');
  assert.equal(done.response.finishReason, 'tool_calls');
  assert.match(done.response.output[1].id, /^call_[0-9a-f]{32}$/);

  assert.throws(() => assemble((asm) => { asm.completeToolCall({ kind: 'function', name: 'read_file', input: '{"path":1}' }); asm.finish({ finishReason: 'stop' }); }),
    (error: AgenticError) => error.code === 'upstream_tool_arguments_invalid');
  assert.throws(() => assemble((asm) => { asm.completeToolCall({ kind: 'function', name: 'rm_rf', input: '{}' }); asm.finish({ finishReason: 'stop' }); }),
    (error: AgenticError) => error.code === 'upstream_undeclared_tool');
  assert.throws(() => assemble((asm) => { for (let i = 0; i < 4; i += 1) asm.completeToolCall({ kind: 'function', name: 'read_file', input: '{"path":"x"}' }); }),
    (error: AgenticError) => error.code === 'too_many_tool_calls');
  assert.throws(() => assemble((asm) => { asm.finish({ finishReason: 'stop' }); }), (error: AgenticError) => error.code === 'upstream_empty_response');
});

test('serializers: chat, responses and anthropic carry structured tool calls', async () => {
  const events = assemble((asm) => {
    asm.textDelta('Hi');
    asm.completeToolCall({ kind: 'function', name: 'read_file', input: '{"path":"a"}' });
    asm.finish({ finishReason: 'stop', usage: { inputTokens: 10, outputTokens: 5, totalTokens: 15, cachedInputTokens: 2, reasoningTokens: 1, source: 'upstream' } });
  });
  async function* iterate() { yield* events; }
  const response = await collectResponse(iterate());
  const chat = toChatCompletion(response) as any;
  assert.equal(chat.choices[0].finish_reason, 'tool_calls');
  assert.equal(chat.choices[0].message.content, 'Hi');
  assert.equal(chat.choices[0].message.tool_calls[0].function.arguments, '{"path":"a"}');
  assert.deepEqual(chat.usage, { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15, prompt_tokens_details: { cached_tokens: 2 }, completion_tokens_details: { reasoning_tokens: 1 } });
  const resp = toResponsesObject(response, { tools: [] }) as any;
  assert.equal(resp.output[1].type, 'function_call');
  assert.equal(resp.output[1].call_id, chat.choices[0].message.tool_calls[0].id);
  assert.match(resp.output[1].id, /^fc_/);
  const anth = toAnthropicMessage(response) as any;
  assert.equal(anth.stop_reason, 'tool_use');
  assert.deepEqual(anth.content[1].input, { path: 'a' });

  const chatChunks = events.flatMap((event) => new ChatStreamEncoder(true).encode(event));
  assert.ok(chatChunks.some((chunk: any) => chunk.choices?.[0]?.delta?.tool_calls?.[0]?.function?.name === 'read_file'));
  const encoder = new ResponsesStreamEncoder({});
  const names = events.flatMap((event) => encoder.encode(event).map((entry) => entry.event));
  for (const name of ['response.created', 'response.in_progress', 'response.output_item.added', 'response.output_text.delta', 'response.output_text.done',
    'response.function_call_arguments.delta', 'response.function_call_arguments.done', 'response.output_item.done', 'response.completed']) {
    assert.ok(names.includes(name), `missing ${name}`);
  }
  const sequence = events.flatMap((event) => new ResponsesStreamEncoder({}).encode(event));
  assert.ok(sequence.every((entry) => typeof entry.data.sequence_number === 'number'));
  const anthEncoder = new AnthropicStreamEncoder();
  const anthNames = events.flatMap((event) => anthEncoder.encode(event).map((entry) => entry.event));
  assert.deepEqual(anthNames, ['message_start', 'content_block_start', 'content_block_delta', 'content_block_stop', 'content_block_start',
    'content_block_delta', 'content_block_stop', 'message_delta', 'message_stop']);
});

test('capabilities: requirements gate providers; advisory gaps are reported, not hidden', () => {
  const { request } = parseChatRequest({ messages: [{ role: 'user', content: [{ type: 'text', text: 'x' }, { type: 'image_url', image_url: { url: 'data:image/png;base64,AAAA' } }] }],
    tools: [readFile], tool_choice: { type: 'function', function: { name: 'read_file' } }, parallel_tool_calls: false, response_format: { type: 'json_object' } }, 'm', limits);
  const textOnly = capabilities({});
  assert.deepEqual(missingRequirements(textOnly, deriveRequirements(request)).sort(), ['function_tools', 'structured_outputs', 'tool_choice_named', 'vision']);
  const nvidia = capabilities({ functionTools: true, toolChoiceNamed: true, vision: true, structuredOutputs: true });
  assert.deepEqual(missingRequirements(nvidia, deriveRequirements(request)), []);
  assert.deepEqual(advisoryGaps(nvidia, request), ['parallel_tool_calls']);
});

test('schema validator: strict arguments, refs, enums and additionalProperties', () => {
  const schema = { type: 'object', $defs: { mode: { enum: ['r', 'w'] } }, properties: { path: { type: 'string', minLength: 1 }, mode: { $ref: '#/$defs/mode' }, n: { type: 'integer', minimum: 0 } },
    required: ['path'], additionalProperties: false };
  assert.deepEqual(validateAgainstSchema({ path: 'a', mode: 'r', n: 2 }, schema), []);
  // minLength, enum, integer type (stops further checks on n) and additionalProperties.
  assert.equal(validateAgainstSchema({ path: '', mode: 'x', n: -1.5, extra: 1 }, schema).length, 4);
  assert.equal(checkFunctionArguments('not json', schema, false).ok, false);
  assert.equal(checkFunctionArguments('{"path":"a"}', schema, true).ok, true);
});

test('policy: sanitization, tool allowlists and limits cannot exceed gateway limits', () => {
  const policy = sanitizeAgenticPolicy({ enabled: true, providers: ['nvidia'], toolAllowlist: ['read_*', 'run_tests'], maxToolsPerRequest: 2 })!;
  assert.equal(toolNameAllowed('read_file', policy.toolAllowlist), true);
  assert.equal(toolNameAllowed('bash', policy.toolAllowlist), false);
  assert.throws(() => sanitizeAgenticPolicy({ enabled: 'yes' }));
  assert.throws(() => sanitizeAgenticPolicy({ providers: ['../x'] }));
  const { request } = parseChatRequest({ messages: [{ role: 'user', content: 'x' }], tools: [{ type: 'function', function: { name: 'bash' } }] }, 'm', limits);
  assert.throws(() => enforceToolPolicy(request, policy, limits), (error: AgenticError) => error.code === 'tool_not_allowed' && error.statusCode === 403);
});

test('continuation store is scoped per app and bounded', () => {
  let now = 0;
  const store = new ContinuationStore(1_000, 2, () => now);
  store.remember('app-a', 'call_1', { geminiThoughtSignature: 'sig' });
  assert.equal(store.recall('app-b', 'call_1'), undefined);
  assert.equal(store.recall('app-a', 'call_1')?.geminiThoughtSignature, 'sig');
  store.remember('app-a', 'call_2', { geminiThoughtSignature: 's2' });
  store.remember('app-a', 'call_3', { geminiThoughtSignature: 's3' });
  assert.equal(store.recall('app-a', 'call_1'), undefined);
  now = 5_000;
  assert.equal(store.recall('app-a', 'call_3'), undefined);
});

test('secret redaction removes key-shaped strings', () => {
  assert.equal(redactSecrets('key sk-abcdefghijklmnop1234 and nvapi-ABCDEFGH12345678'), 'key [redacted] and [redacted]');
});

test('responses namespaces (as sent by Codex CLI 0.174) flatten for providers and map back to namespaced calls', async () => {
  const { request } = parseResponsesRequest({ model: 'm', client_metadata: { session_id: 's' }, input: 'go', tools: [
    { type: 'function', name: 'exec_command', parameters: { type: 'object', properties: { cmd: { type: 'string' } } } },
    { type: 'namespace', name: 'multi_agent_v1', description: 'Sub-agents', tools: [{ type: 'function', name: 'spawn_agent', parameters: { type: 'object', properties: { message: { type: 'string' } } } }] },
  ] }, 'x', limits);
  const spawn = request.tools[1];
  assert.equal(spawn.type === 'function' && spawn.namespace, 'multi_agent_v1');
  const asm = new ResponseAssembler({ model: 'm', provider: 'p', tools: request.tools, limits, streamingMode: 'native' });
  asm.completeToolCall({ kind: 'function', name: 'multi_agent_v1__spawn_agent', input: '{"message":"hi"}' });
  const response = asm.finish({ finishReason: 'stop' });
  const call = response.output[0];
  assert.ok(call.type === 'tool_call');
  assert.deepEqual([call.call.namespace, call.call.name], ['multi_agent_v1', 'spawn_agent']);
  const wire = toResponsesObject(response, {}) as any;
  assert.equal(wire.output[0].namespace, 'multi_agent_v1');
  assert.equal(wire.output[0].name, 'spawn_agent');
  const replay = parseResponsesRequest({ model: 'm', input: [{ role: 'user', content: 'go' }, wire.output[0], { type: 'function_call_output', call_id: wire.output[0].call_id, output: 'ok' }], tools: [
    { type: 'namespace', name: 'multi_agent_v1', description: 'Sub-agents', tools: [{ type: 'function', name: 'spawn_agent', parameters: { type: 'object' } }] }] }, 'x', limits).request;
  const replayed = replay.items.find((item) => item.type === 'tool_call');
  assert.equal(replayed?.type === 'tool_call' && replayed.call.namespace, 'multi_agent_v1');
});
