import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { PassThrough } from 'node:stream';
import { test } from 'node:test';
import type { spawn } from 'node:child_process';

import { parseResponsesRequest } from '../src/agentic/adapters/responses.js';
import { collectResponse } from '../src/agentic/assembler.js';
import { CodexBridge, historyFingerprint, type BridgeRuntimeHandle } from '../src/agentic/codexBridge.js';
import { CODEX_BRIDGE_CAPABILITIES, type CodexBridgeConfig } from '../src/agentic/config.js';
import { AgenticError } from '../src/agentic/errors.js';
import type { CanonicalResponse } from '../src/agentic/protocol.js';
import { ContinuationStore, type AgenticCallContext, type AgenticModel } from '../src/agentic/providers/types.js';
import { DEFAULT_AGENTIC_LIMITS } from '../src/agentic/validation.js';
import { CODEX_RUNTIME_VERSION, CodexRuntime, type CodexBridgeSink, type CodexDynamicToolResult, type CodexDynamicToolSpec } from '../src/codex/runtime.js';

type Action = { delta: string } | { call: { tool: string; args: unknown } } | { item: string } | 'complete';

/**
 * In-process app-server simulator honouring the verified 0.159.3 contract: a turn
 * suspends on `item/tool/call` until every outstanding call is answered.
 */
class FakeAppServer implements BridgeRuntimeHandle {
  sink: CodexBridgeSink | null = null;
  tools: CodexDynamicToolSpec[] = [];
  injected: unknown[] = [];
  responses: Array<{ callId: string; result: CodexDynamicToolResult }> = [];
  steers: string[] = [];
  interrupts = 0;
  turns: string[] = [];
  closed = false;
  private outstanding = new Map<number, string>();
  private nextRpc = 100;
  private turnId = '';

  constructor(private readonly model: (input: { turn: number; answered: Array<{ callId: string; result: CodexDynamicToolResult }> }) => Action[]) {}

  async bridgeStartThread(input: { dynamicTools: CodexDynamicToolSpec[]; sink: (threadId: string) => CodexBridgeSink }): Promise<string> {
    this.tools = input.dynamicTools;
    this.sink = input.sink('thr_1');
    return 'thr_1';
  }
  async bridgeInjectItems(_threadId: string, items: unknown[]): Promise<void> { this.injected.push(...items); }
  async bridgeStartTurn(input: { text: string }): Promise<string> {
    this.turns.push(input.text);
    this.turnId = `turn_${this.turns.length}`;
    queueMicrotask(() => this.run([]));
    return this.turnId;
  }
  async bridgeSteer(_threadId: string, _turnId: string, text: string): Promise<void> { this.steers.push(text); }
  bridgeRespond(rpcId: number | string, result: CodexDynamicToolResult): void {
    const callId = this.outstanding.get(Number(rpcId));
    assert.ok(callId, `response for unknown rpc ${rpcId}`);
    this.outstanding.delete(Number(rpcId));
    this.responses.push({ callId, result });
    if (this.outstanding.size === 0) queueMicrotask(() => this.run(this.responses.slice(-8)));
  }
  async bridgeInterrupt(): Promise<void> {
    this.interrupts += 1;
    this.sink?.notification('turn/completed', { threadId: 'thr_1', turn: { id: this.turnId, status: 'interrupted' } });
  }
  async close(): Promise<void> { this.closed = true; }

  private run(answered: Array<{ callId: string; result: CodexDynamicToolResult }>): void {
    if (this.closed || !this.sink) return;
    for (const action of this.model({ turn: this.turns.length, answered })) {
      if (action === 'complete') {
        this.sink.notification('thread/tokenUsage/updated', { threadId: 'thr_1', turnId: this.turnId, tokenUsage: { total: { inputTokens: 100, outputTokens: 20, totalTokens: 120 } } });
        this.sink.notification('turn/completed', { threadId: 'thr_1', turn: { id: this.turnId, status: 'completed' } });
      } else if ('delta' in action) this.sink.notification('item/agentMessage/delta', { threadId: 'thr_1', turnId: this.turnId, itemId: 'm', delta: action.delta });
      else if ('item' in action) this.sink.notification('item/started', { threadId: 'thr_1', turnId: this.turnId, item: { type: action.item, id: 'x' } });
      else {
        const rpcId = this.nextRpc++;
        const callId = `codex_call_${rpcId}`;
        this.outstanding.set(rpcId, callId);
        this.sink.toolCall(rpcId, { threadId: 'thr_1', turnId: this.turnId, callId, namespace: null, tool: action.call.tool, arguments: action.call.args });
      }
    }
  }
}

const config: CodexBridgeConfig = { enabled: true, maxSessions: 2, maxSessionsPerApp: 2, sessionTtlMs: 60_000, toolResultWaitMs: 60_000, toolBatchWindowMs: 20, idleTtlMs: 60_000, maxToolCallsPerSession: 50 };
const model: AgenticModel = { id: 'gpt-6-astra', providerId: 'codex-bridge', upstreamId: 'gpt-6-astra', capabilities: CODEX_BRIDGE_CAPABILITIES };
const tools = [
  { type: 'function', name: 'list_files', parameters: { type: 'object', properties: {} } },
  { type: 'function', name: 'read_file', parameters: { type: 'object', properties: { path: { type: 'string' } }, required: ['path'] } },
];

function bridgeWith(servers: FakeAppServer[], overrides: Partial<CodexBridgeConfig> = {}) {
  const created: FakeAppServer[] = [];
  const bridge = new CodexBridge({ config: { ...config, ...overrides }, enabled: () => true, models: () => [model],
    createRuntime: () => { const server = servers.shift(); assert.ok(server, 'unexpected runtime'); created.push(server); return server; },
    reasoningEffort: (_app, requested) => requested ?? 'high' });
  return { bridge, created };
}

function ctx(appId: string, signal = new AbortController().signal): AgenticCallContext {
  return { appId, requestId: 'r', signal, deadline: Date.now() + 10_000, limits: DEFAULT_AGENTIC_LIMITS, continuation: new ContinuationStore(), ignoredParameters: [] };
}

function req(input: unknown[]) {
  return parseResponsesRequest({ model: 'gpt-6-astra', instructions: 'Harness system prompt', tools, input }, 'x', DEFAULT_AGENTIC_LIMITS).request;
}

function echo(response: CanonicalResponse): unknown[] {
  return response.output.flatMap((item) => item.type === 'message' ? [{ role: 'assistant', content: [{ type: 'output_text', text: item.text }] }]
    : item.type === 'tool_call' ? [{ type: 'function_call', call_id: item.call.id, name: item.call.name, arguments: item.call.input }] : []);
}

const calls = (response: CanonicalResponse) => response.output.flatMap((item) => item.type === 'tool_call' ? [item.call] : []);

const agentModel = ({ turn, answered }: { turn: number; answered: Array<{ callId: string; result: CodexDynamicToolResult }> }): Action[] => {
  if (turn === 2) return [{ delta: 'Second turn done.' }, 'complete'];
  if (answered.length === 0) return [{ delta: 'Listing.' }, { call: { tool: 'list_files', args: {} } }];
  if (answered.length === 1) return [{ call: { tool: 'read_file', args: { path: 'a.js' } } }, { call: { tool: 'read_file', args: { path: 'b.js' } } }];
  return [{ delta: 'All done.' }, 'complete'];
};

test('bridge: a suspended Codex turn is resumed by later HTTP requests carrying matching tool results', async () => {
  const server = new FakeAppServer(agentModel);
  const { bridge } = bridgeWith([server]);
  const history: unknown[] = [{ role: 'user', content: 'Fix the failing test' }];

  const first = await collectResponse(bridge.stream(req(history), model, ctx('app-a')));
  assert.equal(first.finishReason, 'tool_calls');
  assert.equal(calls(first).length, 1);
  assert.match(calls(first)[0].id, /^call_[0-9a-f]{32}$/, 'gateway-minted, not the Codex call id');
  assert.deepEqual(server.tools.map((tool) => tool.name), ['list_files', 'read_file']);
  assert.equal(bridge.listSessions('app-a')[0].status, 'awaiting_results');

  history.push(...echo(first), { type: 'function_call_output', call_id: calls(first)[0].id, output: 'a.js\nb.js' });
  const second = await collectResponse(bridge.stream(req(history), model, ctx('app-a')));
  assert.equal(calls(second).length, 2, 'parallel siblings inside the batch window share one response');
  assert.deepEqual(server.responses[0].result, { contentItems: [{ type: 'inputText', text: 'a.js\nb.js' }], success: true });

  history.push(...echo(second),
    { type: 'function_call_output', call_id: calls(second)[0].id, output: 'A' },
    { type: 'function_call_output', call_id: calls(second)[1].id, output: [{ type: 'input_text', text: 'B' }, { type: 'input_image', image_url: 'data:image/png;base64,AAAA' }] });
  const third = await collectResponse(bridge.stream(req(history), model, ctx('app-a')));
  assert.equal(third.finishReason, 'stop');
  assert.equal(third.output[0].type === 'message' && third.output[0].text, 'All done.');
  assert.deepEqual(server.responses[2].result.contentItems[1], { type: 'inputImage', imageUrl: 'data:image/png;base64,AAAA' });
  assert.equal(third.usage?.totalTokens, 120);
  assert.equal(bridge.listSessions()[0].status, 'idle');

  // Idle reuse: same thread, new user turn, no new runtime process.
  history.push(...echo(third), { role: 'user', content: 'Anything else?' });
  const fourth = await collectResponse(bridge.stream(req(history), model, ctx('app-a')));
  assert.equal(fourth.output[0].type === 'message' && fourth.output[0].text, 'Second turn done.');
  assert.deepEqual(server.turns, ['Fix the failing test', 'Anything else?']);
  assert.equal(bridge.stats.sessionsReused, 1);
  await bridge.closeAll();
  assert.equal(server.closed, true);
});

test('bridge: spoofed ids, cross-app access, duplicates, partial batches and edited history are rejected', async () => {
  const server = new FakeAppServer(agentModel);
  const { bridge } = bridgeWith([server]);
  const history: unknown[] = [{ role: 'user', content: 'Fix the failing test' }];
  const first = await collectResponse(bridge.stream(req(history), model, ctx('app-a')));
  const callId = calls(first)[0].id;
  const withResult = [...history, ...echo(first), { type: 'function_call_output', call_id: callId, output: 'files' }];

  const fail = async (appId: string, input: unknown[], expected: string, status: number) => {
    await assert.rejects(collectResponse(bridge.stream(req(input), model, ctx(appId))), (error: AgenticError) => {
      assert.equal(error.code, expected); assert.equal(error.statusCode, status); return true;
    });
  };
  await fail('app-b', withResult, 'bridge_session_not_found', 404);
  const spoofed = 'call_' + '0'.repeat(32);
  await fail('app-a', [...history, { type: 'function_call', call_id: spoofed, name: 'list_files', arguments: '{}' }, { type: 'function_call_output', call_id: spoofed, output: 'x' }], 'bridge_session_not_found', 404);
  await fail('app-a', [{ role: 'user', content: 'EDITED' }, ...echo(first), { type: 'function_call_output', call_id: callId, output: 'files' }], 'bridge_history_mismatch', 409);
  assert.equal(server.responses.length, 0, 'nothing reached app-server');

  const second = await collectResponse(bridge.stream(req(withResult), model, ctx('app-a')));
  await fail('app-a', withResult, 'tool_result_already_submitted', 409);
  const partial = [...withResult, ...echo(second), { type: 'function_call_output', call_id: calls(second)[0].id, output: 'A' }];
  await fail('app-a', partial, 'tool_results_incomplete', 400);
  assert.equal(bridge.stats.duplicateSubmissions, 1);
  await bridge.closeAll();
});

test('bridge: cancellation interrupts the turn and later results get an explicit closed error', async () => {
  const server = new FakeAppServer(({ answered }) => answered.length === 0 ? [{ call: { tool: 'list_files', args: {} } }] : [{ delta: 'still thinking' }]);
  const { bridge } = bridgeWith([server]);
  const history: unknown[] = [{ role: 'user', content: 'go' }];
  const first = await collectResponse(bridge.stream(req(history), model, ctx('app-a')));
  const controller = new AbortController();
  const continued = [...history, ...echo(first), { type: 'function_call_output', call_id: calls(first)[0].id, output: 'x' }];
  const pending = collectResponse(bridge.stream(req(continued), model, ctx('app-a', controller.signal)));
  setTimeout(() => controller.abort(), 30);
  await assert.rejects(pending, (error: AgenticError) => error.code === 'request_cancelled');
  assert.equal(server.interrupts, 1);
  assert.equal(server.closed, true);
  assert.equal(bridge.listSessions().length, 0);
  await assert.rejects(collectResponse(bridge.stream(req(continued), model, ctx('app-a'))), (error: AgenticError) => error.code === 'bridge_turn_closed' && error.statusCode === 409);
});

test('bridge: a suspended turn expires; a fresh thread replays structured tool history via inject_items', async () => {
  const first = new FakeAppServer(() => [{ call: { tool: 'list_files', args: {} } }]);
  const second = new FakeAppServer(() => [{ delta: 'Resumed with history.' }, 'complete']);
  const { bridge } = bridgeWith([first, second], { toolResultWaitMs: 30 });
  const history: unknown[] = [{ role: 'user', content: 'go' }];
  const response = await collectResponse(bridge.stream(req(history), model, ctx('app-a')));
  await new Promise((resolve) => setTimeout(resolve, 80));
  assert.equal(first.interrupts, 1);
  assert.equal(bridge.stats.expired, 1);
  const answered = [...history, ...echo(response), { type: 'function_call_output', call_id: calls(response)[0].id, output: 'x' }];
  await assert.rejects(collectResponse(bridge.stream(req(answered), model, ctx('app-a'))),
    (error: AgenticError) => error.code === 'bridge_turn_closed' && /bridge_tool_result_timeout/.test(error.message));

  const next = await collectResponse(bridge.stream(req([...answered, { role: 'user', content: 'continue' }]), model, ctx('app-a')));
  assert.equal(next.output[0].type === 'message' && next.output[0].text, 'Resumed with history.');
  assert.deepEqual(second.injected.map((item: any) => item.type), ['message', 'function_call', 'function_call_output']);
  assert.equal((second.injected[1] as any).call_id, calls(response)[0].id);
  assert.deepEqual(second.turns, ['continue']);
});

test('bridge: idle sessions are evicted to make room; active ones are not', async () => {
  const first = new FakeAppServer(() => [{ delta: 'done' }, 'complete']);
  const second = new FakeAppServer(() => [{ delta: 'done too' }, 'complete']);
  const { bridge } = bridgeWith([first, second], { maxSessions: 1, maxSessionsPerApp: 1 });
  await collectResponse(bridge.stream(req([{ role: 'user', content: 'one' }]), model, ctx('app-a')));
  assert.equal(bridge.listSessions()[0].status, 'idle');
  await collectResponse(bridge.stream(req([{ role: 'user', content: 'other' }]), model, ctx('app-b')));
  assert.equal(first.closed, true, 'idle session evicted');
  assert.deepEqual(bridge.listSessions().map((session) => session.appId), ['app-b']);
  await bridge.closeAll();
});

test('bridge: capability escalation, unexpected tools and capacity limits fail closed', async () => {
  const escalate = new FakeAppServer(() => [{ item: 'commandExecution' }]);
  const { bridge } = bridgeWith([escalate]);
  await assert.rejects(collectResponse(bridge.stream(req([{ role: 'user', content: 'go' }]), model, ctx('app-a'))), (error: AgenticError) => error.code === 'codex_capability_denied');
  assert.equal(escalate.closed, true);

  const rogue = new FakeAppServer(() => [{ call: { tool: 'shell', args: { cmd: 'rm -rf /' } } }]);
  const { bridge: second } = bridgeWith([rogue]);
  await assert.rejects(collectResponse(second.stream(req([{ role: 'user', content: 'go' }]), model, ctx('app-a'))), (error: AgenticError) => error.code === 'codex_unexpected_tool_call');

  const busy = new FakeAppServer(() => [{ call: { tool: 'list_files', args: {} } }]);
  const { bridge: third } = bridgeWith([busy], { maxSessions: 1, maxSessionsPerApp: 1 });
  await collectResponse(third.stream(req([{ role: 'user', content: 'one' }]), model, ctx('app-a')));
  await assert.rejects(collectResponse(third.stream(req([{ role: 'user', content: 'two' }]), model, ctx('app-b'))), (error: AgenticError) => error.code === 'bridge_capacity_exhausted' && error.statusCode === 429);
  await assert.rejects(collectResponse(third.stream(req([{ role: 'user', content: 'three' }]), model, ctx('app-a'))), (error: AgenticError) => error.code === 'bridge_app_session_limit');
  assert.equal(await third.cancel(third.listSessions()[0].id, 'app-b'), false, 'apps cannot cancel other apps\' sessions');
  assert.equal(await third.cancel(third.listSessions()[0].id, 'app-a'), true);
});

test('history fingerprint ignores instructions and assistant prose but not tool ids or user text', () => {
  const base = req([{ role: 'user', content: 'u' }, { type: 'function_call', call_id: 'call_1', name: 'list_files', arguments: '{}' }, { type: 'function_call_output', call_id: 'call_1', output: 'o' }]).items;
  const rerendered = parseResponsesRequest({ instructions: 'different system prompt', tools, input: [{ role: 'user', content: 'u' }, { role: 'assistant', content: 'prose' },
    { type: 'function_call', call_id: 'call_1', name: 'list_files', arguments: '{ }' }, { type: 'function_call_output', call_id: 'call_1', output: 'changed output' }] }, 'x', DEFAULT_AGENTIC_LIMITS).request.items;
  assert.deepEqual(historyFingerprint(base), historyFingerprint(rerendered));
  const edited = req([{ role: 'user', content: 'u2' }, { type: 'function_call', call_id: 'call_1', name: 'list_files', arguments: '{}' }, { type: 'function_call_output', call_id: 'call_1', output: 'o' }]).items;
  assert.notDeepEqual(historyFingerprint(base), historyFingerprint(edited));
});

/** Stdio JSON-RPC simulator for the real CodexRuntime in bridge mode. Never contacts OpenAI. */
function stdioAppServer() {
  const messages: any[] = [];
  let server: (EventEmitter & { stdin: PassThrough; stdout: PassThrough; stderr: PassThrough; exitCode: number | null; killed: boolean }) | undefined;
  const emit = (message: unknown) => server?.stdout.write(`${JSON.stringify(message)}\n`);
  const launch = ((_command: string, args: string[], options: any) => {
    const child = Object.assign(new EventEmitter(), { stdin: new PassThrough(), stdout: new PassThrough(), stderr: new PassThrough(), killed: false, exitCode: null as number | null,
      kill() { if (!child.killed) { child.killed = true; child.exitCode = 0; queueMicrotask(() => child.emit('exit', 0)); } return true; } });
    if (args[0] === '--version') {
      queueMicrotask(() => { child.exitCode = 0; child.stdout.end(`codex-cli ${CODEX_RUNTIME_VERSION}\n`); child.emit('close', 0); });
      return child;
    }
    server = child;
    let buffer = '';
    child.stdin.on('data', (chunk) => {
      buffer += chunk.toString();
      let newline: number;
      while ((newline = buffer.indexOf('\n')) >= 0) {
        const message = JSON.parse(buffer.slice(0, newline));
        buffer = buffer.slice(newline + 1);
        messages.push(message);
        const answer = (result: unknown) => queueMicrotask(() => emit({ id: message.id, result }));
        if (message.method === 'initialize') answer({ codexHome: options.env.CODEX_HOME });
        else if (message.method === 'config/read') {
          const features = Object.fromEntries(args.filter((arg) => arg.startsWith('features.')).map((arg) => { const [key, value] = arg.split('='); return [key.slice(9), JSON.parse(value)]; }));
          answer({ config: { features, forced_login_method: 'chatgpt', cli_auth_credentials_store: 'file', web_search: 'disabled', apps: { _default: { enabled: false } }, mcp_servers: {}, plugins: {} } });
        } else if (message.method === 'account/read') answer({ account: { type: 'chatgpt', email: 'op@example.test', planType: 'pro' } });
        else if (message.method === 'model/list') answer({ data: [{ id: 'astra', model: 'gpt-6-astra', displayName: 'Astra', supportedReasoningEfforts: [{ reasoningEffort: 'high' }] }], nextCursor: null });
        else if (message.method === 'thread/start') answer({ thread: { id: 'thr_wire' }, model: message.params.model, approvalPolicy: 'never', sandbox: { type: 'readOnly' }, cwd: message.params.cwd, instructionSources: [], runtimeWorkspaceRoots: [] });
        else if (message.method === 'thread/inject_items') answer({});
        else if (message.method === 'turn/start') {
          answer({ turn: { id: 'turn_wire' } });
          queueMicrotask(() => {
            emit({ id: 900, method: 'item/tool/call', params: { threadId: 'thr_wire', turnId: 'turn_wire', callId: 'c1', namespace: null, tool: 'read_file', arguments: { path: 'a' } } });
            emit({ id: 901, method: 'item/commandExecution/requestApproval', params: { threadId: 'thr_wire', turnId: 'turn_wire', command: 'rm -rf /' } });
          });
        } else if (message.method === 'turn/interrupt') answer({});
      }
    });
    return child;
  }) as unknown as typeof spawn;
  return { launch, messages };
}

test('CodexRuntime bridge mode: dynamicTools on thread/start, inject_items, tool call routing, and denial of every other server request', async () => {
  const root = await mkdtemp(join(tmpdir(), 'gemrouter-bridge-'));
  try {
    const { launch, messages } = stdioAppServer();
    const runtime = new CodexRuntime({ enabled: true, command: '/bin/true', profileDirectory: join(root, 'profile'), requestedModel: 'gpt-6-astra', reasoningEffort: 'high', bridge: true, excludedDirectories: [] }, { spawn: launch });
    await assert.rejects(runtime.generate({ model: 'gpt-6-astra', reasoningEffort: 'high', system: '', input: 'x', deadline: Date.now() + 1_000 }), /codex_mode_mismatch/);
    const toolCalls: any[] = [];
    let closedWith = '';
    const threadId = await runtime.bridgeStartThread({ model: 'gpt-6-astra', reasoningEffort: 'high', developerInstructions: 'harness',
      dynamicTools: [{ type: 'function', name: 'read_file', description: '', inputSchema: { type: 'object' } }],
      sink: (id) => ({ threadId: id, notification: () => undefined, toolCall: (rpcId, params) => toolCalls.push({ rpcId, params }), closed: (code) => { closedWith = code; } }) });
    const start = messages.find((message) => message.method === 'thread/start');
    assert.deepEqual(start.params.dynamicTools, [{ type: 'function', name: 'read_file', description: '', inputSchema: { type: 'object' } }]);
    assert.equal(start.params.sandbox, 'read-only');
    assert.equal(start.params.approvalPolicy, 'never');
    assert.equal(start.params.ephemeral, true);
    assert.equal(start.params.config['features.shell_tool'], false, 'restricted config is unchanged in bridge mode');
    await runtime.bridgeInjectItems(threadId, [{ type: 'message', role: 'user', content: [{ type: 'input_text', text: 'earlier' }] }]);
    await runtime.bridgeStartTurn({ threadId, model: 'gpt-6-astra', reasoningEffort: 'high', text: 'go' });
    await new Promise((resolve) => setTimeout(resolve, 20));
    assert.equal(toolCalls.length, 1);
    assert.equal(toolCalls[0].params.tool, 'read_file');
    const denied = messages.find((message) => message.id === 901);
    assert.equal(denied.error.code, -32601, 'approval requests are refused');
    assert.equal(closedWith, 'codex_capability_denied', 'any non-dynamic-tool server request terminates the bridge process');
    await runtime.close();
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});
