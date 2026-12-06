#!/usr/bin/env node
// Deterministic app-server protocol fixture with dynamic tools (contract of codex-cli 0.159.3).
// Never authenticates or contacts any service. A thread started with dynamicTools behaves like a
// coding model that fixes a failing test using only the client-declared tools.
import readline from 'node:readline';
if (process.argv.includes('--version')) { console.log('codex-cli 0.159.3'); process.exit(0); }
const send = (message) => process.stdout.write(JSON.stringify(message) + '\n');
const models = ['gpt-6-astra'];
const threads = new Map();
const outstanding = new Map();
let sequence = 0;
let rpc = 10_000;

const FIX = 'export function sum(a, b) {\n  return a + b;\n}\n';

function step(thread) {
  const context = { threadId: thread.id, turnId: thread.turnId };
  const call = (tool, args) => {
    const id = ++rpc;
    const callId = `codex-call-${id}`;
    outstanding.set(id, { thread, callId });
    send({ method: 'item/started', params: { ...context, item: { type: 'dynamicToolCall', id: callId, tool, arguments: args, status: 'inProgress' } } });
    send({ id, method: 'item/tool/call', params: { ...context, callId, namespace: null, tool, arguments: args } });
  };
  const say = (text) => { for (const piece of text.match(/.{1,12}/gs) ?? []) send({ method: 'item/agentMessage/delta', params: { ...context, itemId: 'msg-' + thread.turnId, delta: piece } }); };
  const complete = () => {
    send({ method: 'thread/tokenUsage/updated', params: { ...context, tokenUsage: { total: { inputTokens: 500 * thread.stage, outputTokens: 50 * thread.stage, totalTokens: 550 * thread.stage } } } });
    send({ method: 'turn/completed', params: { threadId: thread.id, turn: { id: thread.turnId, status: 'completed', items: [] } } });
  };
  const last = thread.results.at(-1)?.text ?? '';
  thread.stage += 1;
  if (thread.followUp) { say('Nothing else is failing.'); complete(); return; }
  switch (thread.stage) {
    case 1: say('Inspecting the repository.'); call('list_files', {}); break;
    case 2: call('read_file', { path: 'src/sum.js' }); call('read_file', { path: 'test/sum.test.js' }); break;
    case 3: call('run_tests', {}); break;
    case 4: if (/fail [1-9]/.test(last)) call('write_file', { path: 'src/sum.js', content: FIX }); else { say('Tests already pass.'); complete(); } break;
    case 5: call('run_tests', {}); break;
    default: say(/fail 0/.test(last) ? 'Fixed sum(): it subtracted instead of adding. All tests pass.' : 'Tests still fail.'); complete();
  }
}

readline.createInterface({ input: process.stdin }).on('line', (line) => {
  const message = JSON.parse(line);
  if (message.id !== undefined && !message.method) {
    const pending = outstanding.get(message.id);
    if (!pending) return;
    outstanding.delete(message.id);
    const text = (message.result?.contentItems ?? []).map((item) => item.text ?? '').join('\n');
    pending.thread.results.push({ callId: pending.callId, success: message.result?.success, text });
    send({ method: 'item/completed', params: { threadId: pending.thread.id, turnId: pending.thread.turnId, item: { type: 'dynamicToolCall', id: pending.callId, status: message.result?.success ? 'completed' : 'failed' } } });
    if (![...outstanding.values()].some((entry) => entry.thread === pending.thread)) setTimeout(() => step(pending.thread), 5);
    return;
  }
  if (message.id === undefined) return;
  const reply = (result) => send({ id: message.id, result });
  const params = message.params ?? {};
  if (message.method === 'initialize') reply({ codexHome: process.env.CODEX_HOME });
  else if (message.method === 'config/read') {
    const features = Object.fromEntries(process.argv.filter((a) => a.startsWith('features.')).map((a) => { const [key, value] = a.split('='); return [key.slice(9), JSON.parse(value)]; }));
    reply({ config: { features, forced_login_method: 'chatgpt', cli_auth_credentials_store: 'file', web_search: 'disabled', apps: { _default: { enabled: false } }, mcp_servers: {}, plugins: {} } });
  } else if (message.method === 'account/read') reply({ account: { type: 'chatgpt', email: 'fixture@example.test', planType: 'pro' } });
  else if (message.method === 'model/list') reply({ data: models.map((model) => ({ id: model, model, displayName: model, supportedReasoningEfforts: ['low', 'high'].map((reasoningEffort) => ({ reasoningEffort })) })), nextCursor: null });
  else if (message.method === 'account/rateLimits/read') reply({ rateLimitsByLimitId: { codex: { limitId: 'codex', primary: { usedPercent: 5, windowDurationMins: 300, resetsAt: Math.floor(Date.now() / 1000) + 3600 } } } });
  else if (message.method === 'account/usage/read') reply({ summary: { lifetimeTokens: 1 }, dailyUsageBuckets: [] });
  else if (message.method === 'thread/start') {
    const id = 'thread-' + (++sequence);
    threads.set(id, { id, tools: params.dynamicTools ?? [], injected: [], results: [], stage: 0, turnId: null, followUp: false });
    reply({ thread: { id }, model: params.model, cwd: params.cwd, approvalPolicy: 'never', sandbox: { type: 'readOnly' }, runtimeWorkspaceRoots: [], instructionSources: [] });
  } else if (message.method === 'thread/inject_items') { threads.get(params.threadId)?.injected.push(...params.items); reply({}); }
  else if (message.method === 'turn/start') {
    const thread = threads.get(params.threadId);
    const turnId = 'turn-' + (++sequence);
    if (!thread || thread.tools.length === 0) {
      reply({ turn: { id: turnId } });
      send({ method: 'turn/completed', params: { threadId: params.threadId, turn: { id: turnId, status: 'completed', items: [{ type: 'agentMessage', phase: 'final_answer', id: 'a', text: 'CODEX_PROVIDER_OK' }] } } });
      return;
    }
    thread.followUp = thread.turnId !== null;
    thread.turnId = turnId;
    reply({ turn: { id: turnId } });
    send({ method: 'turn/started', params: { threadId: thread.id, turnId, turn: { id: turnId } } });
    setTimeout(() => step(thread), 5);
  } else if (message.method === 'turn/steer') reply({ turnId: params.expectedTurnId });
  else if (message.method === 'turn/interrupt') {
    reply({});
    send({ method: 'turn/completed', params: { threadId: params.threadId, turn: { id: params.turnId, status: 'interrupted', items: [] } } });
  } else reply({});
});
