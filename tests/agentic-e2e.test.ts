import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { once } from 'node:events';
import { chmod, mkdir, mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import { createServer, type IncomingMessage } from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

/**
 * End-to-end agentic transport. A scripted model (mock OpenAI-compatible upstream, a Gemini
 * generateContent mock, and a Codex app-server fixture for Mode B) fixes a failing test in a
 * temporary repository. Only this test's harness executes tools; the gateway only transports.
 */

const FLASH = 'gemini-3.8-flash';
const BUGGY = 'export function sum(a, b) {\n  return a - b;\n}\n';
const FIX = 'export function sum(a, b) {\n  return a + b;\n}\n';

const TOOLS = [
  { type: 'function', function: { name: 'list_files', description: 'List repository files', parameters: { type: 'object', properties: {}, additionalProperties: false } } },
  { type: 'function', function: { name: 'read_file', description: 'Read a file', parameters: { type: 'object', properties: { path: { type: 'string' } }, required: ['path'], additionalProperties: false }, strict: true } },
  { type: 'function', function: { name: 'write_file', description: 'Write a file', parameters: { type: 'object', properties: { path: { type: 'string' }, content: { type: 'string' } }, required: ['path', 'content'] } } },
  { type: 'function', function: { name: 'run_tests', description: 'Run the test suite', parameters: { type: 'object', properties: {} } } },
];
const RESPONSES_TOOLS = TOOLS.map((tool) => ({ type: 'function', ...tool.function }));
const ANTHROPIC_TOOLS = TOOLS.map((tool) => ({ name: tool.function.name, description: tool.function.description, input_schema: tool.function.parameters }));

type Call = { id: string; name: string; arguments: string };

async function makeRepo(root: string): Promise<string> {
  const repo = path.join(root, 'repo');
  await rm(repo, { recursive: true, force: true });
  await mkdir(path.join(repo, 'src'), { recursive: true });
  await mkdir(path.join(repo, 'test'), { recursive: true });
  await writeFile(path.join(repo, 'package.json'), '{"type":"module"}\n');
  await writeFile(path.join(repo, 'src/sum.js'), BUGGY);
  await writeFile(path.join(repo, 'test/sum.test.js'), "import assert from 'node:assert/strict';\nimport { test } from 'node:test';\nimport { sum } from '../src/sum.js';\ntest('sum adds', () => assert.equal(sum(2, 3), 5));\n");
  return repo;
}

function runTests(repo: string): string {
  const result = spawnSync(process.execPath, ['--test'], { cwd: repo, encoding: 'utf8', env: { PATH: process.env.PATH } });
  const output = `${result.stdout}${result.stderr}`;
  const pass = Number(/ℹ pass (\d+)/.exec(output)?.[1] ?? 0);
  const fail = Number(/ℹ fail (\d+)/.exec(output)?.[1] ?? 0);
  return `pass ${pass} fail ${fail}\n${output.slice(-400)}`;
}

/** The external harness: the only component that touches the repository. */
async function execute(repo: string, call: Call): Promise<{ ok: boolean; text: string }> {
  const args = call.arguments ? JSON.parse(call.arguments) : {};
  const resolveInRepo = (relative: string) => {
    const target = path.resolve(repo, relative);
    if (!target.startsWith(repo + path.sep)) throw new Error('path escapes repository');
    return target;
  };
  try {
    if (call.name === 'list_files') {
      const entries = await readdir(repo, { recursive: true, withFileTypes: true });
      return { ok: true, text: entries.filter((entry) => entry.isFile()).map((entry) => path.relative(repo, path.join(entry.parentPath, entry.name))).sort().join('\n') };
    }
    if (call.name === 'read_file') return { ok: true, text: await readFile(resolveInRepo(args.path), 'utf8') };
    if (call.name === 'write_file') { await writeFile(resolveInRepo(args.path), args.content); return { ok: true, text: `wrote ${args.path}` }; }
    if (call.name === 'run_tests') return { ok: true, text: runTests(repo) };
    return { ok: false, text: `unknown tool ${call.name}` };
  } catch (error) {
    return { ok: false, text: error instanceof Error ? error.message : String(error) };
  }
}

/** Scripted model decisions from the OpenAI-format conversation the upstream receives. */
function decide(messages: any[]): { text?: string; calls?: Array<{ name: string; args: unknown }> } {
  const system = messages.filter((message) => message.role === 'system').map((message) => message.content).join('\n');
  const batches = messages.filter((message) => message.role === 'assistant' && message.tool_calls?.length).length;
  const last = [...messages].reverse().find((message) => message.role === 'tool')?.content ?? '';
  if (system.includes('FAILURE_DRILL')) {
    return batches === 0 ? { calls: [{ name: 'read_file', args: { path: 'src/missing.js' } }] } : { text: `The file does not exist (${String(last).includes('ENOENT') ? 'ENOENT' : 'unknown'}).` };
  }
  switch (batches) {
    case 0: return { text: 'Inspecting the repository.', calls: [{ name: 'list_files', args: {} }] };
    case 1: return { calls: [{ name: 'read_file', args: { path: 'src/sum.js' } }, { name: 'read_file', args: { path: 'test/sum.test.js' } }] };
    case 2: return { calls: [{ name: 'run_tests', args: {} }] };
    case 3: return /fail [1-9]/.test(last) ? { calls: [{ name: 'write_file', args: { path: 'src/sum.js', content: FIX } }] } : { text: 'Tests already pass.' };
    case 4: return { calls: [{ name: 'run_tests', args: {} }] };
    default: return { text: /fail 0/.test(last) ? 'Fixed sum(): it subtracted instead of adding. All tests pass.' : 'Tests still fail.' };
  }
}

async function body(req: IncomingMessage): Promise<any> {
  let raw = '';
  for await (const chunk of req) raw += chunk;
  return raw ? JSON.parse(raw) : {};
}

test('agentic gateway transports multi-step tool loops end to end without touching the repository', { timeout: 120_000 }, async (t) => {
  const dir = await mkdtemp(path.join(tmpdir(), 'gemrouter-agentic-e2e-'));
  const geminiKey = randomBytes(24).toString('hex'), admin = randomBytes(24).toString('hex'), bootstrap = randomBytes(24).toString('hex');
  const upstreamKey = randomBytes(24).toString('hex');
  const upstreamBodies: string[] = [];
  const upstreamClosed: number[] = [];
  const geminiBodies: any[] = [];
  const upstream = createServer(async (req, res) => {
    const url = new URL(req.url!, 'http://localhost');
    const json = (status: number, payload: unknown) => { res.writeHead(status, { 'content-type': 'application/json' }); res.end(JSON.stringify(payload)); };
    if (url.pathname.startsWith('/v1beta/')) {
      if (req.headers['x-goog-api-key'] !== geminiKey && url.searchParams.get('key') !== geminiKey) return json(401, {});
      if (url.pathname === '/v1beta/models') return json(200, { models: [{ name: `models/${FLASH}`, supportedGenerationMethods: ['generateContent'] }] });
      const payload = await body(req);
      geminiBodies.push(payload);
      const usageMetadata = { promptTokenCount: 30, candidatesTokenCount: 5, totalTokenCount: 35 };
      if (!payload.tools) return json(200, { modelVersion: FLASH, candidates: [{ content: { parts: [{ text: 'OK' }] }, finishReason: 'STOP' }], usageMetadata });
      const answered = payload.contents.some((content: any) => content.parts.some((part: any) => part.functionResponse));
      return json(200, { modelVersion: FLASH, usageMetadata, candidates: [{ finishReason: 'STOP', content: { role: 'model', parts: answered
        ? [{ text: 'Gemini read it.' }]
        : [{ text: 'secret reasoning', thought: true }, { functionCall: { name: 'read_file', args: { path: 'src/sum.js' }, id: 'gem-1' }, thoughtSignature: 'SIG-1' }] } }] });
    }
    if (url.pathname !== '/v1/chat/completions') return json(404, {});
    if (req.headers.authorization !== `Bearer ${upstreamKey}`) return json(401, { error: { message: 'bad key' } });
    const raw = await body(req);
    upstreamBodies.push(JSON.stringify(raw));
    const slow = raw.messages.some((message: any) => typeof message.content === 'string' && message.content.includes('SLOW'));
    const decision = slow ? { text: 'x'.repeat(40) } : decide(raw.messages);
    const calls = (decision.calls ?? []).map((call, index) => ({ index, id: `upstream_${index}`, name: call.name, args: JSON.stringify(call.args) }));
    const finish = calls.length ? 'tool_calls' : 'stop';
    if (!raw.stream) {
      return json(200, { id: 'up', object: 'chat.completion', choices: [{ index: 0, finish_reason: finish, message: { role: 'assistant', content: decision.text ?? null,
        ...(calls.length ? { tool_calls: calls.map((call) => ({ id: call.id, type: 'function', function: { name: call.name, arguments: call.args } })) } : {}) } }],
      usage: { prompt_tokens: 100, completion_tokens: 10, total_tokens: 110 } });
    }
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    res.on('close', () => upstreamClosed.push(Date.now()));
    const chunk = (delta: unknown, finishReason: string | null = null) => res.write(`data: ${JSON.stringify({ id: 'up', object: 'chat.completion.chunk', choices: [{ index: 0, delta, finish_reason: finishReason }] })}\n\n`);
    chunk({ role: 'assistant' });
    if (decision.text) {
      for (const piece of decision.text.match(/.{1,10}/g) ?? []) {
        if (res.destroyed) return;
        chunk({ content: piece });
        if (slow) await new Promise((resolve) => setTimeout(resolve, 100));
      }
    }
    for (const call of calls) {
      const middle = Math.floor(call.args.length / 2);
      chunk({ tool_calls: [{ index: call.index, id: call.id, type: 'function', function: { name: call.name, arguments: call.args.slice(0, middle) } }] });
      chunk({ tool_calls: [{ index: call.index, function: { arguments: call.args.slice(middle) } }] });
    }
    chunk({}, finish);
    res.write(`data: ${JSON.stringify({ id: 'up', choices: [], usage: { prompt_tokens: 100, completion_tokens: 10, total_tokens: 110 } })}\n\n`);
    res.end('data: [DONE]\n\n');
  });
  upstream.listen(0, '127.0.0.1');
  await once(upstream, 'listening');
  const upstreamOrigin = `http://127.0.0.1:${(upstream.address() as AddressInfo).port}`;

  const root = fileURLToPath(new URL('..', import.meta.url));
  const fixture = path.join(dir, 'codex-fixture');
  await writeFile(fixture, (await readFile(path.join(root, 'tests/helpers/codex-bridge-fixture.mjs'), 'utf8')).replace(/^#![^\n]*/, '#!' + process.execPath));
  await chmod(fixture, 0o700);
  const appRoot = path.join(dir, 'router');
  const server = spawn(process.execPath, ['--import', 'tsx', 'src/index.ts'], { cwd: root, stdio: ['ignore', 'pipe', 'pipe'], env: {
    PATH: process.env.PATH, DOTENV_CONFIG_PATH: path.join(dir, 'no-env'), HOST: '127.0.0.1', PORT: '0',
    GEMROUTER_ROOT_DIR: appRoot, GEMROUTER_DATA_DIR: path.join(appRoot, 'data'),
    GEMROUTER_ADMIN_TOKEN: admin, GEMROUTER_BOOTSTRAP_API_KEY: bootstrap, GEMROUTER_BOOTSTRAP_MODEL_ACCESS: 'custom', GEMROUTER_BOOTSTRAP_ALLOWED_MODELS: FLASH,
    GEMROUTER_FREE_TIER_TEXT_MODELS: FLASH, GEMROUTER_TEXT_FALLBACK_MODELS: FLASH,
    GEMROUTER_GEMINI_API_BASE_URL: upstreamOrigin, GEMROUTER_GEMINI_API_ACCOUNT_MODELS_REFRESH_MS: '0',
    GEMROUTER_GEMINI_API_KEYS_JSON: JSON.stringify([{ id: 'fixture', key: geminiKey, models: [FLASH] }]),
    GEMROUTER_CODEX_ENABLED: 'true', GEMROUTER_CODEX_COMMAND: fixture, GEMROUTER_CODEX_PRIVATE_DIR: path.join(dir, 'private'),
    GEMROUTER_CODEX_QUOTA_REFRESH_MS: '300000',
    GEMROUTER_AGENTIC_ENABLED: 'true', GEMROUTER_AGENTIC_ANTHROPIC_ENABLED: 'true', GEMROUTER_CODEX_BRIDGE_ENABLED: 'true',
    GEMROUTER_CODEX_BRIDGE_BATCH_WINDOW_MS: '50', GEMROUTER_AGENTIC_GEMINI_MODELS: FLASH, GEMROUTER_AGENTIC_MAX_BODY_BYTES: String(1_048_576),
    MOCK_LLM_KEY: upstreamKey,
    GEMROUTER_AGENTIC_PROVIDERS: JSON.stringify([{ id: 'mockllm', label: 'Scripted mock', baseUrl: `${upstreamOrigin}/v1`, apiKeyEnv: 'MOCK_LLM_KEY',
      capabilities: { functionTools: true, parallelToolCalls: true, parallelToolCallsControl: true, toolChoiceRequired: true, toolChoiceNamed: true, streaming: 'native', streamingToolArguments: true },
      models: [{ id: 'coder' }] }]),
  } });
  t.after(async () => {
    if (server.exitCode === null && server.signalCode === null) { const exited = once(server, 'exit'); server.kill(); await exited; }
    await new Promise<void>((resolve) => upstream.close(() => resolve()));
    await rm(dir, { recursive: true, force: true });
  });
  let stderr = '';
  server.stderr.on('data', (chunk) => { stderr = (stderr + chunk).slice(-2000); });
  const origin = await new Promise<string>((resolve, reject) => {
    const timer = setTimeout(() => reject(Error('startup timeout ' + stderr)), 45_000);
    let log = '';
    server.stdout.on('data', (chunk) => { log += chunk; const found = /listening on (http:\/\/127\.0\.0\.1:\d+)/.exec(log)?.[1]; if (found) { clearTimeout(timer); resolve(found); } });
    server.once('exit', () => { clearTimeout(timer); reject(Error(stderr)); });
  });
  const call = (route: string, key: string, payload?: unknown, method = payload === undefined ? 'GET' : 'POST', signal?: AbortSignal) => fetch(origin + route, {
    method, headers: { authorization: `Bearer ${key}`, ...(payload !== undefined ? { 'content-type': 'application/json' } : {}) },
    body: payload === undefined ? undefined : JSON.stringify(payload), signal: signal ?? AbortSignal.timeout(30_000),
  });
  const createApp = async (name: string, extra: Record<string, unknown>) => {
    const response = await call('/admin/apps', admin, { name, modelAccess: 'custom', allowedModels: ['mockllm/coder', FLASH, 'gpt-6-astra'], allowedOrigins: ['*'],
      rateLimitPerMinute: 0, maxConcurrency: 4, codexEnabled: true, codexReasoningEffort: 'high', ...extra });
    assert.equal(response.status, 201, await response.clone().text());
    return (await response.json() as any).apiKey as string;
  };
  const agentKey = await createApp('agent', { agentic: { enabled: true, providers: ['mockllm', 'gemini-api'], codexBridge: true, messagesSurface: true } });
  const otherAgentKey = await createApp('other-agent', { agentic: { enabled: true, providers: ['mockllm'], codexBridge: true } });
  const plainKey = await createApp('plain', {});
  const narrowKey = await createApp('narrow', { agentic: { enabled: true, providers: ['mockllm'], toolAllowlist: ['read_*'] } });

  // ---- Chat Completions client (SSE) ----
  async function chatTurn(key: string, model: string, messages: unknown[]): Promise<{ text: string; calls: Call[]; finish: string; headers: Headers }> {
    const response = await call('/v1/chat/completions', key, { model, stream: true, stream_options: { include_usage: true }, tools: TOOLS, messages });
    assert.equal(response.status, 200, await response.clone().text());
    const raw = await response.text();
    let text = '', finish = '';
    const calls: Call[] = [];
    for (const line of raw.split('\n')) {
      if (!line.startsWith('data: ') || line === 'data: [DONE]') continue;
      const chunk = JSON.parse(line.slice(6));
      assert.equal(chunk.error, undefined, JSON.stringify(chunk.error));
      const choice = chunk.choices?.[0];
      if (!choice) continue;
      if (choice.delta?.content) text += choice.delta.content;
      for (const delta of choice.delta?.tool_calls ?? []) {
        calls[delta.index] ??= { id: '', name: '', arguments: '' };
        if (delta.id) calls[delta.index].id = delta.id;
        if (delta.function?.name) calls[delta.index].name = delta.function.name;
        if (delta.function?.arguments) calls[delta.index].arguments += delta.function.arguments;
      }
      if (choice.finish_reason) finish = choice.finish_reason;
    }
    assert.ok(raw.trimEnd().endsWith('data: [DONE]'));
    return { text, calls, finish, headers: response.headers };
  }

  async function chatLoop(key: string, model: string, repo: string) {
    const messages: any[] = [{ role: 'system', content: 'You are a coding agent.' }, { role: 'user', content: 'The test suite fails. Fix it.' }];
    const transcript: Array<{ text: string; calls: Call[]; finish: string }> = [];
    for (let turn = 0; turn < 10; turn += 1) {
      const result = await chatTurn(key, model, messages);
      transcript.push(result);
      if (result.finish !== 'tool_calls') break;
      messages.push({ role: 'assistant', content: result.text || null, tool_calls: result.calls.map((c) => ({ id: c.id, type: 'function', function: { name: c.name, arguments: c.arguments } })) });
      for (const c of result.calls) messages.push({ role: 'tool', tool_call_id: c.id, content: (await execute(repo, c)).text });
    }
    return { transcript, messages };
  }

  await t.test('existing text clients are unaffected', async () => {
    const response = await call('/v1/chat/completions', plainKey, { model: FLASH, messages: [{ role: 'user', content: 'Reply OK' }] });
    assert.equal(response.status, 200);
    assert.equal((await response.json() as any).choices[0].message.content, 'OK');
  });

  await t.test('Chat Completions (streaming) drives a six-step repair loop with parallel calls', async () => {
    const repo = await makeRepo(dir);
    const { transcript, messages } = await chatLoop(agentKey, 'mockllm/coder', repo);
    assert.equal(transcript.length, 6);
    assert.deepEqual(transcript.map((step) => step.finish), ['tool_calls', 'tool_calls', 'tool_calls', 'tool_calls', 'tool_calls', 'stop']);
    assert.equal(transcript[1].calls.length, 2, 'parallel read-only calls');
    assert.match(transcript[5].text, /All tests pass/);
    assert.match(runTests(repo), /pass 1 fail 0/);
    assert.equal(transcript[0].calls[0].id.startsWith('call_'), true);
    const lastUpstream = JSON.parse(upstreamBodies.at(-1)!);
    const toolIds = lastUpstream.messages.filter((message: any) => message.role === 'tool').map((message: any) => message.tool_call_id);
    assert.deepEqual(toolIds, messages.filter((message) => message.role === 'tool').map((message) => message.tool_call_id), 'ids preserved end to end');
  });

  await t.test('Responses API (non-streaming) carries function_call / function_call_output items', async () => {
    const repo = await makeRepo(dir);
    const input: any[] = [{ role: 'user', content: 'The test suite fails. Fix it.' }];
    let final: any;
    for (let turn = 0; turn < 10; turn += 1) {
      const response = await call('/v1/responses', agentKey, { model: 'mockllm/coder', instructions: 'You are a coding agent.', tools: RESPONSES_TOOLS, input, store: false });
      assert.equal(response.status, 200, await response.clone().text());
      final = await response.json();
      const calls = final.output.filter((item: any) => item.type === 'function_call');
      if (calls.length === 0) break;
      input.push(...final.output);
      for (const item of calls) input.push({ type: 'function_call_output', call_id: item.call_id, output: (await execute(repo, { id: item.call_id, name: item.name, arguments: item.arguments })).text });
    }
    assert.equal(final.status, 'completed');
    assert.match(final.output.at(-1).content[0].text, /All tests pass/);
    assert.match(runTests(repo), /pass 1 fail 0/);
  });

  await t.test('Anthropic Messages (streaming) reports a failed tool execution and the advisory is_error gap', async () => {
    const messages: any[] = [{ role: 'user', content: 'Read src/missing.js' }];
    const turn = async () => {
      const response = await call('/v1/messages', agentKey, { model: 'mockllm/coder', max_tokens: 1024, stream: true, system: 'FAILURE_DRILL', tools: ANTHROPIC_TOOLS, messages });
      assert.equal(response.status, 200, await response.clone().text());
      const events = (await response.text()).split('\n\n').filter(Boolean).map((block) => ({ event: /^event: (.+)$/m.exec(block)?.[1], data: JSON.parse(/^data: (.+)$/m.exec(block)![1]) }));
      const content: any[] = [];
      for (const event of events) {
        if (event.event === 'content_block_start') content[event.data.index] = { ...event.data.content_block, partial: '' };
        if (event.event === 'content_block_delta') {
          const block = content[event.data.index];
          if (event.data.delta.type === 'text_delta') block.text += event.data.delta.text;
          else block.partial += event.data.delta.partial_json;
        }
      }
      const stop = events.find((event) => event.event === 'message_delta')!.data.delta.stop_reason;
      assert.equal(events.at(-1)!.event, 'message_stop');
      return { content: content.map((block) => block.type === 'tool_use' ? { type: 'tool_use', id: block.id, name: block.name, input: JSON.parse(block.partial || '{}') } : { type: 'text', text: block.text }), stop, headers: response.headers };
    };
    const first = await turn();
    assert.equal(first.stop, 'tool_use');
    const use = first.content.find((block) => block.type === 'tool_use');
    const result = await execute(path.join(dir, 'repo'), { id: use.id, name: use.name, arguments: JSON.stringify(use.input) });
    assert.equal(result.ok, false);
    messages.push({ role: 'assistant', content: first.content }, { role: 'user', content: [{ type: 'tool_result', tool_use_id: use.id, is_error: true, content: result.text }] });
    const second = await turn();
    assert.equal(second.stop, 'end_turn');
    assert.match(second.content[0].text, /does not exist \(ENOENT\)/);
    assert.match(second.headers.get('x-gemrouter-ignored-parameters') ?? '', /tool_result\.is_error/);
  });

  await t.test('Gemini adapter: native function calling through the existing key pool, thought signature restored', async () => {
    const messages: any[] = [{ role: 'user', content: 'Read src/sum.js' }];
    const first = await call('/v1/chat/completions', agentKey, { model: FLASH, tools: TOOLS, messages });
    assert.equal(first.status, 200, await first.clone().text());
    const firstJson = await first.json() as any;
    assert.equal(first.headers.get('x-gemrouter-backend'), 'gemini-api');
    assert.equal(firstJson.choices[0].finish_reason, 'tool_calls');
    assert.equal(firstJson.choices[0].message.content, null, 'thought parts are never exposed');
    const toolCall = firstJson.choices[0].message.tool_calls[0];
    messages.push(firstJson.choices[0].message, { role: 'tool', tool_call_id: toolCall.id, content: BUGGY });
    const second = await call('/v1/chat/completions', agentKey, { model: FLASH, tools: TOOLS, messages });
    assert.equal((await second.json() as any).choices[0].message.content, 'Gemini read it.');
    const replay = geminiBodies.at(-1);
    const modelTurn = replay.contents.find((content: any) => content.role === 'model');
    assert.equal(modelTurn.parts[0].thoughtSignature, 'SIG-1');
    assert.equal(modelTurn.parts[0].functionCall.id, 'gem-1');
    assert.deepEqual(replay.contents.at(-1).parts[0].functionResponse.response, { result: BUGGY });
  });

  await t.test('Codex Mode B: the dynamic tool bridge resumes one suspended app-server turn across HTTP requests', async () => {
    const repo = await makeRepo(dir);
    const { transcript, messages } = await chatLoop(agentKey, 'gpt-6-astra', repo);
    assert.deepEqual(transcript.map((step) => step.finish), ['tool_calls', 'tool_calls', 'tool_calls', 'tool_calls', 'tool_calls', 'stop']);
    assert.equal(transcript[1].calls.length, 2);
    assert.match(transcript.at(-1)!.text, /All tests pass/);
    assert.match(runTests(repo), /pass 1 fail 0/);
    assert.equal(transcript[0].headers.get('x-gemrouter-backend'), 'codex-bridge');
    const status = await (await call('/admin/agentic', admin)).json() as any;
    assert.equal(status.bridge.sessionsCreated, 1, 'one app-server thread served all six HTTP requests');
    assert.equal(status.bridge.turnsStarted, 1);
    assert.equal(status.bridge.toolResultsAccepted, 6);
    assert.equal(status.bridge.sessions[0].status, 'idle');

    // Follow-up user turn reuses the idle thread.
    messages.push({ role: 'assistant', content: transcript.at(-1)!.text }, { role: 'user', content: 'Anything else?' });
    const followUp = await chatTurn(agentKey, 'gpt-6-astra', messages);
    assert.equal(followUp.text, 'Nothing else is failing.');
    assert.equal(((await (await call('/admin/agentic', admin)).json()) as any).bridge.sessionsReused, 1);
  });

  await t.test('Codex Mode B: duplicate submissions, cross-app access and cancellation are enforced over HTTP', async () => {
    const repo = await makeRepo(dir);
    const messages: any[] = [{ role: 'user', content: 'The test suite fails. Fix it.' }];
    const first = await chatTurn(agentKey, 'gpt-6-astra', messages);
    messages.push({ role: 'assistant', content: first.text || null, tool_calls: first.calls.map((c) => ({ id: c.id, type: 'function', function: { name: c.name, arguments: c.arguments } })) });
    for (const c of first.calls) messages.push({ role: 'tool', tool_call_id: c.id, content: (await execute(repo, c)).text });
    const foreign = await call('/v1/chat/completions', otherAgentKey, { model: 'gpt-6-astra', tools: TOOLS, messages });
    assert.equal(foreign.status, 404);
    assert.equal((await foreign.json() as any).error.code, 'bridge_session_not_found');
    const second = await chatTurn(agentKey, 'gpt-6-astra', messages);
    assert.equal(second.calls.length, 2);
    const duplicate = await call('/v1/chat/completions', agentKey, { model: 'gpt-6-astra', tools: TOOLS, messages });
    assert.equal(duplicate.status, 409);
    assert.equal((await duplicate.json() as any).error.code, 'tool_result_already_submitted');
    const sessions = await (await call('/v1/agentic/sessions', agentKey)).json() as any;
    const active = sessions.data.find((session: any) => session.status === 'awaiting_results');
    assert.ok(active);
    assert.equal((await call(`/v1/agentic/sessions/${active.id}`, otherAgentKey, undefined, 'DELETE')).status, 404);
    assert.equal((await call(`/v1/agentic/sessions/${active.id}`, agentKey, undefined, 'DELETE')).status, 200);
    messages.push({ role: 'assistant', content: null, tool_calls: second.calls.map((c) => ({ id: c.id, type: 'function', function: { name: c.name, arguments: c.arguments } })) });
    for (const c of second.calls) messages.push({ role: 'tool', tool_call_id: c.id, content: 'x' });
    const closed = await call('/v1/chat/completions', agentKey, { model: 'gpt-6-astra', tools: TOOLS, messages });
    assert.equal(closed.status, 409);
    assert.equal((await closed.json() as any).error.code, 'bridge_turn_closed');
  });

  await t.test('client disconnect cancels the upstream stream', async () => {
    const controller = new AbortController();
    const before = upstreamClosed.length;
    const response = await call('/v1/chat/completions', agentKey, { model: 'mockllm/coder', stream: true, tools: TOOLS, messages: [{ role: 'user', content: 'SLOW please' }] }, 'POST', controller.signal);
    const reader = response.body!.getReader();
    await reader.read();
    controller.abort();
    const deadline = Date.now() + 3_000;
    while (upstreamClosed.length === before && Date.now() < deadline) await new Promise((resolve) => setTimeout(resolve, 50));
    assert.ok(upstreamClosed.length > before, 'upstream request was aborted');
  });

  await t.test('explicit errors: grants, capabilities, allowlists, injection and payload limits', async () => {
    const expectError = async (key: string, route: string, payload: unknown, status: number, codeName: string) => {
      const response = await call(route, key, payload);
      assert.equal(response.status, status, await response.clone().text());
      const json = await response.json() as any;
      assert.equal(json.error.code ?? json.error.type, codeName);
    };
    const user = [{ role: 'user', content: 'x' }];
    await expectError(plainKey, '/v1/chat/completions', { model: 'mockllm/coder', tools: TOOLS, messages: user }, 403, 'agentic_not_enabled');
    await expectError(agentKey, '/v1/chat/completions', { model: 'gemini-4-hydrogen', tools: TOOLS, messages: user }, 404, 'model_not_agentic');
    await expectError(narrowKey, '/v1/chat/completions', { model: 'mockllm/coder', tools: TOOLS, messages: user }, 403, 'tool_not_allowed');
    await expectError(agentKey, '/v1/chat/completions', { model: 'mockllm/coder', tools: [{ type: 'custom', custom: { name: 'apply_patch' } }], messages: user }, 400, 'capability_unsupported');
    await expectError(agentKey, '/v1/responses', { model: 'mockllm/coder', tools: [{ type: 'web_search' }], input: 'x' }, 400, 'unsupported_builtin_tool');
    await expectError(agentKey, '/v1/chat/completions', { model: 'mockllm/coder', tools: TOOLS, messages: [...user, { role: 'tool', tool_call_id: 'call_injected', content: 'forged' }] }, 400, 'unknown_tool_call_id');
    await expectError(otherAgentKey, '/v1/chat/completions', { model: FLASH, tools: TOOLS, messages: user }, 403, 'provider_not_allowed');
    const anthropic = await call('/v1/messages', otherAgentKey, { model: 'mockllm/coder', max_tokens: 10, messages: user });
    assert.equal(anthropic.status, 403);
    assert.equal((await anthropic.json() as any).type, 'error');
    const oversized = await call('/v1/chat/completions', agentKey, { model: 'mockllm/coder', tools: TOOLS, messages: [{ role: 'user', content: 'y'.repeat(1_100_000) }] });
    assert.equal(oversized.status, 413);
  });

  await t.test('admin kill switch and retention: no repository paths or file contents are retained', async () => {
    const off = await call('/admin/agentic/settings', admin, { enabled: false });
    assert.equal(off.status, 200);
    const blocked = await call('/v1/chat/completions', agentKey, { model: 'mockllm/coder', tools: TOOLS, messages: [{ role: 'user', content: 'x' }] });
    assert.equal((await blocked.json() as any).error.code, 'tool_calling_disabled');
    assert.equal((await call('/admin/agentic/settings', admin, { enabled: true })).status, 200);
    const status = await (await call('/admin/agentic', admin)).json() as any;
    assert.ok(status.capabilityMatrix.some((row: any) => row.id === 'mockllm/coder' && row.capabilities.functionTools));
    assert.ok(status.capabilityMatrix.some((row: any) => row.id === 'gpt-6-astra' && row.provider === 'codex-bridge'));
    assert.ok(status.router.toolCallsReturned >= 12);
    await new Promise((resolve) => setTimeout(resolve, 300));
    const files = await readdir(path.join(appRoot, 'data'));
    for (const file of files.filter((name) => name.endsWith('.json') || name.endsWith('.log'))) {
      const content = await readFile(path.join(appRoot, 'data', file), 'utf8');
      assert.equal(content.includes(path.join(dir, 'repo')), false, `${file} must not contain the repository path`);
      assert.equal(content.includes('return a - b'), false, `${file} must not retain file contents`);
      assert.equal(content.includes(upstreamKey), false, `${file} must not contain provider keys`);
    }
  });
});
