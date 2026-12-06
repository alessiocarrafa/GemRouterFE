/**
 * Local interoperability probe for external agent harnesses (Codex CLI, Claude Code, ...).
 *
 * Starts an isolated GemRouter (temp data dir, no .env) with the agentic gateway enabled and a
 * scripted OpenAI-compatible model on loopback. The scripted model never contacts any service:
 * it inspects the tools the harness declared and drives a fixed repair plan for the sample
 * repository (read -> test -> patch -> test -> summary). Every upstream request body is written
 * to <dir>/upstream.jsonl for inspection.
 *
 *   node --import tsx scripts/agentic-harness-probe.ts <work-dir>
 *
 * Prints GEMROUTER_URL and GEMROUTER_APP_KEY, then keeps running until interrupted.
 */
import { spawn } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { appendFileSync, mkdirSync } from 'node:fs';
import { createServer, type IncomingMessage } from 'node:http';
import type { AddressInfo } from 'node:net';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const workDir = path.resolve(process.argv[2] ?? 'agentic-probe');
mkdirSync(workDir, { recursive: true });
const log = path.join(workDir, 'upstream.jsonl');
const FIX = 'export function sum(a, b) {\n  return a + b;\n}\n';

type Message = { role: string; content?: unknown; tool_calls?: unknown[] };
type Tool = { type: string; function?: { name: string; parameters?: { properties?: Record<string, unknown> } }; custom?: { name: string } };

function text(content: unknown): string {
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) return content.map((part) => (part as { text?: string }).text ?? '').join('\n');
  return '';
}

/** Choose a call for the harness's own tool vocabulary. */
function plan(tools: Tool[], step: number, last: string): { text?: string; call?: { name: string; args: Record<string, unknown> } } {
  const names = new Set(tools.map((tool) => tool.function?.name ?? tool.custom?.name ?? ''));
  const shellTool = ['exec_command', 'shell', 'Bash', 'bash', 'run_shell_command'].find((name) => names.has(name));
  const shell = (command: string) => {
    if (shellTool === 'exec_command') return { name: shellTool, args: { cmd: command } };
    if (shellTool === 'shell') return { name: shellTool, args: { command: ['bash', '-lc', command] } };
    return { name: shellTool!, args: { command, description: 'probe step' } };
  };
  if (!shellTool) return { text: `PROBE: no shell-like tool among: ${[...names].join(', ')}` };
  switch (step) {
    case 0: return { text: 'Inspecting the repository.', call: shell('cat src/sum.js test/sum.test.js') };
    case 1: return { call: shell('node --test 2>&1 | tail -n 12') };
    case 2: return /fail [1-9]/.test(last)
      ? { call: shell(`cat > src/sum.js <<'EOF'\n${FIX}EOF`) }
      : { text: `PROBE: expected a failing test, saw: ${last.slice(0, 200)}` };
    case 3: return { call: shell('node --test 2>&1 | tail -n 12') };
    default: return { text: /fail 0/.test(last) ? 'Fixed sum(): it subtracted instead of adding. All tests pass.' : `Tests still fail: ${last.slice(0, 200)}` };
  }
}

async function readBody(req: IncomingMessage): Promise<any> {
  let raw = '';
  for await (const chunk of req) raw += chunk;
  return JSON.parse(raw || '{}');
}

const upstreamKey = randomBytes(16).toString('hex');
const upstream = createServer(async (req, res) => {
  if (req.url !== '/v1/chat/completions' || req.headers.authorization !== `Bearer ${upstreamKey}`) { res.writeHead(404).end('{}'); return; }
  const body = await readBody(req);
  appendFileSync(log, JSON.stringify(body) + '\n');
  const messages = body.messages as Message[];
  const step = messages.filter((message) => message.role === 'assistant' && message.tool_calls?.length).length;
  const last = text([...messages].reverse().find((message) => message.role === 'tool')?.content);
  const decision = plan((body.tools ?? []) as Tool[], step, last);
  res.writeHead(200, { 'content-type': 'text/event-stream' });
  const chunk = (delta: unknown, finish: string | null = null) => res.write(`data: ${JSON.stringify({ id: 'probe', object: 'chat.completion.chunk', choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`);
  chunk({ role: 'assistant' });
  if (decision.text) chunk({ content: decision.text });
  if (decision.call) chunk({ tool_calls: [{ index: 0, id: 'probe_call', type: 'function', function: { name: decision.call.name, arguments: JSON.stringify(decision.call.args) } }] });
  chunk({}, decision.call ? 'tool_calls' : 'stop');
  res.write(`data: ${JSON.stringify({ choices: [], usage: { prompt_tokens: 1000, completion_tokens: 20, total_tokens: 1020 } })}\n\n`);
  res.end('data: [DONE]\n\n');
});
upstream.listen(0, '127.0.0.1', () => {
  const upstreamOrigin = `http://127.0.0.1:${(upstream.address() as AddressInfo).port}`;
  const admin = randomBytes(16).toString('hex');
  const appKey = randomBytes(16).toString('hex');
  const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
  const capabilities = { functionTools: true, parallelToolCalls: true, parallelToolCallsControl: true, toolChoiceRequired: true, toolChoiceNamed: true, streaming: 'native', streamingToolArguments: true };
  const server = spawn(process.execPath, ['--import', 'tsx', path.join(root, 'src/index.ts')], { cwd: root, stdio: ['ignore', 'pipe', 'inherit'], env: {
    PATH: process.env.PATH, DOTENV_CONFIG_PATH: path.join(workDir, 'no-env'), HOST: '127.0.0.1', PORT: process.env.PROBE_PORT ?? '0',
    GEMROUTER_ROOT_DIR: path.join(workDir, 'router'), GEMROUTER_DATA_DIR: path.join(workDir, 'router/data'),
    GEMROUTER_ADMIN_TOKEN: admin, GEMROUTER_BOOTSTRAP_API_KEY: appKey, GEMROUTER_CODEX_ENABLED: 'false', GEMROUTER_CODEX_PRIVATE_DIR: path.join(workDir, 'private'),
    GEMROUTER_AGENTIC_ENABLED: 'true', GEMROUTER_AGENTIC_ANTHROPIC_ENABLED: 'true', GEMROUTER_AGENTIC_LOG_CONTENT: 'none',
    PROBE_UPSTREAM_KEY: upstreamKey,
    GEMROUTER_AGENTIC_PROVIDERS: JSON.stringify([{ id: 'probe', baseUrl: `${upstreamOrigin}/v1`, apiKeyEnv: 'PROBE_UPSTREAM_KEY', capabilities, models: [{ id: 'coder' }] }]),
  } });
  let out = '';
  server.stdout.on('data', async (data) => {
    out += data;
    const origin = /listening on (http:\/\/127\.0\.0\.1:\d+)/.exec(out)?.[1];
    if (!origin || out.includes('PROBE_READY')) return;
    out += 'PROBE_READY';
    const response = await fetch(`${origin}/admin/apps`, { method: 'POST', headers: { authorization: `Bearer ${admin}`, 'content-type': 'application/json' },
      body: JSON.stringify({ name: 'harness-probe', modelAccess: 'custom', allowedModels: ['probe/coder'], allowedOrigins: ['*'], rateLimitPerMinute: 0, maxConcurrency: 4,
        agentic: { enabled: true, providers: ['probe'], messagesSurface: true } }) });
    const created = await response.json() as { apiKey: string };
    console.log(`GEMROUTER_URL=${origin}`);
    console.log(`GEMROUTER_APP_KEY=${created.apiKey}`);
    console.log(`GEMROUTER_ADMIN_TOKEN=${admin}`);
    console.log(`UPSTREAM_LOG=${log}`);
  });
  const stop = () => { server.kill(); upstream.close(); process.exit(0); };
  process.on('SIGINT', stop);
  process.on('SIGTERM', stop);
});
