import { createHash } from 'node:crypto';

import { ResponseAssembler, mintId } from './assembler.js';
import type { CodexBridgeConfig } from './config.js';
import { AgenticError } from './errors.js';
import type {
  CanonicalItem,
  CanonicalRequest,
  CanonicalStreamEvent,
  CanonicalTool,
  CanonicalUsage,
  ToolResultItem,
} from './protocol.js';
import { qualifiedToolName, textOf } from './protocol.js';
import type { AgenticCallContext, AgenticModel, AgenticProvider } from './providers/types.js';
import { CodexRuntimeError, type CodexBridgeSink, type CodexDynamicToolResult, type CodexDynamicToolSpec } from '../codex/runtime.js';
import { normalizeTokenUsage, type CodexTokenUsage } from '../codex/usage.js';

/** The subset of CodexRuntime a bridge session drives. */
export interface BridgeRuntimeHandle {
  bridgeStartThread(input: { model: string; reasoningEffort: string; developerInstructions: string;
    dynamicTools: CodexDynamicToolSpec[]; sink: (threadId: string) => CodexBridgeSink }): Promise<string>;
  bridgeInjectItems(threadId: string, items: unknown[]): Promise<void>;
  bridgeStartTurn(input: { threadId: string; model: string; reasoningEffort: string; text: string }): Promise<string>;
  bridgeSteer(threadId: string, turnId: string, text: string): Promise<void>;
  bridgeRespond(rpcId: number | string, result: CodexDynamicToolResult): void;
  bridgeInterrupt(threadId: string, turnId: string): Promise<void>;
  close(): Promise<void>;
}

type BridgeEvent =
  | { type: 'delta'; text: string }
  | { type: 'tool_call'; callId: string }
  | { type: 'usage'; usage: CodexTokenUsage }
  | { type: 'completed'; status: string; errorInfo: unknown }
  | { type: 'closed'; code: string };

class EventQueue {
  private readonly items: BridgeEvent[] = [];
  private waiter: ((event: BridgeEvent | null) => void) | null = null;

  push(event: BridgeEvent): void {
    if (this.waiter) { const waiter = this.waiter; this.waiter = null; waiter(event); }
    else this.items.push(event);
  }

  next(timeoutMs: number): Promise<BridgeEvent | null> {
    const ready = this.items.shift();
    if (ready) return Promise.resolve(ready);
    return new Promise((resolve) => {
      const timer = setTimeout(() => { if (this.waiter === settle) this.waiter = null; resolve(null); }, Math.max(0, timeoutMs));
      const settle = (event: BridgeEvent | null) => { clearTimeout(timer); resolve(event); };
      this.waiter = settle;
    });
  }
}

interface PendingCall {
  gatewayId: string;
  rpcId: number | string;
  codexCallId: string;
  name: string;
  input: string;
  issuedAt: number;
  submitted: boolean;
}

type SessionStatus = 'starting' | 'running' | 'awaiting_results' | 'idle' | 'closed';

interface BridgeSession {
  id: string;
  appId: string;
  modelId: string;
  upstreamModel: string;
  effort: string;
  toolsKey: string;
  toolNames: Set<string>;
  runtime: BridgeRuntimeHandle;
  threadId: string | null;
  turnId: string | null;
  status: SessionStatus;
  transcript: CanonicalItem[];
  pending: Map<string, PendingCall>;
  lastBatch: string[];
  queue: EventQueue;
  attached: boolean;
  createdAt: number;
  lastActivityAt: number;
  turns: number;
  toolCalls: number;
  toolResults: number;
  failedToolResults: number;
  usage: CodexTokenUsage | null;
  closeReason: string | null;
  timers: { wait?: NodeJS.Timeout; idle?: NodeJS.Timeout; ttl?: NodeJS.Timeout };
}

export interface CodexBridgeDeps {
  config: CodexBridgeConfig;
  enabled: () => boolean;
  models: () => AgenticModel[];
  /** Resolve the app's Codex account and return a dedicated bridge-mode runtime. */
  createRuntime: (appId: string) => BridgeRuntimeHandle;
  reasoningEffort: (appId: string, requested: string | undefined) => string;
  now?: () => number;
}

export interface BridgeSessionSummary {
  id: string;
  appId: string;
  model: string;
  status: SessionStatus;
  ageMs: number;
  idleMs: number;
  turns: number;
  toolCalls: number;
  toolResults: number;
  failedToolResults: number;
  pendingToolCalls: number;
}

const ALLOWED_ITEM_TYPES = new Set(['userMessage', 'agentMessage', 'reasoning', 'contextCompaction', 'dynamicToolCall', 'functionCallOutput']);

function hash(text: string): string { return createHash('sha256').update(text).digest('hex').slice(0, 24); }

/**
 * History fingerprint for correlating a stateless request with a live thread: tool call
 * ids, tool result ids and user text in order. Assistant prose and system/developer
 * instructions are excluded so harmless client re-rendering does not break correlation.
 */
export function historyFingerprint(items: CanonicalItem[]): string[] {
  const out: string[] = [];
  let segment: string[] | null = null;
  const flush = () => { if (segment) { out.push(`A:${[...segment].sort().join('|')}`); segment = null; } };
  for (const item of items) {
    if (item.type === 'opaque') continue;
    if (item.type === 'message' && (item.role === 'system' || item.role === 'developer')) continue;
    if (item.type === 'message' && item.role === 'assistant') { segment ??= []; continue; }
    if (item.type === 'tool_call') { (segment ??= []).push(`c:${item.call.id}`); continue; }
    flush();
    if (item.type === 'tool_result') out.push(`r:${item.callId}`);
    else out.push(`u:${hash(textOf(item.content).trim())}`);
  }
  flush();
  return out;
}

function sameHistory(left: CanonicalItem[], right: CanonicalItem[]): boolean {
  const a = historyFingerprint(left);
  const b = historyFingerprint(right);
  return a.length === b.length && a.every((entry, index) => entry === b[index]);
}

export function toolsKey(tools: CanonicalTool[]): string {
  return hash(JSON.stringify(tools.map((tool) => tool.type === 'function'
    ? { t: 'f', n: tool.name, d: tool.description ?? '', p: tool.parameters, s: tool.strict } : { t: 'c', n: tool.name }).sort((x, y) => x.n.localeCompare(y.n))));
}

/** Canonical tools -> app-server dynamic tool specs; Responses namespaces stay native namespaces. */
function toDynamicTools(tools: CanonicalTool[]): CodexDynamicToolSpec[] {
  const specs: CodexDynamicToolSpec[] = [];
  const namespaces = new Map<string, Extract<CodexDynamicToolSpec, { type: 'namespace' }>>();
  for (const tool of tools) {
    if (tool.type !== 'function') throw new AgenticError('capability_unsupported', 'The Codex dynamic tool bridge supports function tools only.', 400, 'invalid_request_error', 'tools');
    const fn = { type: 'function' as const, name: tool.name, description: tool.description ?? '', inputSchema: tool.parameters };
    if (!tool.namespace) { specs.push(fn); continue; }
    let group = namespaces.get(tool.namespace);
    if (!group) {
      group = { type: 'namespace', name: tool.namespace, description: tool.namespaceDescription ?? '', tools: [] };
      namespaces.set(tool.namespace, group);
      specs.push(group);
    }
    group.tools.push(fn);
  }
  return specs;
}

/** Canonical history -> raw Responses items for `thread/inject_items`. */
export function toInjectedItems(items: CanonicalItem[]): unknown[] {
  return items.flatMap((item): unknown[] => {
    if (item.type === 'opaque') return [];
    if (item.type === 'message') {
      if (item.role === 'system' || item.role === 'developer') return [];
      const text = textOf(item.content);
      if (!text) return [];
      return [{ type: 'message', role: item.role, content: [{ type: item.role === 'assistant' ? 'output_text' : 'input_text', text }] }];
    }
    if (item.type === 'tool_call') return [{ type: 'function_call', call_id: item.call.id, name: item.call.name, ...(item.call.namespace ? { namespace: item.call.namespace } : {}), arguments: item.call.input || '{}' }];
    const images = item.content.filter((part) => part.type === 'image');
    const text = item.content.filter((part) => part.type === 'text').map((part) => (part as { text: string }).text).join('\n');
    const output = images.length === 0 ? text : [
      ...(text ? [{ type: 'input_text', text }] : []),
      ...images.map((part) => ({ type: 'input_image', image_url: `data:${(part as { mediaType: string }).mediaType};base64,${(part as { data: string }).data}` })),
    ];
    return [{ type: 'function_call_output', call_id: item.callId, output }];
  });
}

function toDynamicResult(item: ToolResultItem): CodexDynamicToolResult {
  const contentItems: CodexDynamicToolResult['contentItems'] = item.content.map((part) => part.type === 'text'
    ? { type: 'inputText', text: part.text } : { type: 'inputImage', imageUrl: `data:${part.mediaType};base64,${part.data}` });
  return { contentItems: contentItems.length > 0 ? contentItems : [{ type: 'inputText', text: '' }], success: item.status === 'success' };
}

function codexError(error: unknown): AgenticError {
  if (error instanceof AgenticError) return error;
  const code = error instanceof CodexRuntimeError ? error.code : 'codex_bridge_failed';
  const status = code === 'codex_quota_depleted' || code === 'codex_rate_limited' ? 429
    : code === 'codex_auth_required' || code === 'codex_account_not_ready' || code === 'codex_disabled' ? 503
      : code === 'codex_model_unavailable' ? 404
        : code === 'codex_reasoning_unsupported' || code === 'codex_invalid_input' || code === 'codex_context_exceeded' ? 400
          : code === 'codex_timeout' ? 504 : 502;
  return new AgenticError(code, `Codex bridge: ${code}.`, status);
}

function failureCode(info: unknown): string {
  if (info === 'usageLimitExceeded') return 'codex_quota_depleted';
  if (info === 'rateLimitExceeded') return 'codex_rate_limited';
  if (info === 'unauthorized') return 'codex_auth_required';
  if (info === 'contextWindowExceeded') return 'codex_context_exceeded';
  if (info === 'badRequest') return 'codex_invalid_input';
  return 'codex_turn_failed';
}

/**
 * Mode B: Codex app-server Dynamic Tool Bridge.
 *
 * A Responses/Chat/Messages request that ends when the model emits tool calls is mapped
 * onto an app-server turn that stays suspended on `item/tool/call`. The next HTTP request
 * that carries the matching tool results (gateway-minted, unguessable call ids, same app,
 * same history fingerprint) resumes that exact turn. See docs/adr/0002-codex-dynamic-tool-bridge.md.
 */
export class CodexBridge implements AgenticProvider {
  readonly id = 'codex-bridge';
  readonly kind = 'codex-bridge' as const;
  readonly label = 'Codex app-server dynamic tool bridge (Mode B, experimental)';
  private readonly sessions = new Map<string, BridgeSession>();
  private readonly callIndex = new Map<string, string>();
  private readonly tombstones = new Map<string, { appId: string; reason: string }>();
  private readonly now: () => number;
  readonly stats = {
    sessionsCreated: 0, sessionsReused: 0, sessionsClosed: 0, turnsStarted: 0, toolCallsIssued: 0,
    toolResultsAccepted: 0, toolResultsFailed: 0, duplicateSubmissions: 0, rejectedSubmissions: 0,
    expired: 0, cancelled: 0, historyInjections: 0, toolResultLatencyMsTotal: 0,
  };

  constructor(private readonly deps: CodexBridgeDeps) {
    this.now = deps.now ?? Date.now;
  }

  enabled(): boolean { return this.deps.config.enabled && this.deps.enabled(); }
  models(): AgenticModel[] { return this.enabled() ? this.deps.models() : []; }

  diagnostics(): Record<string, unknown> {
    const accepted = this.stats.toolResultsAccepted;
    return { id: this.id, kind: this.kind, enabled: this.enabled(), activeSessions: this.sessions.size, maxSessions: this.deps.config.maxSessions,
      ...this.stats, avgToolResultLatencyMs: accepted > 0 ? Math.round(this.stats.toolResultLatencyMsTotal / accepted) : null };
  }

  listSessions(appId?: string): BridgeSessionSummary[] {
    const now = this.now();
    return [...this.sessions.values()].filter((session) => !appId || session.appId === appId).map((session) => ({
      id: session.id, appId: session.appId, model: session.modelId, status: session.status, ageMs: now - session.createdAt,
      idleMs: now - session.lastActivityAt, turns: session.turns, toolCalls: session.toolCalls, toolResults: session.toolResults,
      failedToolResults: session.failedToolResults, pendingToolCalls: [...session.pending.values()].filter((call) => !call.submitted).length,
    }));
  }

  /** Cancel a session. With `appId`, only that app's session can be cancelled (else not found). */
  async cancel(sessionId: string, appId?: string): Promise<boolean> {
    const session = this.sessions.get(sessionId);
    if (!session || (appId !== undefined && session.appId !== appId)) return false;
    this.stats.cancelled += 1;
    await this.terminate(session, 'bridge_session_cancelled', true);
    return true;
  }

  async closeAll(): Promise<void> {
    await Promise.all([...this.sessions.values()].map((session) => this.terminate(session, 'bridge_shutdown', true)));
  }

  private tombstone(session: BridgeSession, reason: string): void {
    for (const id of session.pending.keys()) {
      this.callIndex.delete(id);
      this.tombstones.set(id, { appId: session.appId, reason });
    }
    while (this.tombstones.size > 10_000) {
      const oldest = this.tombstones.keys().next().value;
      if (oldest === undefined) break;
      this.tombstones.delete(oldest);
    }
  }

  private async terminate(session: BridgeSession, code: string, interrupt: boolean): Promise<void> {
    if (session.status === 'closed') return;
    const wasActive = session.status === 'running' || session.status === 'awaiting_results';
    session.status = 'closed';
    session.closeReason = code;
    for (const timer of Object.values(session.timers)) clearTimeout(timer);
    this.sessions.delete(session.id);
    this.tombstone(session, code);
    this.stats.sessionsClosed += 1;
    session.queue.push({ type: 'closed', code });
    if (interrupt && wasActive && session.threadId && session.turnId) await session.runtime.bridgeInterrupt(session.threadId, session.turnId).catch(() => undefined);
    await session.runtime.close().catch(() => undefined);
  }

  private touch(session: BridgeSession): void {
    session.lastActivityAt = this.now();
    clearTimeout(session.timers.idle);
    clearTimeout(session.timers.wait);
    session.timers.idle = undefined;
    session.timers.wait = undefined;
  }

  private sink(session: BridgeSession, threadId: string): CodexBridgeSink {
    return {
      threadId,
      notification: (method, params) => {
        if (session.status === 'closed') return;
        // Events can precede the turn/start response; adopt the first turn id seen while starting.
        if (!session.turnId && session.status === 'running' && typeof params.turnId === 'string') session.turnId = params.turnId;
        if (session.turnId && typeof params.turnId === 'string' && params.turnId !== session.turnId) return;
        if (method === 'item/agentMessage/delta' && typeof params.delta === 'string') session.queue.push({ type: 'delta', text: params.delta });
        else if (method === 'thread/tokenUsage/updated') session.queue.push({ type: 'usage', usage: normalizeTokenUsage(params.tokenUsage?.total) });
        else if (method === 'item/started' || method === 'item/completed') {
          const type = params.item?.type;
          if (typeof type === 'string' && !ALLOWED_ITEM_TYPES.has(type)) void this.terminate(session, 'codex_capability_denied', true);
        } else if (method === 'model/rerouted' && params.toModel !== session.upstreamModel) void this.terminate(session, 'codex_model_mismatch', true);
        else if (method === 'turn/completed') {
          if (session.turnId && params.turn?.id !== session.turnId) return;
          session.queue.push({ type: 'completed', status: String(params.turn?.status ?? ''), errorInfo: params.turn?.error?.codexErrorInfo });
        }
      },
      toolCall: (rpcId, params) => {
        if (session.status === 'closed') return;
        if (!session.turnId && session.status === 'running' && typeof params.turnId === 'string') session.turnId = params.turnId;
        const name = typeof params.tool === 'string' ? qualifiedToolName({ name: params.tool, namespace: typeof params.namespace === 'string' ? params.namespace : undefined }) : null;
        if (params.turnId !== session.turnId || !name || !session.toolNames.has(name) || typeof params.callId !== 'string') {
          void this.terminate(session, 'codex_unexpected_tool_call', true);
          return;
        }
        if (session.toolCalls >= this.deps.config.maxToolCallsPerSession) {
          void this.terminate(session, 'bridge_tool_call_limit', true);
          return;
        }
        const gatewayId = mintId('call');
        session.pending.set(gatewayId, { gatewayId, rpcId, codexCallId: params.callId, name, input: JSON.stringify(params.arguments ?? {}), issuedAt: this.now(), submitted: false });
        this.callIndex.set(gatewayId, session.id);
        session.toolCalls += 1;
        this.stats.toolCallsIssued += 1;
        session.queue.push({ type: 'tool_call', callId: gatewayId });
      },
      closed: (code) => {
        if (session.status !== 'closed') void this.terminate(session, code, false);
      },
    };
  }

  private armWait(session: BridgeSession): void {
    session.timers.wait = setTimeout(() => { this.stats.expired += 1; void this.terminate(session, 'bridge_tool_result_timeout', true); }, this.deps.config.toolResultWaitMs);
    session.timers.wait.unref?.();
  }

  private armIdle(session: BridgeSession): void {
    session.timers.idle = setTimeout(() => { void this.terminate(session, 'bridge_session_idle_expired', false); }, this.deps.config.idleTtlMs);
    session.timers.idle.unref?.();
  }

  private splitTail(items: CanonicalItem[]): { prefix: CanonicalItem[]; tail: CanonicalItem[] } {
    let index = items.length;
    while (index > 0) {
      const item = items[index - 1];
      if (item.type === 'tool_result' || (item.type === 'message' && item.role !== 'assistant')) index -= 1;
      else break;
    }
    return { prefix: items.slice(0, index), tail: items.slice(index) };
  }

  private awaitingFor(callId: string, appId: string): boolean {
    const sessionId = this.callIndex.get(callId);
    const session = sessionId ? this.sessions.get(sessionId) : undefined;
    return Boolean(session && session.appId === appId && session.status === 'awaiting_results');
  }

  private userText(items: CanonicalItem[]): string {
    return items.flatMap((item) => item.type === 'message' && item.role === 'user' && textOf(item.content).trim() ? [textOf(item.content).trim()] : []).join('\n\n');
  }

  /** Text for an already-running thread, where instructions can no longer change: label non-user roles. */
  private labelledText(items: CanonicalItem[]): string {
    return items.flatMap((item) => {
      if (item.type !== 'message') return [];
      const text = textOf(item.content).trim();
      if (!text) return [];
      return [item.role === 'user' ? text : `[${item.role} instruction]\n${text}`];
    }).join('\n\n');
  }

  async *stream(request: CanonicalRequest, model: AgenticModel, context: AgenticCallContext): AsyncGenerator<CanonicalStreamEvent, void, void> {
    if (!this.enabled()) throw new AgenticError('codex_bridge_disabled', 'The Codex dynamic tool bridge is disabled.', 503);
    if (request.previousResponseId) throw new AgenticError('unsupported_parameter', 'previous_response_id is not supported by the Codex bridge; send the full conversation.', 400, 'invalid_request_error', 'previous_response_id');
    const key = toolsKey(request.tools);
    const { prefix, tail } = this.splitTail(request.items);
    const results = tail.filter((item): item is ToolResultItem => item.type === 'tool_result');
    const lastResult = tail.reduce((last, item, index) => item.type === 'tool_result' ? index : last, -1);
    const trailingMessages = tail.slice(lastResult + 1);
    const userText = this.userText(trailingMessages);
    let session: BridgeSession;

    if (results.length > 0 && (this.awaitingFor(results[0].callId, context.appId) || !userText)) {
      session = this.resumeWithResults(model, context, key, prefix, results);
      for (const result of results) {
        const call = session.pending.get(result.callId)!;
        call.submitted = true;
        session.toolResults += 1;
        this.stats.toolResultsAccepted += 1;
        this.stats.toolResultLatencyMsTotal += this.now() - call.issuedAt;
        if (result.status === 'error') { session.failedToolResults += 1; this.stats.toolResultsFailed += 1; }
        session.runtime.bridgeRespond(call.rpcId, toDynamicResult(result));
      }
      session.transcript.push(...tail);
      session.status = 'running';
      // Text sent alongside tool results (e.g. Anthropic user turns) reaches the same turn via turn/steer.
      const steer = this.labelledText(tail);
      if (steer && session.threadId && session.turnId) {
        try { await session.runtime.bridgeSteer(session.threadId, session.turnId, steer); }
        catch (error) { await this.terminate(session, 'codex_steer_failed', true); throw codexError(error); }
      }
    } else {
      if (!userText) {
        throw new AgenticError('bridge_nothing_to_continue', 'The conversation must end with a user message or with results for pending tool calls.', 400, 'invalid_request_error', 'input');
      }
      // Answered history (including results of closed turns) is prefix; trailing messages start the turn.
      const historyEnd = prefix.length + lastResult + 1;
      session = await this.openTurn(request, model, context, key, request.items.slice(0, historyEnd), trailingMessages);
    }
    yield* this.pump(session, request, model, context);
  }

  private resumeWithResults(model: AgenticModel, context: AgenticCallContext, key: string,
    prefix: CanonicalItem[], results: ToolResultItem[]): BridgeSession {
    const sessionId = this.callIndex.get(results[0].callId);
    const session = sessionId ? this.sessions.get(sessionId) : undefined;
    if (!session || session.appId !== context.appId) {
      const tomb = this.tombstones.get(results[0].callId);
      this.stats.rejectedSubmissions += 1;
      if (tomb && tomb.appId === context.appId) {
        throw new AgenticError('bridge_turn_closed', `The Codex turn waiting for these tool results is closed (${tomb.reason}). Start a new turn.`, 409, 'conflict_error', 'input');
      }
      throw new AgenticError('bridge_session_not_found', 'No Codex bridge turn owned by this app is waiting for these tool results.', 404, 'not_found_error', 'input');
    }
    if (session.attached) throw new AgenticError('bridge_session_busy', 'This Codex bridge session is already serving a request.', 409, 'conflict_error');
    for (const result of results) {
      const call = session.pending.get(result.callId);
      if (!call) { this.stats.rejectedSubmissions += 1; throw new AgenticError('unknown_tool_call_id', `Tool call "${result.callId}" was not issued by this session.`, 409, 'conflict_error', 'input'); }
      if (call.submitted) { this.stats.duplicateSubmissions += 1; throw new AgenticError('tool_result_already_submitted', `A result for tool call "${result.callId}" was already submitted.`, 409, 'conflict_error', 'input'); }
      if (result.kind !== 'function') throw new AgenticError('tool_result_kind_mismatch', 'The Codex bridge only issues function tool calls.', 400);
    }
    if (session.status !== 'awaiting_results') throw new AgenticError('bridge_session_busy', 'This Codex bridge session is not waiting for tool results.', 409, 'conflict_error');
    const answered = new Set(results.map((result) => result.callId));
    const missing = session.lastBatch.filter((id) => !answered.has(id));
    if (missing.length > 0) throw new AgenticError('tool_results_incomplete', `Results are missing for pending tool calls: ${missing.join(', ')}.`, 400, 'invalid_request_error', 'input');
    if (results.some((result) => !session.lastBatch.includes(result.callId))) {
      throw new AgenticError('tool_result_out_of_order', 'Tool results must answer the most recent batch of tool calls.', 409, 'conflict_error', 'input');
    }
    if (session.modelId !== model.id) throw new AgenticError('bridge_model_changed', 'The model cannot change while a Codex turn is suspended.', 409, 'conflict_error', 'model');
    if (session.toolsKey !== key) throw new AgenticError('bridge_tools_changed', 'Dynamic tools are fixed for a Codex thread; the tool list changed while a turn was suspended.', 409, 'conflict_error', 'tools');
    if (!sameHistory(prefix, session.transcript)) {
      throw new AgenticError('bridge_history_mismatch', 'The conversation history differs from the suspended Codex turn; it cannot be resumed.', 409, 'conflict_error', 'input');
    }
    this.touch(session);
    return session;
  }

  /** Enforce per-app and global session caps, evicting idle (completed-turn) sessions first. */
  private async makeRoom(appId: string): Promise<void> {
    const idleOldestFirst = (filter: (session: BridgeSession) => boolean) => [...this.sessions.values()]
      .filter((session) => session.status === 'idle' && !session.attached && filter(session))
      .sort((left, right) => left.lastActivityAt - right.lastActivityAt);
    const owned = () => [...this.sessions.values()].filter((session) => session.appId === appId).length;
    for (const session of idleOldestFirst((candidate) => candidate.appId === appId)) {
      if (owned() < this.deps.config.maxSessionsPerApp) break;
      await this.terminate(session, 'bridge_session_evicted', false);
    }
    if (owned() >= this.deps.config.maxSessionsPerApp) {
      throw new AgenticError('bridge_app_session_limit', 'This app already holds its maximum number of active Codex bridge sessions.', 429, 'rate_limit_error');
    }
    for (const session of idleOldestFirst(() => true)) {
      if (this.sessions.size < this.deps.config.maxSessions) break;
      await this.terminate(session, 'bridge_session_evicted', false);
    }
    if (this.sessions.size >= this.deps.config.maxSessions) {
      throw new AgenticError('bridge_capacity_exhausted', 'All Codex bridge sessions are in use.', 429, 'rate_limit_error');
    }
  }

  private async openTurn(request: CanonicalRequest, model: AgenticModel, context: AgenticCallContext, key: string,
    prefix: CanonicalItem[], tail: CanonicalItem[]): Promise<BridgeSession> {
    const reusable = [...this.sessions.values()].find((candidate) => candidate.appId === context.appId && candidate.status === 'idle'
      && !candidate.attached && candidate.modelId === model.id && candidate.toolsKey === key && sameHistory(prefix, candidate.transcript));
    if (reusable) {
      const text = this.labelledText(tail);
      this.touch(reusable);
      reusable.transcript.push(...tail);
      reusable.status = 'running';
      try {
        const turnId = await reusable.runtime.bridgeStartTurn({ threadId: reusable.threadId!, model: reusable.upstreamModel, reasoningEffort: reusable.effort, text });
        if (reusable.turnId && reusable.turnId !== turnId) throw new CodexRuntimeError('codex_turn_mismatch');
        reusable.turnId = turnId;
      } catch (error) { await this.terminate(reusable, 'codex_turn_start_failed', false); throw codexError(error); }
      reusable.turns += 1;
      this.stats.sessionsReused += 1;
      this.stats.turnsStarted += 1;
      return reusable;
    }

    const answered = new Set(prefix.flatMap((item) => item.type === 'tool_result' ? [item.callId] : []));
    const unanswered = prefix.filter((item) => item.type === 'tool_call' && !answered.has(item.call.id));
    if (unanswered.length > 0) {
      throw new AgenticError('unanswered_tool_call', 'The history contains tool calls without results; every tool call must be answered before a new turn.', 400, 'invalid_request_error', 'input');
    }
    await this.makeRoom(context.appId);
    const effort = this.deps.reasoningEffort(context.appId, request.reasoningEffort);
    // A fresh thread takes every system/developer message as developer instructions.
    const instructions = request.items.flatMap((item) => item.type === 'message' && (item.role === 'system' || item.role === 'developer')
      ? [textOf(item.content)] : []).filter(Boolean).join('\n\n');
    const text = this.userText(tail);
    let runtime: BridgeRuntimeHandle;
    try { runtime = this.deps.createRuntime(context.appId); } catch (error) { throw codexError(error); }
    const now = this.now();
    const session: BridgeSession = {
      id: mintId('agsess'), appId: context.appId, modelId: model.id, upstreamModel: model.upstreamId, effort, toolsKey: key,
      toolNames: new Set(request.tools.map((tool) => qualifiedToolName(tool))), runtime, threadId: null, turnId: null, status: 'starting',
      transcript: [...prefix, ...tail], pending: new Map(), lastBatch: [], queue: new EventQueue(), attached: false,
      createdAt: now, lastActivityAt: now, turns: 0, toolCalls: 0, toolResults: 0, failedToolResults: 0, usage: null, closeReason: null, timers: {},
    };
    this.sessions.set(session.id, session);
    this.stats.sessionsCreated += 1;
    session.timers.ttl = setTimeout(() => { this.stats.expired += 1; void this.terminate(session, 'bridge_session_expired', true); }, this.deps.config.sessionTtlMs);
    session.timers.ttl.unref?.();
    try {
      session.threadId = await runtime.bridgeStartThread({ model: model.upstreamId, reasoningEffort: effort, developerInstructions: instructions,
        dynamicTools: toDynamicTools(request.tools), sink: (threadId) => this.sink(session, threadId) });
      const injected = toInjectedItems(prefix);
      if (injected.length > 0) {
        await runtime.bridgeInjectItems(session.threadId, injected);
        this.stats.historyInjections += 1;
      }
      session.status = 'running';
      const turnId = await runtime.bridgeStartTurn({ threadId: session.threadId, model: model.upstreamId, reasoningEffort: effort, text });
      if (session.turnId && session.turnId !== turnId) throw new CodexRuntimeError('codex_turn_mismatch');
      session.turnId = turnId;
      session.turns += 1;
      this.stats.turnsStarted += 1;
    } catch (error) {
      await this.terminate(session, error instanceof CodexRuntimeError ? error.code : 'codex_bridge_start_failed', false);
      throw codexError(error);
    }
    return session;
  }

  private async *pump(session: BridgeSession, request: CanonicalRequest, model: AgenticModel, context: AgenticCallContext): AsyncGenerator<CanonicalStreamEvent, void, void> {
    const assembler = new ResponseAssembler({ model: model.id, provider: this.id, tools: request.tools, limits: context.limits,
      streamingMode: 'native', ignoredParameters: context.ignoredParameters });
    const baseline = session.usage;
    let usageNow = session.usage;
    let batchDeadline: number | null = null;
    let text = '';
    const batch: string[] = [];
    const onAbort = () => { this.stats.cancelled += 1; void this.terminate(session, 'request_cancelled', true); };
    session.attached = true;
    context.signal.addEventListener('abort', onAbort, { once: true });
    const usage = (): CanonicalUsage | undefined => {
      if (usageNow?.totalTokens == null) return undefined;
      const delta = (field: keyof CodexTokenUsage) => Math.max(0, (usageNow?.[field] ?? 0) - (baseline?.[field] ?? 0));
      return { inputTokens: delta('inputTokens'), outputTokens: delta('outputTokens'), totalTokens: delta('totalTokens'),
        cachedInputTokens: delta('cachedInputTokens'), reasoningTokens: delta('reasoningOutputTokens'), source: 'upstream' };
    };
    try {
      yield* assembler.drain();
      while (true) {
        if (context.signal.aborted) throw new AgenticError('request_cancelled', 'The request was cancelled.', 499, 'api_error');
        const now = this.now();
        if (batchDeadline === null && now >= context.deadline) {
          await this.terminate(session, 'codex_timeout', true);
          throw new AgenticError('upstream_timeout', 'The Codex turn did not yield before the request deadline.', 504, 'api_error');
        }
        const event = await session.queue.next(batchDeadline !== null ? batchDeadline - now : context.deadline - now);
        if (event === null) {
          if (batchDeadline === null) continue;
          // Parallel siblings had their window: hand the batch to the harness, keep the turn suspended.
          assembler.finish({ finishReason: 'tool_calls', usage: usage() });
          if (text) session.transcript.push({ type: 'message', role: 'assistant', content: [{ type: 'text', text }] });
          for (const id of batch) {
            const call = session.pending.get(id)!;
            const declared = request.tools.find((tool) => qualifiedToolName(tool) === call.name);
            session.transcript.push({ type: 'tool_call', call: { id, kind: 'function', name: declared?.name ?? call.name, input: call.input,
              ...(declared?.type === 'function' && declared.namespace ? { namespace: declared.namespace } : {}) } });
          }
          session.lastBatch = [...batch];
          session.usage = usageNow;
          session.status = 'awaiting_results';
          session.lastActivityAt = this.now();
          this.armWait(session);
          yield* assembler.drain();
          return;
        }
        switch (event.type) {
          case 'delta':
            text += event.text;
            assembler.textDelta(event.text);
            break;
          case 'tool_call': {
            const call = session.pending.get(event.callId);
            if (!call) break;
            assembler.completeToolCall({ kind: 'function', name: call.name, input: call.input, callId: call.gatewayId });
            batch.push(call.gatewayId);
            batchDeadline = this.now() + this.deps.config.toolBatchWindowMs;
            break;
          }
          case 'usage':
            usageNow = event.usage;
            break;
          case 'completed': {
            if (batch.length > 0) { await this.terminate(session, 'codex_protocol_error', true); throw new AgenticError('upstream_protocol_error', 'Codex completed a turn with unanswered tool calls.', 502); }
            if (event.status !== 'completed') {
              const code = event.status === 'interrupted' ? 'codex_turn_interrupted' : failureCode(event.errorInfo);
              await this.terminate(session, code, false);
              throw codexError(new CodexRuntimeError(code));
            }
            assembler.finish({ finishReason: 'stop', usage: usage() });
            if (text) session.transcript.push({ type: 'message', role: 'assistant', content: [{ type: 'text', text }] });
            session.usage = usageNow;
            session.status = 'idle';
            session.turnId = null;
            session.lastBatch = [];
            session.lastActivityAt = this.now();
            this.armIdle(session);
            yield* assembler.drain();
            return;
          }
          case 'closed':
            throw codexError(new CodexRuntimeError(event.code));
        }
        yield* assembler.drain();
      }
    } catch (error) {
      if (session.status !== 'closed') await this.terminate(session, error instanceof AgenticError ? error.code : 'codex_bridge_failed', true);
      throw error instanceof AgenticError ? error : codexError(error);
    } finally {
      session.attached = false;
      context.signal.removeEventListener('abort', onAbort);
    }
  }
}
