import { readFileSync } from 'node:fs';
import path from 'node:path';

import { capabilities, parseDeclaredCapabilities, type ModelCapabilities } from './capabilities.js';
import { DEFAULT_AGENTIC_LIMITS, type AgenticLimits } from './validation.js';

export type ContentRetention = 'none' | 'redacted' | 'full';

export interface DeclaredModel { id: string; upstreamId: string; capabilities: ModelCapabilities }

export interface DeclaredProvider {
  id: string;
  label: string;
  kind: 'openai-chat' | 'ollama';
  baseUrl: string;
  apiKey?: string;
  timeoutMs: number;
  maxConcurrency: number;
  streamUsage: boolean;
  developerAsSystem: boolean;
  models: DeclaredModel[];
}

export interface CodexBridgeConfig {
  enabled: boolean;
  maxSessions: number;
  /** Sessions one app may hold at once (idle ones are evicted first). */
  maxSessionsPerApp: number;
  /** Hard ceiling on a bridge session's lifetime. */
  sessionTtlMs: number;
  /** A suspended turn waiting for tool results is interrupted after this long. */
  toolResultWaitMs: number;
  /** After the first dynamic tool call, wait this long for parallel siblings before answering. */
  toolBatchWindowMs: number;
  /** Idle (turn completed) sessions are closed after this long. */
  idleTtlMs: number;
  maxToolCallsPerSession: number;
}

export interface AgenticConfig {
  enabled: boolean;
  anthropicSurfaceEnabled: boolean;
  requestTimeoutMs: number;
  maxBodyBytes: number;
  contentRetention: ContentRetention;
  limits: AgenticLimits;
  geminiModels: Array<{ id: string; capabilities: ModelCapabilities }>;
  nvidiaModels: Array<{ id: string; capabilities: ModelCapabilities }>;
  providers: DeclaredProvider[];
  fallbackModels: string[];
  codexBridge: CodexBridgeConfig;
}

export const GEMINI_AGENTIC_CAPABILITIES = capabilities({
  functionTools: true, parallelToolCalls: true, toolChoiceRequired: true, toolChoiceNamed: true,
  vision: true, toolResultErrorFlag: true, streaming: 'buffered', reasoningEfforts: ['minimal', 'low', 'medium', 'high'],
});

export const NVIDIA_AGENTIC_CAPABILITIES = capabilities({
  functionTools: true, parallelToolCalls: true, parallelToolCallsControl: false, toolChoiceRequired: true, toolChoiceNamed: true,
  streaming: 'native', streamingToolArguments: true,
});

export const CODEX_BRIDGE_CAPABILITIES = capabilities({
  functionTools: true, parallelToolCalls: true, toolResultImages: true, toolResultErrorFlag: true,
  streaming: 'native', streamingToolArguments: false,
});

const PROVIDER_ID = /^[a-z][a-z0-9-]{1,31}$/;
const RESERVED_PROVIDER_IDS = new Set(['gemini-api', 'nvidia', 'codex', 'codex-bridge', 'ollama', 'gemini', 'openai', 'anthropic']);

function list(env: NodeJS.ProcessEnv, key: string): string[] {
  return (env[key] ?? '').split(',').map((entry) => entry.trim()).filter(Boolean);
}

function bounded(env: NodeJS.ProcessEnv, key: string, fallback: number, min: number, max: number): number {
  const raw = env[key];
  if (raw === undefined || raw === '') return fallback;
  const value = Number(raw);
  if (!Number.isInteger(value) || value < min || value > max) throw new Error(`Invalid ${key}`);
  return value;
}

/**
 * Operator-declared OpenAI-compatible and Ollama backends. Secrets are never inline:
 * `apiKeyEnv` names the environment variable that holds the key.
 */
export function parseProviders(raw: unknown, env: NodeJS.ProcessEnv): DeclaredProvider[] {
  if (raw === undefined || raw === null) return [];
  const entries = Array.isArray(raw) ? raw : (raw as { providers?: unknown }).providers;
  if (!Array.isArray(entries)) throw new Error('Agentic providers must be an array.');
  const seen = new Set<string>();
  return entries.map((entry, index) => {
    if (!entry || typeof entry !== 'object') throw new Error(`Agentic provider #${index} is invalid.`);
    const record = entry as Record<string, unknown>;
    const id = String(record.id ?? '');
    if (!PROVIDER_ID.test(id) || RESERVED_PROVIDER_IDS.has(id) || seen.has(id)) throw new Error(`Agentic provider id "${id}" is invalid, reserved or duplicated.`);
    seen.add(id);
    const kind = record.kind === 'ollama' ? 'ollama' : record.kind === 'openai-chat' || record.kind === undefined ? 'openai-chat' : null;
    if (!kind) throw new Error(`Agentic provider "${id}" has an unsupported kind.`);
    const baseUrl = String(record.baseUrl ?? '');
    let url: URL;
    try { url = new URL(baseUrl); } catch { throw new Error(`Agentic provider "${id}" has an invalid baseUrl.`); }
    if (url.protocol !== 'http:' && url.protocol !== 'https:') throw new Error(`Agentic provider "${id}" baseUrl must be http(s).`);
    if (url.username || url.password) throw new Error(`Agentic provider "${id}" baseUrl must not embed credentials; use apiKeyEnv.`);
    if (record.apiKey !== undefined) throw new Error(`Agentic provider "${id}" must reference a key with apiKeyEnv, not an inline apiKey.`);
    const apiKeyEnv = typeof record.apiKeyEnv === 'string' ? record.apiKeyEnv : undefined;
    const apiKey = apiKeyEnv ? env[apiKeyEnv]?.trim() : undefined;
    if (apiKeyEnv && !apiKey) throw new Error(`Agentic provider "${id}" references unset ${apiKeyEnv}.`);
    const models = Array.isArray(record.models) ? record.models : [];
    const defaults = parseDeclaredCapabilities(record.capabilities);
    return {
      id,
      label: typeof record.label === 'string' ? record.label.slice(0, 80) : id,
      kind,
      baseUrl: baseUrl.replace(/\/$/, ''),
      ...(apiKey ? { apiKey } : {}),
      timeoutMs: typeof record.timeoutMs === 'number' && record.timeoutMs >= 1_000 && record.timeoutMs <= 900_000 ? record.timeoutMs : 300_000,
      maxConcurrency: typeof record.maxConcurrency === 'number' && record.maxConcurrency >= 1 && record.maxConcurrency <= 256 ? record.maxConcurrency : 4,
      streamUsage: record.streamUsage !== false,
      developerAsSystem: record.developerAsSystem !== false,
      models: models.map((model, modelIndex) => {
        if (!model || typeof model !== 'object') throw new Error(`Model #${modelIndex} of "${id}" is invalid.`);
        const m = model as Record<string, unknown>;
        const modelId = String(m.id ?? '').trim();
        if (!/^[a-zA-Z0-9._:/-]{1,128}$/.test(modelId)) throw new Error(`Model id "${modelId}" of "${id}" is invalid.`);
        return {
          id: (typeof m.publicId === 'string' && m.publicId.trim() ? m.publicId.trim() : `${id}/${modelId}`).toLowerCase(),
          upstreamId: typeof m.upstreamId === 'string' && m.upstreamId ? m.upstreamId : modelId,
          capabilities: parseDeclaredCapabilities(m.capabilities, defaults),
        };
      }),
    };
  });
}

export function readAgenticConfig(env: NodeJS.ProcessEnv, rootDir: string): AgenticConfig {
  const providersPath = env.GEMROUTER_AGENTIC_PROVIDERS_PATH?.trim();
  let rawProviders: unknown;
  if (env.GEMROUTER_AGENTIC_PROVIDERS?.trim()) rawProviders = JSON.parse(env.GEMROUTER_AGENTIC_PROVIDERS);
  else if (providersPath) rawProviders = JSON.parse(readFileSync(path.resolve(rootDir, providersPath), 'utf8'));
  const retention = env.GEMROUTER_AGENTIC_LOG_CONTENT?.trim();
  return {
    enabled: env.GEMROUTER_AGENTIC_ENABLED === 'true',
    anthropicSurfaceEnabled: env.GEMROUTER_AGENTIC_ANTHROPIC_ENABLED === 'true',
    requestTimeoutMs: bounded(env, 'GEMROUTER_AGENTIC_TIMEOUT_MS', 300_000, 1_000, 900_000),
    maxBodyBytes: bounded(env, 'GEMROUTER_AGENTIC_MAX_BODY_BYTES', 16 * 1_048_576, 1_048_576, 64 * 1_048_576),
    contentRetention: retention === 'full' || retention === 'redacted' ? retention : 'none',
    limits: {
      ...DEFAULT_AGENTIC_LIMITS,
      maxTools: bounded(env, 'GEMROUTER_AGENTIC_MAX_TOOLS', DEFAULT_AGENTIC_LIMITS.maxTools, 1, 512),
      maxToolCallsPerResponse: bounded(env, 'GEMROUTER_AGENTIC_MAX_TOOL_CALLS', DEFAULT_AGENTIC_LIMITS.maxToolCallsPerResponse, 1, 256),
      maxToolResultBytes: bounded(env, 'GEMROUTER_AGENTIC_MAX_TOOL_RESULT_BYTES', DEFAULT_AGENTIC_LIMITS.maxToolResultBytes, 1_024, 16 * 1_048_576),
    },
    geminiModels: list(env, 'GEMROUTER_AGENTIC_GEMINI_MODELS').map((id) => ({ id: id.toLowerCase(), capabilities: GEMINI_AGENTIC_CAPABILITIES })),
    nvidiaModels: list(env, 'GEMROUTER_NVIDIA_TOOL_MODELS').map((id) => ({ id, capabilities: NVIDIA_AGENTIC_CAPABILITIES })),
    providers: parseProviders(rawProviders, env),
    fallbackModels: list(env, 'GEMROUTER_AGENTIC_FALLBACK_MODELS').map((id) => id.toLowerCase()),
    codexBridge: {
      enabled: env.GEMROUTER_CODEX_BRIDGE_ENABLED === 'true',
      maxSessions: bounded(env, 'GEMROUTER_CODEX_BRIDGE_MAX_SESSIONS', 2, 1, 16),
      maxSessionsPerApp: bounded(env, 'GEMROUTER_CODEX_BRIDGE_MAX_SESSIONS_PER_APP', 1, 1, 16),
      sessionTtlMs: bounded(env, 'GEMROUTER_CODEX_BRIDGE_SESSION_TTL_MS', 30 * 60_000, 10_000, 4 * 60 * 60_000),
      toolResultWaitMs: bounded(env, 'GEMROUTER_CODEX_BRIDGE_TOOL_WAIT_MS', 10 * 60_000, 1_000, 60 * 60_000),
      toolBatchWindowMs: bounded(env, 'GEMROUTER_CODEX_BRIDGE_BATCH_WINDOW_MS', 250, 0, 5_000),
      idleTtlMs: bounded(env, 'GEMROUTER_CODEX_BRIDGE_IDLE_TTL_MS', 5 * 60_000, 1_000, 60 * 60_000),
      maxToolCallsPerSession: bounded(env, 'GEMROUTER_CODEX_BRIDGE_MAX_TOOL_CALLS', 256, 1, 10_000),
    },
  };
}
