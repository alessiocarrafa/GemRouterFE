import { AgenticError } from './errors.js';
import type { CanonicalRequest } from './protocol.js';
import type { AgenticLimits } from './validation.js';

/** Per-application agentic grants. Absent policy means every agentic capability is denied. */
export interface AppAgenticPolicy {
  enabled: boolean;
  /** Provider ids the app may use for agentic traffic. Empty means none. */
  providers: string[];
  /** Exact tool names or `prefix*` patterns. Empty means any valid name. */
  toolAllowlist: string[];
  maxToolsPerRequest?: number;
  maxToolCallsPerResponse?: number;
  /** Mode B: Codex app-server dynamic tool bridge. */
  codexBridge: boolean;
  /** Allow the Anthropic Messages surface (/v1/messages) for this app. */
  messagesSurface: boolean;
}

const TOOL_PATTERN = /^[a-zA-Z0-9_-]{1,64}\*?$/;

export function sanitizeAgenticPolicy(raw: unknown): AppAgenticPolicy | null {
  if (raw === undefined || raw === null) return null;
  if (typeof raw !== 'object' || Array.isArray(raw)) throw new Error('Invalid agentic policy');
  const record = raw as Record<string, unknown>;
  const strings = (value: unknown, pattern: RegExp, label: string): string[] => {
    if (value === undefined) return [];
    if (!Array.isArray(value) || value.length > 256 || value.some((entry) => typeof entry !== 'string' || !pattern.test(entry))) {
      throw new Error(`Invalid agentic ${label}`);
    }
    return [...new Set(value as string[])];
  };
  const limit = (value: unknown, max: number, label: string): number | undefined => {
    if (value === undefined || value === null) return undefined;
    if (typeof value !== 'number' || !Number.isInteger(value) || value < 1 || value > max) throw new Error(`Invalid agentic ${label}`);
    return value;
  };
  for (const key of ['enabled', 'codexBridge', 'messagesSurface']) {
    if (record[key] !== undefined && typeof record[key] !== 'boolean') throw new Error(`Invalid agentic ${key}`);
  }
  return {
    enabled: record.enabled === true,
    providers: strings(record.providers, /^[a-z][a-z0-9-]{1,31}$/, 'providers'),
    toolAllowlist: strings(record.toolAllowlist, TOOL_PATTERN, 'tool allowlist'),
    ...(limit(record.maxToolsPerRequest, 512, 'maxToolsPerRequest') !== undefined ? { maxToolsPerRequest: record.maxToolsPerRequest as number } : {}),
    ...(limit(record.maxToolCallsPerResponse, 256, 'maxToolCallsPerResponse') !== undefined ? { maxToolCallsPerResponse: record.maxToolCallsPerResponse as number } : {}),
    codexBridge: record.codexBridge === true,
    messagesSurface: record.messagesSurface === true,
  };
}

export function toolNameAllowed(name: string, allowlist: string[]): boolean {
  if (allowlist.length === 0) return true;
  return allowlist.some((pattern) => pattern.endsWith('*') ? name.startsWith(pattern.slice(0, -1)) : name === pattern);
}

/** Effective limits: the app can only tighten the gateway limits, never raise them. */
export function effectiveLimits(base: AgenticLimits, policy: AppAgenticPolicy): AgenticLimits {
  return {
    ...base,
    maxTools: Math.min(base.maxTools, policy.maxToolsPerRequest ?? base.maxTools),
    maxToolCallsPerResponse: Math.min(base.maxToolCallsPerResponse, policy.maxToolCallsPerResponse ?? base.maxToolCallsPerResponse),
  };
}

export function enforceToolPolicy(request: CanonicalRequest, policy: AppAgenticPolicy, limits: AgenticLimits): void {
  if (request.tools.length > limits.maxTools) {
    throw new AgenticError('too_many_tools', `This app may declare at most ${limits.maxTools} tools.`, 403, 'permission_error', 'tools');
  }
  for (const tool of request.tools) {
    if (!toolNameAllowed(tool.name, policy.toolAllowlist)) {
      throw new AgenticError('tool_not_allowed', `Tool "${tool.name}" is not in this app's tool allowlist.`, 403, 'permission_error', 'tools');
    }
  }
}
