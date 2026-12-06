import { AgenticError } from './errors.js';
import type { CanonicalRequest } from './protocol.js';

/**
 * Model-level capability record. Every field states what the serving adapter can do
 * natively, not what a client wishes for. Unknown means false.
 */
export interface ModelCapabilities {
  functionTools: boolean;
  customTools: boolean;
  /** Can return more than one tool call in a single response. */
  parallelToolCalls: boolean;
  /** Honours `parallel_tool_calls: false`. */
  parallelToolCallsControl: boolean;
  toolChoiceRequired: boolean;
  toolChoiceNamed: boolean;
  /** `native`: provider enforces strict schemas; `gateway`: the gateway validates arguments. */
  strictSchemas: 'native' | 'gateway';
  structuredOutputs: boolean;
  vision: boolean;
  toolResultImages: boolean;
  /** Tool results can carry a failure flag without changing their content. */
  toolResultErrorFlag: boolean;
  streaming: 'native' | 'buffered';
  streamingToolArguments: boolean;
  contextWindow: number | null;
  reasoningEfforts: string[];
  statelessContinuation: boolean;
  persistentSessions: boolean;
}

export const NO_CAPABILITIES: ModelCapabilities = {
  functionTools: false,
  customTools: false,
  parallelToolCalls: false,
  parallelToolCallsControl: false,
  toolChoiceRequired: false,
  toolChoiceNamed: false,
  strictSchemas: 'gateway',
  structuredOutputs: false,
  vision: false,
  toolResultImages: false,
  toolResultErrorFlag: false,
  streaming: 'buffered',
  streamingToolArguments: false,
  contextWindow: null,
  reasoningEfforts: [],
  statelessContinuation: true,
  persistentSessions: false,
};

export function capabilities(overrides: Partial<ModelCapabilities>): ModelCapabilities {
  return { ...NO_CAPABILITIES, ...overrides };
}

const BOOLEAN_KEYS: Array<keyof ModelCapabilities> = ['functionTools', 'customTools', 'parallelToolCalls', 'parallelToolCallsControl',
  'toolChoiceRequired', 'toolChoiceNamed', 'structuredOutputs', 'vision', 'toolResultImages', 'toolResultErrorFlag',
  'streamingToolArguments', 'statelessContinuation', 'persistentSessions'];

/** Parse operator-declared capabilities. Absent keys stay at the conservative default. */
export function parseDeclaredCapabilities(raw: unknown, base: ModelCapabilities = NO_CAPABILITIES): ModelCapabilities {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return { ...base };
  const record = raw as Record<string, unknown>;
  const result: ModelCapabilities = { ...base, reasoningEfforts: [...base.reasoningEfforts] };
  for (const key of BOOLEAN_KEYS) {
    if (typeof record[key] === 'boolean') (result as unknown as Record<string, unknown>)[key] = record[key];
  }
  if (record.strictSchemas === 'native' || record.strictSchemas === 'gateway') result.strictSchemas = record.strictSchemas;
  if (record.streaming === 'native' || record.streaming === 'buffered') result.streaming = record.streaming;
  if (typeof record.contextWindow === 'number' && Number.isInteger(record.contextWindow) && record.contextWindow > 0) result.contextWindow = record.contextWindow;
  if (Array.isArray(record.reasoningEfforts)) result.reasoningEfforts = record.reasoningEfforts.filter((entry): entry is string => typeof entry === 'string');
  if (!result.streaming || result.streaming === 'buffered') result.streamingToolArguments = false;
  return result;
}

export type Requirement =
  | 'function_tools'
  | 'custom_tools'
  | 'tool_choice_required'
  | 'tool_choice_named'
  | 'structured_outputs'
  | 'vision'
  | 'tool_result_images'
  | 'persistent_sessions';

/** Capabilities a request cannot be served without. Advisory parameters are excluded. */
export function deriveRequirements(request: CanonicalRequest): Requirement[] {
  const needs = new Set<Requirement>();
  const kinds = new Set<string>();
  for (const tool of request.tools) kinds.add(tool.type);
  for (const item of request.items) {
    if (item.type === 'tool_call') kinds.add(item.call.kind);
    if (item.type === 'tool_result') {
      kinds.add(item.kind);
      if (item.content.some((part) => part.type === 'image')) needs.add('tool_result_images');
    }
    if (item.type === 'message' && item.content.some((part) => part.type === 'image')) needs.add('vision');
  }
  if (kinds.has('function')) needs.add('function_tools');
  if (kinds.has('custom')) needs.add('custom_tools');
  if (request.toolChoice.type === 'required') needs.add('tool_choice_required');
  if (request.toolChoice.type === 'tool') needs.add('tool_choice_named');
  if (request.responseFormat && request.responseFormat.type !== 'text') needs.add('structured_outputs');
  if (request.previousResponseId) needs.add('persistent_sessions');
  return [...needs];
}

const REQUIREMENT_CHECK: Record<Requirement, (caps: ModelCapabilities) => boolean> = {
  function_tools: (caps) => caps.functionTools,
  custom_tools: (caps) => caps.customTools,
  tool_choice_required: (caps) => caps.toolChoiceRequired,
  tool_choice_named: (caps) => caps.toolChoiceNamed,
  structured_outputs: (caps) => caps.structuredOutputs,
  vision: (caps) => caps.vision,
  tool_result_images: (caps) => caps.toolResultImages,
  persistent_sessions: (caps) => caps.persistentSessions,
};

export function missingRequirements(caps: ModelCapabilities, requirements: Requirement[]): Requirement[] {
  return requirements.filter((requirement) => !REQUIREMENT_CHECK[requirement](caps));
}

/** Parameters the client set that this model accepts but cannot enforce. */
export function advisoryGaps(caps: ModelCapabilities, request: CanonicalRequest): string[] {
  const gaps: string[] = [];
  if (!request.parallelToolCalls && request.tools.length > 0 && !caps.parallelToolCallsControl) gaps.push('parallel_tool_calls');
  if (request.reasoningEffort && !caps.reasoningEfforts.includes(request.reasoningEffort)) gaps.push('reasoning_effort');
  if (!caps.toolResultErrorFlag && request.items.some((item) => item.type === 'tool_result' && item.status === 'error')) gaps.push('tool_result.is_error');
  return gaps;
}

export function assertSatisfies(modelId: string, caps: ModelCapabilities, request: CanonicalRequest): void {
  const missing = missingRequirements(caps, deriveRequirements(request));
  if (missing.length > 0) {
    throw new AgenticError('capability_unsupported', `Model "${modelId}" does not support: ${missing.join(', ')}.`, 400, 'invalid_request_error', 'model');
  }
}
