import { invalid } from './errors.js';
import { qualifiedToolName, type CanonicalItem, type CanonicalTool, type JsonSchema, type ToolChoice } from './protocol.js';

export interface AgenticLimits {
  maxTools: number;
  maxToolSchemaBytes: number;
  maxToolCallsPerResponse: number;
  maxToolResultBytes: number;
  maxItems: number;
  maxSchemaDepth: number;
}

export const DEFAULT_AGENTIC_LIMITS: AgenticLimits = {
  maxTools: 128,
  maxToolSchemaBytes: 65_536,
  maxToolCallsPerResponse: 32,
  maxToolResultBytes: 1_048_576,
  maxItems: 2_048,
  maxSchemaDepth: 32,
};

/** OpenAI's documented function-name rule; the strictest common denominator across surfaces. */
export const TOOL_NAME_PATTERN = /^[a-zA-Z0-9_-]{1,64}$/;
/** Tool call ids are echoed by clients; restrict to a safe, log-friendly alphabet. */
export const TOOL_CALL_ID_PATTERN = /^[a-zA-Z0-9_.:-]{1,128}$/;

export function assertToolName(name: unknown, param: string): string {
  if (typeof name !== 'string' || !TOOL_NAME_PATTERN.test(name)) {
    throw invalid('invalid_tool_name', 'Tool names must match ^[a-zA-Z0-9_-]{1,64}$.', param);
  }
  return name;
}

export function assertToolCallId(id: unknown, param: string): string {
  if (typeof id !== 'string' || !TOOL_CALL_ID_PATTERN.test(id)) {
    throw invalid('invalid_tool_call_id', 'Tool call ids must match ^[a-zA-Z0-9_.:-]{1,128}$.', param);
  }
  return id;
}

function schemaDepth(value: unknown, depth = 0, limit = 64): number {
  if (depth > limit) return depth;
  if (!value || typeof value !== 'object') return depth;
  let max = depth;
  for (const child of Object.values(value as Record<string, unknown>)) {
    max = Math.max(max, schemaDepth(child, depth + 1, limit));
    if (max > limit) break;
  }
  return max;
}

export function normalizeParametersSchema(raw: unknown, param: string, limits: AgenticLimits): JsonSchema {
  if (raw === undefined || raw === null) return { type: 'object', properties: {} };
  if (typeof raw !== 'object' || Array.isArray(raw)) {
    throw invalid('invalid_tool_schema', 'Tool parameters must be a JSON Schema object.', param);
  }
  const schema = raw as JsonSchema;
  if (schema.type !== undefined && schema.type !== 'object') {
    throw invalid('invalid_tool_schema', 'Tool parameters must describe a JSON object (type: "object").', param);
  }
  const bytes = Buffer.byteLength(JSON.stringify(schema));
  if (bytes > limits.maxToolSchemaBytes) {
    throw invalid('tool_schema_too_large', `Tool schema exceeds ${limits.maxToolSchemaBytes} bytes.`, param);
  }
  if (schemaDepth(schema) > limits.maxSchemaDepth) {
    throw invalid('tool_schema_too_deep', `Tool schema nesting exceeds ${limits.maxSchemaDepth} levels.`, param);
  }
  if (schema.properties !== undefined && (typeof schema.properties !== 'object' || Array.isArray(schema.properties))) {
    throw invalid('invalid_tool_schema', 'Tool schema "properties" must be an object.', param);
  }
  if (schema.required !== undefined && (!Array.isArray(schema.required) || schema.required.some((entry) => typeof entry !== 'string'))) {
    throw invalid('invalid_tool_schema', 'Tool schema "required" must be an array of strings.', param);
  }
  return { type: 'object', ...schema };
}

export function validateToolSet(tools: CanonicalTool[], limits: AgenticLimits): void {
  if (tools.length > limits.maxTools) {
    throw invalid('too_many_tools', `At most ${limits.maxTools} tools may be declared.`, 'tools');
  }
  const seen = new Set<string>();
  for (const [index, tool] of tools.entries()) {
    const qualified = qualifiedToolName(tool);
    if (!TOOL_NAME_PATTERN.test(qualified)) throw invalid('invalid_tool_name', `Namespaced tool "${qualified}" exceeds 64 characters.`, `tools[${index}]`);
    if (seen.has(qualified)) throw invalid('duplicate_tool_name', `Tool "${qualified}" is declared more than once.`, `tools[${index}]`);
    seen.add(qualified);
  }
}

export function validateToolChoice(choice: ToolChoice, tools: CanonicalTool[]): void {
  if ((choice.type === 'required' || choice.type === 'tool') && tools.length === 0) {
    throw invalid('tool_choice_without_tools', 'tool_choice requires at least one declared tool.', 'tool_choice');
  }
  if (choice.type === 'tool' && !tools.some((tool) => qualifiedToolName(tool) === choice.name)) {
    throw invalid('unknown_tool_choice', `tool_choice names undeclared tool "${choice.name}".`, 'tool_choice');
  }
}

/**
 * Structural conversation checks shared by every surface:
 * every tool result answers exactly one earlier tool call, ids are unique and the
 * result kind matches the call kind. This blocks result injection for ids the
 * conversation never issued and duplicate result submission inside one request.
 */
export function validateConversation(items: CanonicalItem[], limits: AgenticLimits): void {
  if (items.length === 0) throw invalid('empty_input', 'The conversation must contain at least one item.', 'input');
  if (items.length > limits.maxItems) throw invalid('too_many_items', `At most ${limits.maxItems} conversation items are accepted.`, 'input');
  const calls = new Map<string, { kind: string; answered: boolean }>();
  for (const item of items) {
    if (item.type === 'tool_call') {
      if (calls.has(item.call.id)) throw invalid('duplicate_tool_call_id', `Tool call id "${item.call.id}" appears more than once.`, 'input');
      calls.set(item.call.id, { kind: item.call.kind, answered: false });
    } else if (item.type === 'tool_result') {
      const call = calls.get(item.callId);
      if (!call) throw invalid('unknown_tool_call_id', `Tool result references unknown tool call id "${item.callId}".`, 'input');
      if (call.answered) throw invalid('duplicate_tool_result', `Tool call "${item.callId}" already has a result.`, 'input');
      if (call.kind !== item.kind) throw invalid('tool_result_kind_mismatch', `Tool result kind does not match call "${item.callId}".`, 'input');
      const bytes = item.content.reduce((sum, part) => sum + Buffer.byteLength(part.type === 'text' ? part.text : part.data), 0);
      if (bytes > limits.maxToolResultBytes) throw invalid('tool_result_too_large', `Tool result exceeds ${limits.maxToolResultBytes} bytes.`, 'input');
      call.answered = true;
    }
  }
}

// ---------------------------------------------------------------------------
// Minimal, dependency-free JSON Schema validator for tool arguments.
// Supports the keywords strict function calling relies on. Unknown keywords are
// ignored (documented in docs/agentic-gateway.md). `pattern` is evaluated only
// for short patterns to bound regular-expression cost.
// ---------------------------------------------------------------------------

export interface SchemaViolation { path: string; message: string }

function typeOf(value: unknown): string {
  if (value === null) return 'null';
  if (Array.isArray(value)) return 'array';
  if (typeof value === 'number') return Number.isInteger(value) ? 'integer' : 'number';
  return typeof value;
}

function matchesType(value: unknown, expected: string): boolean {
  const actual = typeOf(value);
  if (expected === 'number') return actual === 'number' || actual === 'integer';
  return actual === expected;
}

function resolveRef(root: JsonSchema, ref: string): JsonSchema | null {
  if (!ref.startsWith('#/')) return null;
  let cursor: unknown = root;
  for (const segment of ref.slice(2).split('/')) {
    const key = segment.replace(/~1/g, '/').replace(/~0/g, '~');
    if (!cursor || typeof cursor !== 'object') return null;
    cursor = (cursor as Record<string, unknown>)[key];
  }
  return cursor && typeof cursor === 'object' ? cursor as JsonSchema : null;
}

export function validateAgainstSchema(value: unknown, schema: JsonSchema, root: JsonSchema = schema, path = '$', depth = 0, out: SchemaViolation[] = []): SchemaViolation[] {
  if (out.length >= 16 || depth > 64) return out;
  if (typeof schema.$ref === 'string') {
    const target = resolveRef(root, schema.$ref);
    if (!target) { out.push({ path, message: `unresolvable $ref ${schema.$ref}` }); return out; }
    return validateAgainstSchema(value, target, root, path, depth + 1, out);
  }
  const types = Array.isArray(schema.type) ? schema.type as string[] : typeof schema.type === 'string' ? [schema.type] : null;
  if (types && !types.some((type) => matchesType(value, type))) {
    out.push({ path, message: `expected ${types.join('|')}, got ${typeOf(value)}` });
    return out;
  }
  if (Array.isArray(schema.enum) && !schema.enum.some((entry) => JSON.stringify(entry) === JSON.stringify(value))) {
    out.push({ path, message: 'value is not one of the allowed enum values' });
  }
  if ('const' in schema && JSON.stringify(schema.const) !== JSON.stringify(value)) {
    out.push({ path, message: 'value does not equal const' });
  }
  for (const keyword of ['anyOf', 'oneOf'] as const) {
    const branches = schema[keyword];
    if (Array.isArray(branches) && branches.length > 0) {
      const passing = branches.filter((branch) => validateAgainstSchema(value, branch as JsonSchema, root, path, depth + 1, []).length === 0).length;
      if (keyword === 'anyOf' ? passing === 0 : passing !== 1) out.push({ path, message: `value does not satisfy ${keyword}` });
    }
  }
  if (Array.isArray(schema.allOf)) {
    for (const branch of schema.allOf) validateAgainstSchema(value, branch as JsonSchema, root, path, depth + 1, out);
  }
  if (typeof value === 'string') {
    if (typeof schema.minLength === 'number' && value.length < schema.minLength) out.push({ path, message: `shorter than ${schema.minLength}` });
    if (typeof schema.maxLength === 'number' && value.length > schema.maxLength) out.push({ path, message: `longer than ${schema.maxLength}` });
    if (typeof schema.pattern === 'string' && schema.pattern.length <= 256 && value.length <= 65_536) {
      try { if (!new RegExp(schema.pattern, 'u').test(value)) out.push({ path, message: 'does not match pattern' }); } catch { /* invalid pattern: ignore */ }
    }
  }
  if (typeof value === 'number') {
    if (typeof schema.minimum === 'number' && value < schema.minimum) out.push({ path, message: `less than ${schema.minimum}` });
    if (typeof schema.maximum === 'number' && value > schema.maximum) out.push({ path, message: `greater than ${schema.maximum}` });
    if (typeof schema.exclusiveMinimum === 'number' && value <= schema.exclusiveMinimum) out.push({ path, message: `not greater than ${schema.exclusiveMinimum}` });
    if (typeof schema.exclusiveMaximum === 'number' && value >= schema.exclusiveMaximum) out.push({ path, message: `not less than ${schema.exclusiveMaximum}` });
  }
  if (Array.isArray(value)) {
    if (typeof schema.minItems === 'number' && value.length < schema.minItems) out.push({ path, message: `fewer than ${schema.minItems} items` });
    if (typeof schema.maxItems === 'number' && value.length > schema.maxItems) out.push({ path, message: `more than ${schema.maxItems} items` });
    if (schema.items && typeof schema.items === 'object' && !Array.isArray(schema.items)) {
      value.forEach((entry, index) => validateAgainstSchema(entry, schema.items as JsonSchema, root, `${path}[${index}]`, depth + 1, out));
    }
  }
  if (value && typeof value === 'object' && !Array.isArray(value)) {
    const record = value as Record<string, unknown>;
    const properties = (schema.properties && typeof schema.properties === 'object' ? schema.properties : {}) as Record<string, JsonSchema>;
    if (Array.isArray(schema.required)) {
      for (const key of schema.required as string[]) if (!(key in record)) out.push({ path: `${path}.${key}`, message: 'is required' });
    }
    for (const [key, child] of Object.entries(record)) {
      if (key in properties) validateAgainstSchema(child, properties[key], root, `${path}.${key}`, depth + 1, out);
      else if (schema.additionalProperties === false) out.push({ path: `${path}.${key}`, message: 'is not allowed (additionalProperties: false)' });
      else if (schema.additionalProperties && typeof schema.additionalProperties === 'object') {
        validateAgainstSchema(child, schema.additionalProperties as JsonSchema, root, `${path}.${key}`, depth + 1, out);
      }
    }
  }
  return out;
}

/** Parse and (optionally strictly) validate model-emitted function arguments. */
export function checkFunctionArguments(raw: string, schema: JsonSchema, strict: boolean): { ok: true; value: unknown } | { ok: false; reason: string } {
  let value: unknown;
  try { value = raw.trim() ? JSON.parse(raw) : {}; } catch { return { ok: false, reason: 'arguments are not valid JSON' }; }
  if (!value || typeof value !== 'object' || Array.isArray(value)) return { ok: false, reason: 'arguments must be a JSON object' };
  if (!strict) return { ok: true, value };
  const violations = validateAgainstSchema(value, schema);
  if (violations.length > 0) return { ok: false, reason: violations.slice(0, 4).map((entry) => `${entry.path} ${entry.message}`).join('; ') };
  return { ok: true, value };
}
