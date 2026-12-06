import { invalid, unsupported } from '../errors.js';
import type { CanonicalItem, ContentPart, ResponseFormat, ToolKind } from '../protocol.js';

export type Json = Record<string, unknown>;

export function isRecord(value: unknown): value is Json {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}

export function optionalNumber(value: unknown, param: string, min = -Infinity, max = Infinity): number | undefined {
  if (value === undefined || value === null) return undefined;
  if (typeof value !== 'number' || !Number.isFinite(value) || value < min || value > max) {
    throw invalid('invalid_parameter', `${param} must be a number between ${min} and ${max}.`, param);
  }
  return value;
}

export function optionalInteger(value: unknown, param: string, min = 1, max = 1_000_000): number | undefined {
  const number = optionalNumber(value, param, min, max);
  if (number !== undefined && !Number.isInteger(number)) throw invalid('invalid_parameter', `${param} must be an integer.`, param);
  return number;
}

export function parseStop(value: unknown, param = 'stop'): string[] | undefined {
  if (value === undefined || value === null) return undefined;
  const list = typeof value === 'string' ? [value] : Array.isArray(value) ? value : null;
  if (!list || list.length > 16 || list.some((entry) => typeof entry !== 'string' || entry.length === 0 || entry.length > 256)) {
    throw invalid('invalid_parameter', `${param} must be a string or up to 16 non-empty strings.`, param);
  }
  return list as string[];
}

/** Parse a data: URL or bare URL into a canonical image part. */
export function imagePartFromUrl(url: unknown, param: string, detail?: unknown): ContentPart {
  if (typeof url !== 'string' || !url) throw invalid('invalid_image', 'Image parts require a URL or data URL.', param);
  const match = /^data:([a-zA-Z0-9.+/-]+);base64,([A-Za-z0-9+/=\s]+)$/.exec(url);
  const normalizedDetail = detail === 'low' || detail === 'high' || detail === 'auto' ? detail : undefined;
  if (match) {
    return { type: 'image', source: { kind: 'base64', mediaType: match[1].toLowerCase(), data: match[2].replace(/\s+/g, '') },
      ...(normalizedDetail ? { detail: normalizedDetail } : {}) };
  }
  if (!/^https:\/\//i.test(url)) throw invalid('invalid_image', 'Image URLs must be https:// or base64 data URLs.', param);
  return { type: 'image', source: { kind: 'url', url }, ...(normalizedDetail ? { detail: normalizedDetail } : {}) };
}

export function parseResponseFormat(value: unknown, param: string): ResponseFormat | undefined {
  if (value === undefined || value === null) return undefined;
  if (!isRecord(value)) throw invalid('invalid_response_format', `${param} must be an object.`, param);
  const type = value.type;
  if (type === 'text') return { type: 'text' };
  if (type === 'json_object') return { type: 'json_object' };
  if (type === 'json_schema') {
    const nested = isRecord(value.json_schema) ? value.json_schema : value;
    const schema = nested.schema;
    if (!isRecord(schema)) throw invalid('invalid_response_format', 'json_schema requires a schema object.', param);
    const name = typeof nested.name === 'string' && nested.name ? nested.name : 'response';
    return { type: 'json_schema', name, schema, strict: nested.strict === true };
  }
  throw unsupported('unsupported_response_format', `Unsupported ${param} type.`, param);
}

/** Resolve the kind of the tool call a result answers; unknown ids are rejected later by validateConversation. */
export function kindForCall(items: CanonicalItem[], callId: string, fallback: ToolKind): ToolKind {
  for (let index = items.length - 1; index >= 0; index -= 1) {
    const item = items[index];
    if (item.type === 'tool_call' && item.call.id === callId) return item.call.kind;
  }
  return fallback;
}

export function sseData(payload: unknown): string {
  return `data: ${JSON.stringify(payload)}\n\n`;
}

export function sseEvent(event: string, payload: unknown): string {
  return `event: ${event}\ndata: ${JSON.stringify(payload)}\n\n`;
}

/** Parameters that some clients always send and that cannot change generation semantics here. */
export function collectIgnored(body: Json, keys: string[]): string[] {
  return keys.filter((key) => body[key] !== undefined && body[key] !== null);
}
