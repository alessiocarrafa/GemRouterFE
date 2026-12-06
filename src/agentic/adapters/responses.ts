import { invalid, unsupported } from '../errors.js';
import type {
  CanonicalItem,
  CanonicalRequest,
  CanonicalResponse,
  CanonicalStreamEvent,
  CanonicalTool,
  ContentPart,
  JsonValue,
  OutputItem,
  ToolChoice,
  ToolResultContent,
} from '../protocol.js';
import {
  assertToolCallId,
  assertToolName,
  normalizeParametersSchema,
  validateConversation,
  validateToolChoice,
  validateToolSet,
  type AgenticLimits,
} from '../validation.js';
import { parseCustomTool } from './chat.js';
import {
  collectIgnored,
  imagePartFromUrl,
  isRecord,
  optionalInteger,
  optionalNumber,
  type Json,
} from './common.js';

const BUILTIN_TOOL_TYPES = new Set(['web_search', 'web_search_preview', 'file_search', 'computer_use_preview', 'computer_use',
  'code_interpreter', 'image_generation', 'local_shell', 'shell', 'mcp', 'apply_patch']);

export function isAgenticResponsesBody(body: unknown): boolean {
  if (!isRecord(body)) return false;
  if (Array.isArray(body.tools) && body.tools.length > 0) return true;
  if (body.tool_choice !== undefined && body.tool_choice !== 'none') return true;
  return Array.isArray(body.input) && body.input.some((item) => isRecord(item) && typeof item.type === 'string' && item.type !== 'message');
}

function parseMessageContent(content: unknown, param: string, role: string): ContentPart[] {
  if (typeof content === 'string') return content ? [{ type: 'text', text: content }] : [];
  if (!Array.isArray(content)) throw invalid('invalid_content', 'Message content must be a string or an array.', param);
  return content.flatMap((part, index): ContentPart[] => {
    const where = `${param}[${index}]`;
    if (!isRecord(part)) throw invalid('invalid_content', 'Invalid content part.', where);
    if (part.type === 'input_text' || part.type === 'output_text' || part.type === 'text') {
      if (typeof part.text !== 'string') throw invalid('invalid_content', 'Text parts require text.', where);
      return [{ type: 'text', text: part.text }];
    }
    if (part.type === 'refusal' && role === 'assistant') return typeof part.refusal === 'string' ? [{ type: 'text', text: part.refusal }] : [];
    if (part.type === 'input_image' && role === 'user') {
      if (part.file_id !== undefined) throw unsupported('unsupported_content_part', 'input_image.file_id requires server file storage, which is not supported.', where);
      return [imagePartFromUrl(part.image_url, where, part.detail)];
    }
    throw unsupported('unsupported_content_part', `Content part type "${String(part.type)}" is not supported.`, where);
  });
}

function parseOutputPayload(output: unknown, param: string): ToolResultContent[] {
  if (typeof output === 'string') return [{ type: 'text', text: output }];
  if (Array.isArray(output)) {
    return output.map((part, index): ToolResultContent => {
      const where = `${param}[${index}]`;
      if (!isRecord(part)) throw invalid('invalid_tool_output', 'Invalid tool output part.', where);
      if ((part.type === 'input_text' || part.type === 'output_text') && typeof part.text === 'string') return { type: 'text', text: part.text };
      if (part.type === 'input_image') {
        const image = imagePartFromUrl(part.image_url, where);
        if (image.type !== 'image' || image.source.kind !== 'base64') throw unsupported('unsupported_tool_output', 'Tool output images must be base64 data URLs.', where);
        return { type: 'image', mediaType: image.source.mediaType, data: image.source.data };
      }
      throw unsupported('unsupported_tool_output', `Tool output part "${String(part.type)}" is not supported.`, where);
    });
  }
  throw invalid('invalid_tool_output', 'Tool output must be a string or an array of parts.', param);
}

function parseInput(body: Json): CanonicalItem[] {
  const items: CanonicalItem[] = [];
  if (typeof body.instructions === 'string' && body.instructions.trim()) {
    items.push({ type: 'message', role: 'system', content: [{ type: 'text', text: body.instructions }] });
  }
  const input = body.input;
  if (typeof input === 'string') {
    items.push({ type: 'message', role: 'user', content: [{ type: 'text', text: input }] });
    return items;
  }
  const list = Array.isArray(input) ? input : isRecord(input) ? [input] : [];
  list.forEach((entry, index) => {
    const param = `input[${index}]`;
    if (!isRecord(entry)) throw invalid('invalid_input', 'Invalid input item.', param);
    const type = entry.type ?? 'message';
    switch (type) {
      case 'message': {
        const role = entry.role ?? 'user';
        if (role !== 'system' && role !== 'developer' && role !== 'user' && role !== 'assistant') {
          throw invalid('invalid_role', `Unsupported role "${String(role)}".`, `${param}.role`);
        }
        items.push({ type: 'message', role, content: parseMessageContent(entry.content, `${param}.content`, role) });
        return;
      }
      case 'function_call': {
        if (typeof entry.arguments !== 'string') throw invalid('invalid_input', 'function_call.arguments must be a string.', `${param}.arguments`);
        items.push({ type: 'tool_call', call: { id: assertToolCallId(entry.call_id, `${param}.call_id`), kind: 'function',
          name: assertToolName(entry.name, `${param}.name`), input: entry.arguments,
          ...(typeof entry.namespace === 'string' && entry.namespace ? { namespace: assertToolName(entry.namespace, `${param}.namespace`) } : {}) } });
        return;
      }
      case 'custom_tool_call': {
        if (typeof entry.input !== 'string') throw invalid('invalid_input', 'custom_tool_call.input must be a string.', `${param}.input`);
        items.push({ type: 'tool_call', call: { id: assertToolCallId(entry.call_id, `${param}.call_id`), kind: 'custom',
          name: assertToolName(entry.name, `${param}.name`), input: entry.input } });
        return;
      }
      case 'function_call_output':
      case 'custom_tool_call_output':
        items.push({ type: 'tool_result', callId: assertToolCallId(entry.call_id, `${param}.call_id`),
          kind: type === 'function_call_output' ? 'function' : 'custom', status: 'success',
          content: parseOutputPayload(entry.output, `${param}.output`) });
        return;
      case 'reasoning':
        // Opaque continuation owned by the issuing provider; never exposed or interpreted here.
        items.push({ type: 'opaque', provider: 'openai-responses', payload: entry as JsonValue });
        return;
      case 'item_reference':
        throw unsupported('unsupported_input_item', 'item_reference requires stored responses; send the full item instead.', param);
      default:
        throw unsupported('unsupported_input_item', `Input item type "${String(type)}" is not supported.`, param);
    }
  });
  return items;
}

function parseTools(raw: unknown, limits: AgenticLimits): CanonicalTool[] {
  if (raw === undefined || raw === null) return [];
  if (!Array.isArray(raw)) throw invalid('invalid_tools', 'tools must be an array.', 'tools');
  const tools = raw.flatMap((tool, index): CanonicalTool[] => {
    const param = `tools[${index}]`;
    if (!isRecord(tool)) throw invalid('invalid_tools', 'Invalid tool definition.', param);
    if (tool.type === 'namespace') {
      const namespace = assertToolName(tool.name, `${param}.name`);
      if (!Array.isArray(tool.tools) || tool.tools.length === 0) throw invalid('invalid_tools', 'A namespace needs at least one tool.', `${param}.tools`);
      return tool.tools.map((inner, innerIndex): CanonicalTool => {
        const where = `${param}.tools[${innerIndex}]`;
        if (!isRecord(inner) || inner.type !== 'function') throw unsupported('unsupported_tool_type', 'Namespaces may only contain function tools.', where);
        return {
          type: 'function',
          name: assertToolName(inner.name, `${where}.name`),
          namespace,
          ...(typeof tool.description === 'string' && tool.description ? { namespaceDescription: tool.description } : {}),
          ...(typeof inner.description === 'string' ? { description: inner.description } : {}),
          parameters: normalizeParametersSchema(inner.parameters, `${where}.parameters`, limits),
          strict: inner.strict === true,
        };
      });
    }
    return [parseSingleTool(tool, param, limits)];
  });
  validateToolSet(tools, limits);
  return tools;
}

function parseSingleTool(tool: Json, param: string, limits: AgenticLimits): CanonicalTool {
  {
    if (tool.type === 'function') {
      return {
        type: 'function',
        name: assertToolName(tool.name, `${param}.name`),
        ...(typeof tool.description === 'string' ? { description: tool.description } : {}),
        parameters: normalizeParametersSchema(tool.parameters, `${param}.parameters`, limits),
        strict: tool.strict === true,
      };
    }
    if (tool.type === 'custom') return parseCustomTool(tool, param);
    if (typeof tool.type === 'string' && BUILTIN_TOOL_TYPES.has(tool.type)) {
      throw unsupported('unsupported_builtin_tool', `Hosted/built-in tool "${tool.type}" is not available through this gateway; declare it as a function tool executed by the client.`, param);
    }
    throw unsupported('unsupported_tool_type', `Tool type "${String(tool.type)}" is not supported.`, param);
  }
}

function parseToolChoice(raw: unknown): ToolChoice {
  if (raw === undefined || raw === null || raw === 'auto') return { type: 'auto' };
  if (raw === 'none') return { type: 'none' };
  if (raw === 'required') return { type: 'required' };
  if (isRecord(raw) && (raw.type === 'function' || raw.type === 'custom')) return { type: 'tool', name: assertToolName(raw.name, 'tool_choice.name') };
  throw unsupported('unsupported_tool_choice', 'tool_choice must be auto, none, required or a named function/custom tool.', 'tool_choice');
}

export interface ParsedResponsesRequest { request: CanonicalRequest; ignoredParameters: string[]; echo: Json }

export function parseResponsesRequest(body: unknown, defaultModel: string, limits: AgenticLimits): ParsedResponsesRequest {
  if (!isRecord(body)) throw invalid('invalid_request', 'Request body must be a JSON object.');
  if (body.background === true) throw unsupported('unsupported_parameter', 'background responses are not supported.', 'background');
  if (body.conversation !== undefined && body.conversation !== null) throw unsupported('unsupported_parameter', 'Server-side conversations are not supported; send the full input.', 'conversation');
  const items = parseInput(body);
  const tools = parseTools(body.tools, limits);
  const toolChoice = parseToolChoice(body.tool_choice);
  validateToolChoice(toolChoice, tools);
  if (body.previous_response_id === undefined) validateConversation(items, limits);
  const text = isRecord(body.text) ? body.text : {};
  const format = isRecord(text.format) ? text.format : undefined;
  let responseFormat: CanonicalRequest['responseFormat'];
  if (format?.type === 'json_schema') {
    if (!isRecord(format.schema)) throw invalid('invalid_response_format', 'text.format.schema must be an object.', 'text.format');
    responseFormat = { type: 'json_schema', name: typeof format.name === 'string' ? format.name : 'response', schema: format.schema, strict: format.strict === true };
  } else if (format?.type === 'json_object') responseFormat = { type: 'json_object' };
  else if (format && format.type !== 'text') throw unsupported('unsupported_response_format', 'Unsupported text.format type.', 'text.format');
  const reasoning = isRecord(body.reasoning) ? body.reasoning : {};
  const model = typeof body.model === 'string' && body.model.trim() ? body.model.trim() : defaultModel;
  if (body.previous_response_id !== undefined && typeof body.previous_response_id !== 'string') {
    throw invalid('invalid_parameter', 'previous_response_id must be a string.', 'previous_response_id');
  }
  return {
    request: {
      model,
      items,
      tools,
      toolChoice,
      parallelToolCalls: body.parallel_tool_calls !== false,
      maxOutputTokens: optionalInteger(body.max_output_tokens, 'max_output_tokens'),
      temperature: optionalNumber(body.temperature, 'temperature', 0, 2),
      topP: optionalNumber(body.top_p, 'top_p', 0, 1),
      ...(responseFormat ? { responseFormat } : {}),
      ...(typeof reasoning.effort === 'string' ? { reasoningEffort: reasoning.effort } : {}),
      stream: body.stream === true,
      ...(typeof body.user === 'string' && body.user.trim() ? { user: body.user.trim().slice(0, 256) } : {}),
      surface: 'responses',
      ...(typeof body.previous_response_id === 'string' ? { previousResponseId: body.previous_response_id } : {}),
    },
    ignoredParameters: collectIgnored(body, ['store', 'include', 'prompt_cache_key', 'service_tier', 'metadata', 'truncation', 'safety_identifier', 'client_metadata']),
    echo: {
      tools: Array.isArray(body.tools) ? body.tools : [],
      tool_choice: body.tool_choice ?? 'auto',
      parallel_tool_calls: body.parallel_tool_calls !== false,
      instructions: typeof body.instructions === 'string' ? body.instructions : null,
      ...(body.previous_response_id !== undefined ? { previous_response_id: body.previous_response_id } : { previous_response_id: null }),
    },
  };
}

function itemIdFor(item: OutputItem): string {
  if (item.type !== 'tool_call') return item.id;
  const suffix = item.call.id.replace(/^call_/, '');
  return item.call.kind === 'custom' ? `ctc_${suffix}` : `fc_${suffix}`;
}

export function responsesOutputItem(item: OutputItem, status: 'in_progress' | 'completed' = 'completed'): Json {
  if (item.type === 'message') {
    return { id: item.id, type: 'message', status, role: 'assistant',
      content: status === 'completed' ? [{ type: 'output_text', text: item.text, annotations: [], logprobs: [] }] : [] };
  }
  if (item.type === 'opaque') return item.payload as Json;
  const call = item.call;
  return call.kind === 'custom'
    ? { id: itemIdFor(item), type: 'custom_tool_call', status, call_id: call.id, name: call.name, input: status === 'completed' ? call.input : '' }
    : { id: itemIdFor(item), type: 'function_call', status, call_id: call.id, name: call.name, ...(call.namespace ? { namespace: call.namespace } : {}),
      arguments: status === 'completed' ? call.input : '' };
}

function usageJson(response: CanonicalResponse): Json | null {
  const usage = response.usage;
  if (!usage) return null;
  return {
    input_tokens: usage.inputTokens,
    input_tokens_details: { cached_tokens: usage.cachedInputTokens ?? 0 },
    output_tokens: usage.outputTokens,
    output_tokens_details: { reasoning_tokens: usage.reasoningTokens ?? 0 },
    total_tokens: usage.totalTokens,
  };
}

function envelope(base: { id: string; model: string; createdAt: number }, echo: Json, extra: Json): Json {
  return {
    id: base.id, object: 'response', created_at: base.createdAt, model: base.model,
    error: null, incomplete_details: null, output: [], usage: null, ...echo, ...extra,
  };
}

export function toResponsesObject(response: CanonicalResponse, echo: Json): Json {
  return envelope(response, echo, {
    status: response.status,
    incomplete_details: response.status === 'incomplete'
      ? { reason: response.finishReason === 'content_filter' ? 'content_filter' : 'max_output_tokens' } : null,
    output: response.output.map((item) => responsesOutputItem(item)),
    usage: usageJson(response),
  });
}

/** Maps canonical events onto the Responses streaming event sequence. */
export class ResponsesStreamEncoder {
  private sequence = 0;
  private base = { id: '', model: '', createdAt: 0 };
  private readonly items = new Map<number, OutputItem | { type: 'pending_call'; id: string; callId: string; kind: string; name: string }>();

  constructor(private readonly echo: Json) {}

  private event(type: string, payload: Json): { event: string; data: Json } {
    return { event: type, data: { type, sequence_number: this.sequence++, ...payload } };
  }

  encode(event: CanonicalStreamEvent): Array<{ event: string; data: Json }> {
    switch (event.type) {
      case 'response.created': {
        this.base = { id: event.id, model: event.model, createdAt: event.createdAt };
        const response = envelope(this.base, this.echo, { status: 'in_progress' });
        return [this.event('response.created', { response }), this.event('response.in_progress', { response })];
      }
      case 'output_item.added': {
        if (event.item.type === 'opaque') return [];
        if (event.item.type === 'message') {
          const item: OutputItem = { type: 'message', id: event.item.id, text: '' };
          this.items.set(event.outputIndex, item);
          return [
            this.event('response.output_item.added', { output_index: event.outputIndex, item: responsesOutputItem(item, 'in_progress') }),
            this.event('response.content_part.added', { item_id: item.id, output_index: event.outputIndex, content_index: 0,
              part: { type: 'output_text', text: '', annotations: [], logprobs: [] } }),
          ];
        }
        const call = { id: event.item.id, kind: event.item.kind, name: event.item.name, input: '', ...(event.item.namespace ? { namespace: event.item.namespace } : {}) };
        const item: OutputItem = { type: 'tool_call', id: call.id, call };
        this.items.set(event.outputIndex, item);
        return [this.event('response.output_item.added', { output_index: event.outputIndex, item: responsesOutputItem(item, 'in_progress') })];
      }
      case 'text.delta': {
        const item = this.items.get(event.outputIndex);
        return [this.event('response.output_text.delta', { item_id: item && 'id' in item ? item.id : '', output_index: event.outputIndex, content_index: 0, delta: event.delta, logprobs: [] })];
      }
      case 'text.done': {
        const item = this.items.get(event.outputIndex);
        const itemId = item && 'id' in item ? item.id : '';
        return [
          this.event('response.output_text.done', { item_id: itemId, output_index: event.outputIndex, content_index: 0, text: event.text, logprobs: [] }),
          this.event('response.content_part.done', { item_id: itemId, output_index: event.outputIndex, content_index: 0,
            part: { type: 'output_text', text: event.text, annotations: [], logprobs: [] } }),
        ];
      }
      case 'tool_call.input.delta': {
        const item = this.items.get(event.outputIndex) as OutputItem | undefined;
        if (!item || item.type !== 'tool_call') return [];
        const itemId = itemIdFor(item);
        return [item.call.kind === 'custom'
          ? this.event('response.custom_tool_call_input.delta', { item_id: itemId, output_index: event.outputIndex, delta: event.delta })
          : this.event('response.function_call_arguments.delta', { item_id: itemId, output_index: event.outputIndex, delta: event.delta })];
      }
      case 'tool_call.done': {
        const item: OutputItem = { type: 'tool_call', id: event.call.id, call: event.call };
        this.items.set(event.outputIndex, item);
        const itemId = itemIdFor(item);
        return [event.call.kind === 'custom'
          ? this.event('response.custom_tool_call_input.done', { item_id: itemId, output_index: event.outputIndex, input: event.call.input })
          : this.event('response.function_call_arguments.done', { item_id: itemId, output_index: event.outputIndex, name: event.call.name, arguments: event.call.input })];
      }
      case 'output_item.done':
        this.items.set(event.outputIndex, event.item);
        return [this.event('response.output_item.done', { output_index: event.outputIndex, item: responsesOutputItem(event.item) })];
      case 'response.completed': {
        const response = toResponsesObject(event.response, this.echo);
        return [this.event(event.response.status === 'incomplete' ? 'response.incomplete' : 'response.completed', { response })];
      }
      case 'response.failed':
        return [this.event('response.failed', { response: envelope(this.base, this.echo, {
          status: 'failed', error: { code: event.error.code, message: event.error.message } }) })];
      default:
        return [];
    }
  }
}
