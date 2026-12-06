import { AgenticError, invalid, unsupported } from '../errors.js';
import type {
  CanonicalItem,
  CanonicalRequest,
  CanonicalResponse,
  CanonicalStreamEvent,
  CanonicalTool,
  ContentPart,
  FinishReason,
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
import { collectIgnored, isRecord, optionalInteger, optionalNumber, parseStop, type Json } from './common.js';

function imageBlock(block: Json, param: string): ContentPart {
  const source = block.source;
  if (!isRecord(source)) throw invalid('invalid_content', 'Image blocks require a source.', param);
  if (source.type === 'base64' && typeof source.media_type === 'string' && typeof source.data === 'string') {
    return { type: 'image', source: { kind: 'base64', mediaType: source.media_type, data: source.data } };
  }
  if (source.type === 'url' && typeof source.url === 'string' && /^https:\/\//i.test(source.url)) {
    return { type: 'image', source: { kind: 'url', url: source.url } };
  }
  throw unsupported('unsupported_content_part', 'Only base64 and https URL image sources are supported.', param);
}

function toolResultContent(content: unknown, param: string): ToolResultContent[] {
  if (content === undefined || content === null) return [];
  if (typeof content === 'string') return [{ type: 'text', text: content }];
  if (!Array.isArray(content)) throw invalid('invalid_content', 'tool_result content must be a string or blocks.', param);
  return content.map((block, index): ToolResultContent => {
    const where = `${param}[${index}]`;
    if (!isRecord(block)) throw invalid('invalid_content', 'Invalid tool_result block.', where);
    if (block.type === 'text' && typeof block.text === 'string') return { type: 'text', text: block.text };
    if (block.type === 'image') {
      const image = imageBlock(block, where);
      if (image.type !== 'image' || image.source.kind !== 'base64') throw unsupported('unsupported_tool_output', 'tool_result images must be base64.', where);
      return { type: 'image', mediaType: image.source.mediaType, data: image.source.data };
    }
    throw unsupported('unsupported_tool_output', `tool_result block "${String(block.type)}" is not supported.`, where);
  });
}

function parseMessages(raw: unknown): CanonicalItem[] {
  if (!Array.isArray(raw) || raw.length === 0) throw invalid('invalid_messages', 'messages must be a non-empty array.', 'messages');
  const items: CanonicalItem[] = [];
  raw.forEach((message, index) => {
    const param = `messages[${index}]`;
    if (!isRecord(message)) throw invalid('invalid_messages', 'Invalid message.', param);
    const role = message.role;
    if (role !== 'user' && role !== 'assistant') throw invalid('invalid_role', 'Anthropic messages use roles user and assistant.', `${param}.role`);
    if (typeof message.content === 'string') {
      items.push({ type: 'message', role, content: message.content ? [{ type: 'text', text: message.content }] : [] });
      return;
    }
    if (!Array.isArray(message.content)) throw invalid('invalid_content', 'content must be a string or blocks.', `${param}.content`);
    let pending: ContentPart[] = [];
    const flush = () => { if (pending.length > 0) { items.push({ type: 'message', role, content: pending }); pending = []; } };
    message.content.forEach((block, blockIndex) => {
      const where = `${param}.content[${blockIndex}]`;
      if (!isRecord(block)) throw invalid('invalid_content', 'Invalid content block.', where);
      switch (block.type) {
        case 'text':
          if (typeof block.text !== 'string') throw invalid('invalid_content', 'Text blocks require text.', where);
          pending.push({ type: 'text', text: block.text });
          return;
        case 'image':
          if (role !== 'user') throw invalid('invalid_content', 'Images are only accepted in user messages.', where);
          pending.push(imageBlock(block, where));
          return;
        case 'tool_use':
          if (role !== 'assistant') throw invalid('invalid_content', 'tool_use blocks belong to assistant messages.', where);
          if (!isRecord(block.input)) throw invalid('invalid_content', 'tool_use.input must be an object.', where);
          flush();
          items.push({ type: 'tool_call', call: { id: assertToolCallId(block.id, `${where}.id`), kind: 'function',
            name: assertToolName(block.name, `${where}.name`), input: JSON.stringify(block.input) } });
          return;
        case 'tool_result':
          if (role !== 'user') throw invalid('invalid_content', 'tool_result blocks belong to user messages.', where);
          flush();
          items.push({ type: 'tool_result', callId: assertToolCallId(block.tool_use_id, `${where}.tool_use_id`), kind: 'function',
            status: block.is_error === true ? 'error' : 'success', content: toolResultContent(block.content, `${where}.content`) });
          return;
        case 'thinking':
        case 'redacted_thinking':
          // Signed Anthropic reasoning is only valid for the Anthropic model that produced it.
          // This gateway never emits such blocks, so a client cannot legitimately send one back.
          throw unsupported('unsupported_content_block', 'thinking blocks can only be returned to the Anthropic model that produced them.', where);
        default:
          throw unsupported('unsupported_content_block', `Content block "${String(block.type)}" is not supported.`, where);
      }
    });
    flush();
  });
  return items;
}

function parseSystem(raw: unknown): CanonicalItem[] {
  if (raw === undefined || raw === null) return [];
  if (typeof raw === 'string') return raw ? [{ type: 'message', role: 'system', content: [{ type: 'text', text: raw }] }] : [];
  if (!Array.isArray(raw)) throw invalid('invalid_system', 'system must be a string or text blocks.', 'system');
  const content = raw.map((block, index): ContentPart => {
    if (!isRecord(block) || block.type !== 'text' || typeof block.text !== 'string') throw invalid('invalid_system', 'system blocks must be text.', `system[${index}]`);
    return { type: 'text', text: block.text };
  });
  return content.length > 0 ? [{ type: 'message', role: 'system', content }] : [];
}

function parseTools(raw: unknown, limits: AgenticLimits): CanonicalTool[] {
  if (raw === undefined || raw === null) return [];
  if (!Array.isArray(raw)) throw invalid('invalid_tools', 'tools must be an array.', 'tools');
  const tools = raw.map((tool, index): CanonicalTool => {
    const param = `tools[${index}]`;
    if (!isRecord(tool)) throw invalid('invalid_tools', 'Invalid tool definition.', param);
    if (tool.type !== undefined && tool.type !== 'custom') {
      throw unsupported('unsupported_builtin_tool', `Anthropic server/versioned tool "${String(tool.type)}" is not available through this gateway.`, param);
    }
    return {
      type: 'function',
      name: assertToolName(tool.name, `${param}.name`),
      ...(typeof tool.description === 'string' ? { description: tool.description } : {}),
      parameters: normalizeParametersSchema(tool.input_schema, `${param}.input_schema`, limits),
      strict: tool.strict === true,
    };
  });
  validateToolSet(tools, limits);
  return tools;
}

function parseToolChoice(raw: unknown): { choice: ToolChoice; parallel: boolean } {
  if (raw === undefined || raw === null) return { choice: { type: 'auto' }, parallel: true };
  if (!isRecord(raw)) throw invalid('invalid_tool_choice', 'tool_choice must be an object.', 'tool_choice');
  const parallel = raw.disable_parallel_tool_use !== true;
  if (raw.type === 'auto') return { choice: { type: 'auto' }, parallel };
  if (raw.type === 'any') return { choice: { type: 'required' }, parallel };
  if (raw.type === 'none') return { choice: { type: 'none' }, parallel };
  if (raw.type === 'tool') return { choice: { type: 'tool', name: assertToolName(raw.name, 'tool_choice.name') }, parallel };
  throw unsupported('unsupported_tool_choice', 'Unsupported tool_choice type.', 'tool_choice');
}

export interface ParsedMessagesRequest { request: CanonicalRequest; ignoredParameters: string[] }

export function parseMessagesRequest(body: unknown, defaultModel: string, limits: AgenticLimits): ParsedMessagesRequest {
  if (!isRecord(body)) throw invalid('invalid_request', 'Request body must be a JSON object.');
  const items = [...parseSystem(body.system), ...parseMessages(body.messages)];
  const tools = parseTools(body.tools, limits);
  const { choice, parallel } = parseToolChoice(body.tool_choice);
  validateToolChoice(choice, tools);
  validateConversation(items, limits);
  const maxTokens = optionalInteger(body.max_tokens, 'max_tokens');
  if (maxTokens === undefined) throw invalid('invalid_parameter', 'max_tokens is required.', 'max_tokens');
  const metadata = isRecord(body.metadata) ? body.metadata : {};
  return {
    request: {
      model: typeof body.model === 'string' && body.model.trim() ? body.model.trim() : defaultModel,
      items,
      tools,
      toolChoice: choice,
      parallelToolCalls: parallel,
      maxOutputTokens: maxTokens,
      temperature: optionalNumber(body.temperature, 'temperature', 0, 1),
      topP: optionalNumber(body.top_p, 'top_p', 0, 1),
      stop: parseStop(body.stop_sequences, 'stop_sequences'),
      stream: body.stream === true,
      ...(typeof metadata.user_id === 'string' && metadata.user_id ? { user: metadata.user_id.slice(0, 256) } : {}),
      surface: 'messages',
    },
    ignoredParameters: collectIgnored(body, ['top_k', 'thinking', 'service_tier', 'container', 'context_management', 'mcp_servers']),
  };
}

function stopReason(reason: FinishReason): string {
  if (reason === 'tool_calls') return 'tool_use';
  if (reason === 'length') return 'max_tokens';
  if (reason === 'content_filter') return 'refusal';
  return 'end_turn';
}

function toolInput(raw: string, name: string): Json {
  let parsed: unknown;
  try { parsed = raw.trim() ? JSON.parse(raw) : {}; } catch { parsed = undefined; }
  if (!isRecord(parsed)) {
    throw new AgenticError('upstream_tool_arguments_invalid', `Tool "${name}" arguments are not a JSON object and cannot be expressed as tool_use input.`, 502);
  }
  return parsed;
}

function usageJson(response: CanonicalResponse): Json {
  return {
    input_tokens: response.usage?.inputTokens ?? 0,
    output_tokens: response.usage?.outputTokens ?? 0,
    ...(response.usage?.cachedInputTokens !== undefined ? { cache_read_input_tokens: response.usage.cachedInputTokens } : {}),
  };
}

export function toAnthropicMessage(response: CanonicalResponse): Json {
  if (response.output.some((item) => item.type === 'tool_call' && item.call.kind === 'custom')) {
    throw new AgenticError('upstream_protocol_error', 'Custom tool calls cannot be expressed on the Messages surface.', 502);
  }
  return {
    id: response.id.replace(/^resp_/, 'msg_'),
    type: 'message',
    role: 'assistant',
    model: response.model,
    content: response.output.flatMap((item): Json[] => {
      if (item.type === 'message') return item.text ? [{ type: 'text', text: item.text }] : [];
      if (item.type === 'tool_call') return [{ type: 'tool_use', id: item.call.id, name: item.call.name, input: toolInput(item.call.input, item.call.name) }];
      return [];
    }),
    stop_reason: stopReason(response.finishReason),
    stop_sequence: null,
    usage: usageJson(response),
  };
}

/** Anthropic SSE: content blocks are numbered by the client-visible block index. */
export class AnthropicStreamEncoder {
  private readonly blocks = new Map<number, number>();
  private nextBlock = 0;

  encode(event: CanonicalStreamEvent): Array<{ event: string; data: Json }> {
    switch (event.type) {
      case 'response.created':
        return [{ event: 'message_start', data: { type: 'message_start', message: {
          id: event.id.replace(/^resp_/, 'msg_'), type: 'message', role: 'assistant', model: event.model, content: [],
          stop_reason: null, stop_sequence: null, usage: { input_tokens: 0, output_tokens: 0 } } } }];
      case 'output_item.added': {
        if (event.item.type === 'opaque') return [];
        const index = this.nextBlock++;
        this.blocks.set(event.outputIndex, index);
        if (event.item.type === 'message') {
          return [{ event: 'content_block_start', data: { type: 'content_block_start', index, content_block: { type: 'text', text: '' } } }];
        }
        if (event.item.kind === 'custom') throw new AgenticError('upstream_protocol_error', 'Custom tool calls cannot be expressed on the Messages surface.', 502);
        return [{ event: 'content_block_start', data: { type: 'content_block_start', index,
          content_block: { type: 'tool_use', id: event.item.id, name: event.item.name, input: {} } } }];
      }
      case 'text.delta':
        return [{ event: 'content_block_delta', data: { type: 'content_block_delta', index: this.blocks.get(event.outputIndex) ?? 0,
          delta: { type: 'text_delta', text: event.delta } } }];
      case 'tool_call.input.delta':
        return [{ event: 'content_block_delta', data: { type: 'content_block_delta', index: this.blocks.get(event.outputIndex) ?? 0,
          delta: { type: 'input_json_delta', partial_json: event.delta } } }];
      case 'tool_call.done':
        toolInput(event.call.input, event.call.name);
        return [];
      case 'output_item.done': {
        const index = this.blocks.get(event.outputIndex);
        if (index === undefined) return [];
        return [{ event: 'content_block_stop', data: { type: 'content_block_stop', index } }];
      }
      case 'response.completed':
        return [
          { event: 'message_delta', data: { type: 'message_delta', delta: { stop_reason: stopReason(event.response.finishReason), stop_sequence: null },
            usage: usageJson(event.response) } },
          { event: 'message_stop', data: { type: 'message_stop' } },
        ];
      case 'response.failed':
        return [{ event: 'error', data: { type: 'error', error: { type: event.error.statusCode >= 500 ? 'api_error' : 'invalid_request_error', message: event.error.message } } }];
      default:
        return [];
    }
  }
}

export function anthropicError(type: string, message: string): Json {
  return { type: 'error', error: { type, message } };
}
