import { invalid, unsupported } from '../errors.js';
import type {
  CanonicalItem,
  CanonicalRequest,
  CanonicalResponse,
  CanonicalStreamEvent,
  CanonicalTool,
  ContentPart,
  ToolChoice,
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
import {
  collectIgnored,
  imagePartFromUrl,
  isRecord,
  kindForCall,
  optionalInteger,
  optionalNumber,
  parseResponseFormat,
  parseStop,
  type Json,
} from './common.js';

/** True when a Chat Completions body needs the agentic path (tools or tool history). */
export function isAgenticChatBody(body: unknown): boolean {
  if (!isRecord(body)) return false;
  if (Array.isArray(body.tools) && body.tools.length > 0) return true;
  if (body.tool_choice !== undefined && body.tool_choice !== 'none') return true;
  if (body.functions !== undefined || body.function_call !== undefined) return true;
  return Array.isArray(body.messages) && body.messages.some((message) => isRecord(message)
    && (message.role === 'tool' || message.role === 'function'
      || (Array.isArray(message.tool_calls) && message.tool_calls.length > 0) || message.function_call !== undefined));
}

function parseContent(content: unknown, param: string, allowImages: boolean): ContentPart[] {
  if (content === null || content === undefined) return [];
  if (typeof content === 'string') return content ? [{ type: 'text', text: content }] : [];
  if (!Array.isArray(content)) throw invalid('invalid_content', 'Message content must be a string or an array of parts.', param);
  return content.map((part, index): ContentPart => {
    const where = `${param}[${index}]`;
    if (typeof part === 'string') return { type: 'text', text: part };
    if (!isRecord(part)) throw invalid('invalid_content', 'Invalid content part.', where);
    if (part.type === 'text') {
      if (typeof part.text !== 'string') throw invalid('invalid_content', 'Text parts require text.', where);
      return { type: 'text', text: part.text };
    }
    if (part.type === 'image_url' && allowImages) {
      const image = isRecord(part.image_url) ? part.image_url : { url: part.image_url };
      return imagePartFromUrl(image.url, where, image.detail);
    }
    throw unsupported('unsupported_content_part', `Content part type "${String(part.type)}" is not supported here.`, where);
  });
}

function parseTools(raw: unknown, limits: AgenticLimits): CanonicalTool[] {
  if (raw === undefined || raw === null) return [];
  if (!Array.isArray(raw)) throw invalid('invalid_tools', 'tools must be an array.', 'tools');
  const tools = raw.map((tool, index): CanonicalTool => {
    const param = `tools[${index}]`;
    if (!isRecord(tool)) throw invalid('invalid_tools', 'Invalid tool definition.', param);
    if (tool.type === 'function') {
      const fn = tool.function;
      if (!isRecord(fn)) throw invalid('invalid_tools', 'Function tools require a function object.', param);
      return {
        type: 'function',
        name: assertToolName(fn.name, `${param}.function.name`),
        ...(typeof fn.description === 'string' ? { description: fn.description } : {}),
        parameters: normalizeParametersSchema(fn.parameters, `${param}.function.parameters`, limits),
        strict: fn.strict === true,
      };
    }
    if (tool.type === 'custom') {
      const custom = tool.custom;
      if (!isRecord(custom)) throw invalid('invalid_tools', 'Custom tools require a custom object.', param);
      return parseCustomTool(custom, `${param}.custom`);
    }
    throw unsupported('unsupported_tool_type', `Tool type "${String(tool.type)}" is not supported.`, param);
  });
  validateToolSet(tools, limits);
  return tools;
}

export function parseCustomTool(custom: Json, param: string): CanonicalTool {
  const format = custom.format;
  let parsedFormat: Extract<CanonicalTool, { type: 'custom' }>['format'];
  if (format !== undefined && format !== null) {
    if (!isRecord(format)) throw invalid('invalid_tools', 'Custom tool format must be an object.', `${param}.format`);
    if (format.type === 'text') parsedFormat = { type: 'text' };
    else if (format.type === 'grammar') {
      const grammar = isRecord(format.grammar) ? format.grammar : format;
      const syntax = grammar.syntax;
      if ((syntax !== 'lark' && syntax !== 'regex') || typeof grammar.definition !== 'string' || grammar.definition.length > 65_536) {
        throw invalid('invalid_tools', 'Grammar formats need syntax lark|regex and a definition.', `${param}.format`);
      }
      parsedFormat = { type: 'grammar', syntax, definition: grammar.definition };
    } else throw unsupported('unsupported_tool_format', 'Unsupported custom tool format.', `${param}.format`);
  }
  return {
    type: 'custom',
    name: assertToolName(custom.name, `${param}.name`),
    ...(typeof custom.description === 'string' ? { description: custom.description } : {}),
    ...(parsedFormat ? { format: parsedFormat } : {}),
  };
}

function parseToolChoice(raw: unknown): ToolChoice {
  if (raw === undefined || raw === null || raw === 'auto') return { type: 'auto' };
  if (raw === 'none') return { type: 'none' };
  if (raw === 'required') return { type: 'required' };
  if (isRecord(raw)) {
    if (raw.type === 'function' && isRecord(raw.function)) return { type: 'tool', name: assertToolName(raw.function.name, 'tool_choice.function.name') };
    if (raw.type === 'custom' && isRecord(raw.custom)) return { type: 'tool', name: assertToolName(raw.custom.name, 'tool_choice.custom.name') };
  }
  throw unsupported('unsupported_tool_choice', 'tool_choice must be auto, none, required or a named function/custom tool.', 'tool_choice');
}

export interface ParsedChatRequest { request: CanonicalRequest; includeUsageChunk: boolean; ignoredParameters: string[] }

export function parseChatRequest(body: unknown, defaultModel: string, limits: AgenticLimits): ParsedChatRequest {
  if (!isRecord(body)) throw invalid('invalid_request', 'Request body must be a JSON object.');
  if (body.functions !== undefined || body.function_call !== undefined) {
    throw unsupported('legacy_functions_unsupported', 'Legacy functions/function_call are not supported; use tools/tool_choice.', 'functions');
  }
  if (body.n !== undefined && body.n !== null && body.n !== 1) throw unsupported('unsupported_parameter', 'Only n=1 is supported.', 'n');
  if (body.logprobs === true) throw unsupported('unsupported_parameter', 'logprobs is not supported.', 'logprobs');
  if (body.audio !== undefined && body.audio !== null) throw unsupported('unsupported_parameter', 'Audio output is not supported.', 'audio');
  if (!Array.isArray(body.messages) || body.messages.length === 0) throw invalid('invalid_messages', 'messages must be a non-empty array.', 'messages');

  const items: CanonicalItem[] = [];
  body.messages.forEach((message, index) => {
    const param = `messages[${index}]`;
    if (!isRecord(message)) throw invalid('invalid_messages', 'Invalid message.', param);
    const role = message.role;
    if (role === 'system' || role === 'developer' || role === 'user') {
      items.push({ type: 'message', role, content: parseContent(message.content, `${param}.content`, role === 'user') });
      return;
    }
    if (role === 'assistant') {
      if (message.function_call !== undefined && message.function_call !== null) {
        throw unsupported('legacy_functions_unsupported', 'Legacy assistant function_call is not supported.', `${param}.function_call`);
      }
      const content = parseContent(message.content, `${param}.content`, false);
      if (content.length > 0) items.push({ type: 'message', role: 'assistant', content });
      const calls = message.tool_calls;
      if (calls !== undefined && calls !== null) {
        if (!Array.isArray(calls)) throw invalid('invalid_messages', 'tool_calls must be an array.', `${param}.tool_calls`);
        calls.forEach((call, callIndex) => {
          const callParam = `${param}.tool_calls[${callIndex}]`;
          if (!isRecord(call)) throw invalid('invalid_messages', 'Invalid tool call.', callParam);
          const id = assertToolCallId(call.id, `${callParam}.id`);
          if (call.type === 'function' || (call.type === undefined && isRecord(call.function))) {
            const fn = isRecord(call.function) ? call.function : {};
            const args = fn.arguments;
            if (args !== undefined && typeof args !== 'string') throw invalid('invalid_messages', 'function.arguments must be a string.', `${callParam}.function.arguments`);
            items.push({ type: 'tool_call', call: { id, kind: 'function', name: assertToolName(fn.name, `${callParam}.function.name`), input: (args as string | undefined) ?? '' } });
          } else if (call.type === 'custom' && isRecord(call.custom)) {
            const input = call.custom.input;
            if (typeof input !== 'string') throw invalid('invalid_messages', 'custom.input must be a string.', `${callParam}.custom.input`);
            items.push({ type: 'tool_call', call: { id, kind: 'custom', name: assertToolName(call.custom.name, `${callParam}.custom.name`), input } });
          } else throw unsupported('unsupported_tool_type', 'Unsupported tool call type.', callParam);
        });
      }
      if (content.length === 0 && (!Array.isArray(calls) || calls.length === 0)) {
        // An empty assistant turn carries no information; keep it to preserve turn order.
        items.push({ type: 'message', role: 'assistant', content: [] });
      }
      return;
    }
    if (role === 'tool') {
      const callId = assertToolCallId(message.tool_call_id, `${param}.tool_call_id`);
      const content = parseContent(message.content, `${param}.content`, false);
      items.push({ type: 'tool_result', callId, kind: kindForCall(items, callId, 'function'), status: 'success',
        content: content.map((part) => part.type === 'text' ? part : { type: 'text', text: '' }) });
      return;
    }
    if (role === 'function') throw unsupported('legacy_functions_unsupported', 'role "function" is not supported; use role "tool".', `${param}.role`);
    throw invalid('invalid_role', `Unsupported message role "${String(role)}".`, `${param}.role`);
  });

  const tools = parseTools(body.tools, limits);
  const toolChoice = parseToolChoice(body.tool_choice);
  validateToolChoice(toolChoice, tools);
  validateConversation(items, limits);
  if (body.parallel_tool_calls !== undefined && typeof body.parallel_tool_calls !== 'boolean') {
    throw invalid('invalid_parameter', 'parallel_tool_calls must be a boolean.', 'parallel_tool_calls');
  }
  const reasoning = isRecord(body.reasoning) ? body.reasoning.effort : undefined;
  const effort = body.reasoning_effort ?? reasoning;
  if (effort !== undefined && typeof effort !== 'string') throw invalid('invalid_parameter', 'reasoning_effort must be a string.', 'reasoning_effort');
  const model = typeof body.model === 'string' && body.model.trim() ? body.model.trim() : defaultModel;
  const streamOptions = isRecord(body.stream_options) ? body.stream_options : {};
  return {
    request: {
      model,
      items,
      tools,
      toolChoice,
      parallelToolCalls: body.parallel_tool_calls !== false,
      maxOutputTokens: optionalInteger(body.max_completion_tokens ?? body.max_tokens, 'max_completion_tokens'),
      temperature: optionalNumber(body.temperature, 'temperature', 0, 2),
      topP: optionalNumber(body.top_p, 'top_p', 0, 1),
      stop: parseStop(body.stop),
      responseFormat: parseResponseFormat(body.response_format, 'response_format'),
      ...(typeof effort === 'string' ? { reasoningEffort: effort } : {}),
      stream: body.stream === true,
      ...(typeof body.user === 'string' && body.user.trim() ? { user: body.user.trim().slice(0, 256) } : {}),
      surface: 'chat',
    },
    includeUsageChunk: streamOptions.include_usage === true,
    ignoredParameters: collectIgnored(body, ['seed', 'frequency_penalty', 'presence_penalty', 'logit_bias', 'metadata', 'store', 'service_tier', 'prompt_cache_key', 'verbosity']),
  };
}

function usageJson(response: CanonicalResponse): Json | undefined {
  const usage = response.usage;
  if (!usage) return undefined;
  return {
    prompt_tokens: usage.inputTokens,
    completion_tokens: usage.outputTokens,
    total_tokens: usage.totalTokens,
    ...(usage.cachedInputTokens !== undefined ? { prompt_tokens_details: { cached_tokens: usage.cachedInputTokens } } : {}),
    ...(usage.reasoningTokens !== undefined ? { completion_tokens_details: { reasoning_tokens: usage.reasoningTokens } } : {}),
  };
}

function wireToolCall(call: { id: string; kind: string; name: string; input: string }): Json {
  return call.kind === 'custom'
    ? { id: call.id, type: 'custom', custom: { name: call.name, input: call.input } }
    : { id: call.id, type: 'function', function: { name: call.name, arguments: call.input } };
}

export function toChatCompletion(response: CanonicalResponse): Json {
  const text = response.output.filter((item) => item.type === 'message').map((item) => (item as { text: string }).text).join('');
  const calls = response.output.flatMap((item) => item.type === 'tool_call' ? [wireToolCall(item.call)] : []);
  return {
    id: response.id.replace(/^resp_/, 'chatcmpl_'),
    object: 'chat.completion',
    created: response.createdAt,
    model: response.model,
    choices: [{
      index: 0,
      message: { role: 'assistant', content: text.length > 0 ? text : null, refusal: null, ...(calls.length > 0 ? { tool_calls: calls } : {}) },
      logprobs: null,
      finish_reason: response.finishReason,
    }],
    ...(usageJson(response) ? { usage: usageJson(response) } : {}),
  };
}

/** Maps canonical events onto Chat Completions SSE chunks. */
export class ChatStreamEncoder {
  private id = '';
  private model = '';
  private created = 0;
  private readonly toolIndex = new Map<number, { index: number; kind: string }>();

  constructor(private readonly includeUsageChunk: boolean) {}

  private chunk(delta: Json, finishReason: string | null = null): Json {
    return { id: this.id, object: 'chat.completion.chunk', created: this.created, model: this.model,
      choices: [{ index: 0, delta, logprobs: null, finish_reason: finishReason }] };
  }

  encode(event: CanonicalStreamEvent): Json[] {
    switch (event.type) {
      case 'response.created':
        this.id = event.id.replace(/^resp_/, 'chatcmpl_');
        this.model = event.model;
        this.created = event.createdAt;
        return [this.chunk({ role: 'assistant', content: null })];
      case 'text.delta':
        return [this.chunk({ content: event.delta })];
      case 'output_item.added': {
        if (event.item.type !== 'tool_call') return [];
        const index = this.toolIndex.size;
        this.toolIndex.set(event.outputIndex, { index, kind: event.item.kind });
        return [this.chunk({ tool_calls: [event.item.kind === 'custom'
          ? { index, id: event.item.id, type: 'custom', custom: { name: event.item.name, input: '' } }
          : { index, id: event.item.id, type: 'function', function: { name: event.item.name, arguments: '' } }] })];
      }
      case 'tool_call.input.delta': {
        const entry = this.toolIndex.get(event.outputIndex) ?? { index: 0, kind: 'function' };
        return [this.chunk({ tool_calls: [entry.kind === 'custom'
          ? { index: entry.index, custom: { input: event.delta } }
          : { index: entry.index, function: { arguments: event.delta } }] })];
      }
      case 'response.completed': {
        const out = [this.chunk({}, event.response.finishReason)];
        if (this.includeUsageChunk) {
          out.push({ id: this.id, object: 'chat.completion.chunk', created: this.created, model: this.model, choices: [], usage: usageJson(event.response) ?? null });
        }
        return out;
      }
      default:
        return [];
    }
  }
}
