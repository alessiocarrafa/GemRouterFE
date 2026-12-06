import { mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import path from 'node:path';

import { CodexBridge, type BridgeRuntimeHandle } from './codexBridge.js';
import { CODEX_BRIDGE_CAPABILITIES, type AgenticConfig } from './config.js';
import { createAgenticGateway, type AgenticGatewayDeps } from './http.js';
import { createGeminiAgenticProvider } from './providers/gemini.js';
import { createOllamaAgenticProvider } from './providers/ollama.js';
import { createOpenAICompatibleProvider } from './providers/openaiCompatible.js';
import { ContinuationStore, type AgenticModel, type AgenticProvider } from './providers/types.js';
import { AgenticRouter } from './router.js';
import type { LLMClient } from '../llm/types.js';

export interface AgenticRuntimeSettings { enabled: boolean; messagesSurface: boolean; codexBridge: boolean }

/** Admin kill switches persisted next to other router state. They can only narrow the env configuration. */
export class AgenticSettingsStore {
  readonly value: AgenticRuntimeSettings = { enabled: true, messagesSurface: true, codexBridge: true };
  constructor(private readonly file: string) {
    try {
      const raw = JSON.parse(readFileSync(file, 'utf8')) as Partial<AgenticRuntimeSettings>;
      for (const key of ['enabled', 'messagesSurface', 'codexBridge'] as const) if (typeof raw[key] === 'boolean') this.value[key] = raw[key];
    } catch { /* first start: defaults */ }
  }
  update(input: Record<string, unknown>): AgenticRuntimeSettings {
    for (const key of ['enabled', 'messagesSurface', 'codexBridge'] as const) {
      if (input[key] !== undefined && typeof input[key] !== 'boolean') throw new Error(`${key} must be a boolean`);
      if (typeof input[key] === 'boolean') this.value[key] = input[key] as boolean;
    }
    mkdirSync(path.dirname(this.file), { recursive: true });
    const temp = `${this.file}.tmp`;
    writeFileSync(temp, JSON.stringify(this.value), { mode: 0o600 });
    renameSync(temp, this.file);
    return { ...this.value };
  }
}

export interface AgenticBuildInput {
  config: AgenticConfig;
  dataDir: string;
  gemini: { client: Pick<LLMClient, 'chat'>; enabled: () => boolean };
  nvidia: { enabled: boolean; apiKey: string; baseUrl: string; timeoutMs: number; maxConcurrency: number };
  codex: {
    enabled: boolean;
    models: () => string[];
    createRuntime: (appId: string) => BridgeRuntimeHandle;
    reasoningEffort: (appId: string, requested: string | undefined) => string;
  };
  fetchImpl?: typeof fetch;
}

export function buildAgentic(input: AgenticBuildInput) {
  const { config } = input;
  const providers: AgenticProvider[] = [];

  const geminiModels: AgenticModel[] = config.geminiModels.map((model) => ({ id: model.id, providerId: 'gemini-api', upstreamId: model.id, capabilities: model.capabilities }));
  providers.push(createGeminiAgenticProvider({ client: input.gemini.client, models: () => geminiModels, enabled: () => geminiModels.length > 0 && input.gemini.enabled() }));

  if (config.nvidiaModels.length > 0 && input.nvidia.enabled && input.nvidia.apiKey) {
    providers.push(createOpenAICompatibleProvider({
      id: 'nvidia', label: 'NVIDIA NIM (OpenAI-compatible tools)', baseUrl: `${input.nvidia.baseUrl.replace(/\/$/, '')}/v1`, apiKey: input.nvidia.apiKey,
      timeoutMs: input.nvidia.timeoutMs, maxConcurrency: input.nvidia.maxConcurrency, streamUsage: true, developerAsSystem: true,
      models: config.nvidiaModels.map((model) => ({ id: model.id.toLowerCase(), providerId: 'nvidia', upstreamId: model.id, capabilities: model.capabilities })),
    }, input.fetchImpl));
  }

  for (const declared of config.providers) {
    const models = declared.models.map((model) => ({ id: model.id, providerId: declared.id, upstreamId: model.upstreamId, capabilities: model.capabilities }));
    providers.push(declared.kind === 'ollama'
      ? createOllamaAgenticProvider({ id: declared.id, label: declared.label, baseUrl: declared.baseUrl, timeoutMs: declared.timeoutMs,
        maxConcurrency: declared.maxConcurrency, models }, input.fetchImpl)
      : createOpenAICompatibleProvider({ id: declared.id, label: declared.label, baseUrl: declared.baseUrl, apiKey: declared.apiKey,
        timeoutMs: declared.timeoutMs, maxConcurrency: declared.maxConcurrency, streamUsage: declared.streamUsage,
        developerAsSystem: declared.developerAsSystem, models }, input.fetchImpl));
  }

  const settings = new AgenticSettingsStore(path.join(input.dataDir, 'agentic-settings.json'));
  let bridge: CodexBridge | null = null;
  if (config.codexBridge.enabled && input.codex.enabled) {
    bridge = new CodexBridge({
      config: config.codexBridge,
      enabled: () => settings.value.codexBridge,
      models: () => input.codex.models().map((id) => ({ id, providerId: 'codex-bridge', upstreamId: id, capabilities: CODEX_BRIDGE_CAPABILITIES })),
      createRuntime: input.codex.createRuntime,
      reasoningEffort: input.codex.reasoningEffort,
    });
    providers.push(bridge);
  }

  const router = new AgenticRouter(providers, () => config.fallbackModels);
  const continuation = new ContinuationStore();
  return {
    config,
    settings,
    router,
    bridge,
    continuation,
    /** Models only reachable through the agentic gateway (operator-declared OpenAI-compatible/Ollama). */
    agenticOnlyModelIds(): string[] {
      return router.catalog().filter((entry) => entry.provider.kind === 'openai-chat' || entry.provider.kind === 'ollama').map((entry) => entry.model.id);
    },
    createGateway(deps: Omit<AgenticGatewayDeps, 'config' | 'router' | 'bridge' | 'continuation' | 'runtime'>) {
      return createAgenticGateway({ ...deps, config, router, bridge, continuation, runtime: settings.value });
    },
  };
}

export type AgenticRuntime = ReturnType<typeof buildAgentic>;
