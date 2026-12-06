import type { ModelCapabilities } from '../capabilities.js';
import type { CanonicalRequest, CanonicalStreamEvent, ProviderMetadata } from '../protocol.js';
import type { AgenticLimits } from '../validation.js';

export interface AgenticModel {
  /** Public model id clients send and apps are granted. */
  id: string;
  providerId: string;
  upstreamId: string;
  capabilities: ModelCapabilities;
}

/**
 * Per-app, bounded memory of provider continuation metadata keyed by gateway call id.
 * Lets stateless clients that only echo `{id,name,arguments}` keep providers such as
 * Gemini (thought signatures) consistent across turns. Never shared across apps.
 */
export class ContinuationStore {
  private readonly entries = new Map<string, { metadata: ProviderMetadata; expiresAt: number }>();

  constructor(private readonly ttlMs = 6 * 60 * 60_000, private readonly maxEntries = 50_000, private readonly now: () => number = Date.now) {}

  private key(appId: string, callId: string): string { return `${appId}\u0000${callId}`; }

  remember(appId: string, callId: string, metadata: ProviderMetadata | undefined): void {
    if (!metadata || Object.keys(metadata).length === 0) return;
    const key = this.key(appId, callId);
    this.entries.delete(key);
    this.entries.set(key, { metadata: { ...metadata }, expiresAt: this.now() + this.ttlMs });
    while (this.entries.size > this.maxEntries) {
      const oldest = this.entries.keys().next().value;
      if (oldest === undefined) break;
      this.entries.delete(oldest);
    }
  }

  recall(appId: string, callId: string): ProviderMetadata | undefined {
    const key = this.key(appId, callId);
    const entry = this.entries.get(key);
    if (!entry) return undefined;
    if (entry.expiresAt <= this.now()) { this.entries.delete(key); return undefined; }
    return { ...entry.metadata };
  }

  get size(): number { return this.entries.size; }
}

export interface AgenticCallContext {
  appId: string;
  requestId: string;
  signal: AbortSignal;
  /** Absolute epoch-ms deadline. */
  deadline: number;
  limits: AgenticLimits;
  continuation: ContinuationStore;
  /** Parameters accepted but not enforced, reported back to the client. */
  ignoredParameters: string[];
}

export interface AgenticProvider {
  readonly id: string;
  readonly kind: 'openai-chat' | 'ollama' | 'gemini' | 'codex-bridge';
  readonly label: string;
  enabled(): boolean;
  models(): AgenticModel[];
  /** Yields canonical events; ends with `response.completed` or throws an AgenticError. */
  stream(request: CanonicalRequest, model: AgenticModel, context: AgenticCallContext): AsyncGenerator<CanonicalStreamEvent, void, void>;
  diagnostics(): Record<string, unknown>;
}

/** Combine the client signal with the request deadline. */
export function deadlineSignal(signal: AbortSignal, deadline: number, cap?: number): AbortSignal {
  const remaining = Math.max(1, Math.min(cap ?? Number.MAX_SAFE_INTEGER, deadline - Date.now()));
  return AbortSignal.any([signal, AbortSignal.timeout(remaining)]);
}
