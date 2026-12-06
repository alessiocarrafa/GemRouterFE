import { advisoryGaps, deriveRequirements, missingRequirements, type Requirement } from './capabilities.js';
import { AgenticError } from './errors.js';
import type { AppAgenticPolicy } from './policy.js';
import type { CanonicalRequest, CanonicalStreamEvent } from './protocol.js';
import type { AgenticCallContext, AgenticModel, AgenticProvider } from './providers/types.js';

export interface RoutePlanEntry { model: AgenticModel; provider: AgenticProvider }

export interface RouteAttempt { model: string; provider: string; code: string }

export interface AgenticRouterStats {
  requests: number;
  completed: number;
  failed: number;
  cancelled: number;
  fallbacks: number;
  toolCallsReturned: number;
  noEligibleProvider: number;
  byProvider: Record<string, { completed: number; failed: number }>;
  recentErrors: Array<{ at: string; code: string; provider: string | null }>;
}

/**
 * Capability-aware selection for requests with tool traffic. Never downgrades to a
 * text-only backend, never hedges (duplicate tool calls would be ambiguous), and only
 * falls back before any output reached the client, between models with equal
 * requirement coverage, for conversations that carry no provider-bound tool history.
 */
export class AgenticRouter {
  readonly stats: AgenticRouterStats = { requests: 0, completed: 0, failed: 0, cancelled: 0, fallbacks: 0, toolCallsReturned: 0,
    noEligibleProvider: 0, byProvider: {}, recentErrors: [] };

  constructor(private readonly providers: AgenticProvider[], private readonly fallbackModels: () => string[]) {}

  catalog(): Array<RoutePlanEntry> {
    return this.providers.filter((provider) => provider.enabled()).flatMap((provider) => provider.models().map((model) => ({ model, provider })));
  }

  providerList(): AgenticProvider[] { return [...this.providers]; }

  find(modelId: string): RoutePlanEntry | null {
    const wanted = modelId.trim().toLowerCase();
    return this.catalog().find((entry) => entry.model.id.toLowerCase() === wanted) ?? null;
  }

  plan(request: CanonicalRequest, policy: AppAgenticPolicy, isModelAllowed: (modelId: string) => boolean): { plan: RoutePlanEntry[]; requirements: Requirement[] } {
    const requirements = deriveRequirements(request);
    const requested = this.find(request.model);
    if (!requested) {
      throw new AgenticError('model_not_agentic', `Model "${request.model}" has no tool-capable adapter on this gateway. Tool calls are never downgraded to text-only providers.`, 404, 'not_found_error', 'model');
    }
    const eligible = (entry: RoutePlanEntry): string | null => {
      if (!isModelAllowed(entry.model.id)) return 'model_not_allowed';
      if (entry.provider.kind === 'codex-bridge' ? !policy.codexBridge : !policy.providers.includes(entry.provider.id)) return 'provider_not_allowed';
      const missing = missingRequirements(entry.model.capabilities, requirements);
      return missing.length > 0 ? `missing:${missing.join(',')}` : null;
    };
    const reason = eligible(requested);
    if (reason === 'model_not_allowed') throw new AgenticError('model_not_allowed', `Model "${requested.model.id}" is not enabled for this app.`, 403, 'permission_error', 'model');
    if (reason === 'provider_not_allowed') {
      throw new AgenticError('provider_not_allowed', `This app is not authorized to use agentic provider "${requested.provider.id}".`, 403, 'permission_error', 'model');
    }
    if (reason) {
      this.stats.noEligibleProvider += 1;
      throw new AgenticError('capability_unsupported', `Model "${requested.model.id}" does not support: ${reason.slice(8).split(',').join(', ')}.`, 400, 'invalid_request_error', 'model');
    }
    const plan = [requested];
    const hasToolHistory = request.items.some((item) => item.type === 'tool_call' || item.type === 'opaque');
    const stateful = requested.provider.kind === 'codex-bridge';
    if (!hasToolHistory && !stateful) {
      for (const id of this.fallbackModels()) {
        const candidate = this.find(id);
        if (!candidate || plan.some((entry) => entry.model.id === candidate.model.id) || candidate.provider.kind === 'codex-bridge') continue;
        if (eligible(candidate) === null) plan.push(candidate);
      }
    }
    return { plan, requirements };
  }

  private recordError(code: string, provider: string | null): void {
    this.stats.recentErrors.unshift({ at: new Date().toISOString(), code, provider });
    this.stats.recentErrors.length = Math.min(this.stats.recentErrors.length, 50);
  }

  /**
   * Execute the plan. `response.created` is held back until the first real output so a
   * transient failure before any output can move to the next eligible candidate unseen.
   */
  async *execute(request: CanonicalRequest, plan: RoutePlanEntry[], context: Omit<AgenticCallContext, 'ignoredParameters'>, ignored: string[],
    onAttemptFailed?: (attempt: RouteAttempt) => void): AsyncGenerator<CanonicalStreamEvent & { servedBy?: RoutePlanEntry; fallbackFrom?: string }, void, void> {
    this.stats.requests += 1;
    let lastError: unknown = null;
    for (const [index, entry] of plan.entries()) {
      const bucket = this.stats.byProvider[entry.provider.id] ??= { completed: 0, failed: 0 };
      const ignoredParameters = [...new Set([...ignored, ...advisoryGaps(entry.model.capabilities, request)])];
      let held: CanonicalStreamEvent | null = null;
      let emitted = false;
      try {
        for await (const event of entry.provider.stream(request, entry.model, { ...context, ignoredParameters })) {
          if (event.type === 'response.created' && !emitted) { held = event; continue; }
          if (!emitted) {
            emitted = true;
            if (held) yield { ...held, servedBy: entry, ...(index > 0 ? { fallbackFrom: plan[0].model.id } : {}) };
          }
          if (event.type === 'response.completed') {
            this.stats.completed += 1;
            bucket.completed += 1;
            this.stats.toolCallsReturned += event.response.output.filter((item) => item.type === 'tool_call').length;
          }
          yield event;
        }
        return;
      } catch (error) {
        const agentic = error instanceof AgenticError ? error : new AgenticError('upstream_unavailable', 'The provider failed.', 502, 'api_error', null, false);
        bucket.failed += 1;
        this.recordError(agentic.code, entry.provider.id);
        onAttemptFailed?.({ model: entry.model.id, provider: entry.provider.id, code: agentic.code });
        lastError = agentic;
        if (agentic.code === 'request_cancelled') { this.stats.cancelled += 1; throw agentic; }
        if (emitted || !agentic.retryable || context.signal.aborted || index === plan.length - 1) { this.stats.failed += 1; throw agentic; }
        this.stats.fallbacks += 1;
      }
    }
    this.stats.failed += 1;
    throw lastError ?? new AgenticError('no_eligible_provider', 'No eligible provider could serve this request.', 503, 'api_error');
  }
}
