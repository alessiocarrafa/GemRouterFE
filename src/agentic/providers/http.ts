import { AgenticError } from '../errors.js';

/** Yield complete lines from a fetch body without buffering the whole stream. */
export async function* readLines(body: ReadableStream<Uint8Array> | null, maxLineBytes = 4 * 1024 * 1024): AsyncGenerator<string> {
  if (!body) return;
  const decoder = new TextDecoder();
  let buffer = '';
  const reader = body.getReader();
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let newline: number;
      while ((newline = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, newline).replace(/\r$/, '');
        buffer = buffer.slice(newline + 1);
        yield line;
      }
      if (buffer.length > maxLineBytes) throw new AgenticError('upstream_protocol_error', 'Upstream stream line exceeds the size limit.', 502);
    }
    buffer += decoder.decode();
    if (buffer.trim()) yield buffer;
  } finally {
    reader.releaseLock();
    await body.cancel().catch(() => undefined);
  }
}

/** Map an upstream HTTP failure to an explicit gateway error without echoing secrets. */
export async function upstreamHttpError(providerId: string, response: Response): Promise<AgenticError> {
  let detail = '';
  try {
    const text = (await response.text()).slice(0, 2_000);
    const parsed = JSON.parse(text) as { error?: { message?: unknown } | string; message?: unknown };
    const message = typeof parsed.error === 'string' ? parsed.error : parsed.error?.message ?? parsed.message;
    if (typeof message === 'string') detail = message.replace(/(sk|nvapi|AIza)[-_A-Za-z0-9]{8,}/g, '[redacted]').slice(0, 300);
  } catch { /* non-JSON body: keep the status only */ }
  const status = response.status;
  const retryable = status === 429 || status >= 500;
  const code = status === 429 ? 'upstream_rate_limited' : status === 401 || status === 403 ? 'upstream_auth_failed'
    : status === 404 ? 'upstream_model_not_found' : status >= 500 ? 'upstream_unavailable' : 'upstream_rejected_request';
  return new AgenticError(code, `${providerId} returned HTTP ${status}${detail ? `: ${detail}` : ''}.`, status === 429 ? 429 : status >= 500 || status === 401 || status === 403 ? 502 : 400,
    undefined, null, retryable);
}

export function abortError(signal: AbortSignal, deadlineHit: boolean): AgenticError {
  return deadlineHit || signal.reason?.name === 'TimeoutError'
    ? new AgenticError('upstream_timeout', 'The provider did not finish before the request deadline.', 504, 'api_error', null, false)
    : new AgenticError('request_cancelled', 'The request was cancelled.', 499, 'api_error');
}

export class Semaphore {
  private active = 0;
  constructor(private readonly limit: number) {}
  tryAcquire(): (() => void) | null {
    if (this.active >= this.limit) return null;
    this.active += 1;
    let released = false;
    return () => { if (!released) { released = true; this.active -= 1; } };
  }
  get inFlight(): number { return this.active; }
}
