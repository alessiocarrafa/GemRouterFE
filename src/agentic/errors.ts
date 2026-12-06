export type AgenticErrorType =
  | 'invalid_request_error'
  | 'authentication_error'
  | 'permission_error'
  | 'not_found_error'
  | 'conflict_error'
  | 'rate_limit_error'
  | 'api_error';

/**
 * Explicit, client-visible agentic failure. The gateway never approximates an
 * unsupported feature: it raises one of these with a stable `code` instead.
 */
export class AgenticError extends Error {
  constructor(
    public readonly code: string,
    message: string,
    public readonly statusCode = 400,
    public readonly type: AgenticErrorType = statusCode === 403 ? 'permission_error'
      : statusCode === 404 ? 'not_found_error'
        : statusCode === 409 ? 'conflict_error'
          : statusCode === 429 ? 'rate_limit_error'
            : statusCode >= 500 ? 'api_error' : 'invalid_request_error',
    public readonly param: string | null = null,
    /** True when another eligible provider may be attempted (no output was produced). */
    public readonly retryable = false,
  ) {
    super(message);
    this.name = 'AgenticError';
  }
}

export const invalid = (code: string, message: string, param: string | null = null): AgenticError =>
  new AgenticError(code, message, 400, 'invalid_request_error', param);

export const unsupported = (code: string, message: string, param: string | null = null): AgenticError =>
  new AgenticError(code, message, 400, 'invalid_request_error', param);
