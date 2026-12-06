// Diagnostics are deliberately structured: never capture arbitrary messages, URLs,
// request/response bodies, headers (other than a validated request reference), or IDs.
export const DEBUG_DURATION_MS = 30 * 60 * 1000;
export const DEBUG_MAX_ENTRIES = 100;
export const DEBUG_STORAGE_KEY = 'chatotl.debug.expires.v1';

export const DEBUG_CODES = [
  'CHAT_STREAM_FAILED', 'CHAT_STREAM_PROVIDER', 'CHAT_STREAM_SAVE', 'CHAT_STREAM_INTERRUPTED',
  'CHAT_STREAM_INVALID', 'WORKSPACE_FAILED', 'WORKSPACE_LIMIT', 'WORKSPACE_RETRY',
  'WORKSPACE_PROVIDER_HTTP', 'WORKSPACE_PROVIDER_DECLINED', 'WORKSPACE_PROVIDER_FINISH', 'WORKSPACE_DAILY_LIMIT',
  'WORKSPACE_SEARCH_UNAVAILABLE', 'WORKSPACE_SEARCH_QUOTA', 'WORKSPACE_SEARCH_FAILED',
  'WORKSPACE_PROVIDER_TRUNCATED', 'WORKSPACE_PROVIDER_EMPTY', 'WORKSPACE_PROVIDER_INVALID_RESPONSE', 'WORKSPACE_PROVIDER_INVALID_FILES', 'WORKSPACE_PROVIDER_INTERRUPTED', 'WORKSPACE_PROVIDER_TIMEOUT', 'WORKSPACE_PROVIDER_NETWORK', 'WORKSPACE_PROVIDER_TRANSIENT_HTTP', 'WORKSPACE_PROVIDER_RATE_LIMIT',
  'BROWSER_ERROR', 'UNHANDLED_REJECTION', 'NETWORK_ERROR', 'HTTP_ERROR',
] as const;
export type DebugCode = typeof DEBUG_CODES[number];
export type DebugEntry = {
  at: string; code: DebugCode; endpoint?: string; method?: string; status?: number;
  requestRef?: string; attempts?: number; maxSteps?: number;
};

export function classifyApiPath(path: string): string | null {
  if (/^\/api\/workspaces\/runs\/[^/]+\/archive$/.test(path)) return '/api/workspaces/runs/:id/archive';
  if (/^\/api\/workspaces\/runs\/[^/]+\/revision$/.test(path)) return '/api/workspaces/runs/:id/revision';
  if (/^\/api\/(files|images)\/[^/]+$/.test(path)) return '/api/:resource/:id';
  const allowed = [
    '/api/chat', '/api/plugins', '/api/workspaces', '/api/workspaces/runs',
    '/api/workspace-runner', '/api/files', '/api/images', '/api/auth/health',
    '/api/billing/checkout', '/api/billing/portal', '/api/fusion', '/api/conversations/branch',
  ];
  return allowed.includes(path) ? path : path.startsWith('/api/') ? '/api/other' : null;
}

export function classifyRequest(input: string | URL | Request, origin: string, init?: RequestInit) {
  try {
    const url = new URL(typeof input === 'string' ? input : input instanceof URL ? input.href : input.url, origin);
    if (url.origin !== origin) return null;
    const endpoint = classifyApiPath(url.pathname);
    if (!endpoint) return null;
    const rawMethod = (init?.method ?? (typeof input === 'object' && 'method' in input ? input.method : 'GET')).toUpperCase();
    const method = ['GET', 'POST', 'PATCH', 'PUT', 'DELETE', 'HEAD', 'OPTIONS'].includes(rawMethod) ? rawMethod : 'OTHER';
    return { endpoint, method };
  } catch { return null; }
}

export function safeRequestRef(value: string | null | undefined): string | undefined {
  // Vercel's region/trace reference, not an authorization header or URL.
  return value && /^(?:[a-z]{3}[0-9]{1,2}::){1,3}[a-z0-9-]{6,80}$/.test(value) ? value : undefined;
}

export function safeCount(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 && value <= 100 ? value : undefined;
}

export function isDebugCode(value: unknown): value is DebugCode {
  return typeof value === 'string' && (DEBUG_CODES as readonly string[]).includes(value);
}

export function activeDebugExpiry(value: unknown, now = Date.now()): number | null {
  if (typeof value !== 'string' || !/^\d{13}$/.test(value)) return null;
  const expiry = Number(value);
  return expiry > now && expiry <= now + DEBUG_DURATION_MS ? expiry : null;
}

export function makeReport(entries: readonly DebugEntry[], at = new Date().toISOString()) {
  return JSON.stringify({ product: 'ChatOTL', format: 1, exportedAt: at, entries }, null, 2);
}
