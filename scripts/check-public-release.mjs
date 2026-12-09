import { fileURLToPath } from 'node:url';
import { performance } from 'node:perf_hooks';

const ORIGIN = 'https://www.chatotl.com';
const PUBLIC = ['/', '/pricing', '/privacy', '/terms', '/auth'];
const PROTECTED = ['/chat', '/settings', '/workspaces?project=release-probe'];

/** Anonymous, read-only production smoke; never follows a redirect or logs bodies. */
export async function checkPublicRelease(request = fetch) {
  const results = await Promise.all([...PUBLIC, ...PROTECTED].map(async path => {
    const protectedPage = PROTECTED.includes(path);
    const started = performance.now();
    let status = null;
    let passed = false;
    try {
      const response = await request(ORIGIN + path, {
        method: 'GET', redirect: 'manual', cache: 'no-store', signal: AbortSignal.timeout(10_000),
      });
      status = response.status;
      // A real auth redirect must be same-origin and preserve the exact destination.
      if (protectedPage) {
        const location = response.headers.get('location');
        const target = location ? new URL(location, ORIGIN) : null;
        passed = [302, 303, 307, 308].includes(status) && target?.origin === ORIGIN &&
          target.pathname === '/auth' && target.searchParams.get('next') === path;
      } else {
        passed = status === 200 && /^text\/html(?:;|$)/i.test(response.headers.get('content-type') ?? '');
      }
      void response.body?.cancel().catch(() => undefined);
    } catch {
      // Diagnostics deliberately exclude provider bodies and exception details.
    }
    return { path, status, passed, elapsedMs: Math.round(performance.now() - started) };
  }));
  return { ok: results.every(result => result.passed), results };
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  const result = await checkPublicRelease();
  console.log(JSON.stringify(result, null, 2));
  if (!result.ok) process.exitCode = 1;
}
