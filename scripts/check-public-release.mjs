import { fileURLToPath } from 'node:url';
import { performance } from 'node:perf_hooks';

const ORIGIN = 'https://www.chatotl.com';
const PUBLIC = ['/', '/research', '/pricing', '/privacy', '/terms', '/auth'];
const PROTECTED = ['/chat', '/settings', '/workspaces?project=release-probe'];
const PRIVATE_API = ['/api/files', '/api/workspaces', '/api/workspaces/runs?overview=true'];

function discard(response) {
  void response?.body?.cancel().catch(() => undefined);
}

/** Anonymous, read-only production smoke; never follows a redirect or logs bodies. */
export async function checkPublicRelease(request = fetch, { timeoutMs = 10_000 } = {}) {
  const results = await Promise.all([...PUBLIC, ...PROTECTED, ...PRIVATE_API].map(async path => {
    const started = performance.now();
    let status = null;
    let passed = false;
    let response;
    let timer;
    const controller = new AbortController();
    try {
      const deadline = new Promise((_, reject) => {
        timer = setTimeout(() => { controller.abort(); reject(new Error('Probe deadline')); }, timeoutMs);
      });
      const pending = Promise.resolve(request(ORIGIN + path, {
        method: 'GET', redirect: 'manual', cache: 'no-store', signal: controller.signal,
      })).then(value => {
        if (controller.signal.aborted) { discard(value); throw new Error('Probe aborted'); }
        return value;
      });
      response = await Promise.race([pending, deadline]);
      status = response.status;
      if (PRIVATE_API.includes(path)) {
        passed = status === 401 && /^application\/json(?:;|$)/i.test(response.headers.get('content-type') ?? '');
      } else if (PROTECTED.includes(path)) {
        const location = response.headers.get('location');
        const target = location ? new URL(location, ORIGIN) : null;
        const destinations = target?.searchParams.getAll('next');
        passed = [302, 303, 307, 308].includes(status) && target?.origin === ORIGIN &&
          !target.username && !target.password && target.pathname === '/auth' &&
          destinations?.length === 1 && destinations[0] === path;
      } else {
        passed = status === 200 && /^text\/html(?:;|$)/i.test(response.headers.get('content-type') ?? '');
      }
    } catch {
      // Diagnostics deliberately exclude provider bodies and exception details.
    } finally {
      clearTimeout(timer);
      discard(response);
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
