import assert from 'node:assert/strict';
import test from 'node:test';
import { checkPublicRelease } from '../scripts/check-public-release.mjs';

const origin = 'https://www.chatotl.com';
const isProtected = path => /^\/(chat|settings|workspaces)(?:\?|$)/.test(path);
const html = () => new Response('fixture-private-body', { headers: { 'content-type': 'text/html; charset=utf-8' } });
const redirect = (path, base = origin) => new Response(null, { status: 307, headers: { location: `${base}/auth?next=${encodeURIComponent(path)}` } });
const denied = () => Response.json({ error: 'fixture-private-body' }, { status: 401 });
const normal = path => path.startsWith('/api/') ? denied() : isProtected(path) ? redirect(path) : html();

test('public release smoke checks eleven anonymous routes without redirects or body disclosure', async () => {
  const calls = [];
  const result = await checkPublicRelease(async (url, options) => {
    const { pathname, search } = new URL(url); const path = pathname + search;
    calls.push({ url, options });
    return normal(path);
  });
  assert.equal(result.ok, true);
  assert.equal(calls.length, 11);
  assert.ok(calls.every(({ url, options }) => new URL(url).origin === origin && options.method === 'GET' && options.redirect === 'manual' && options.cache === 'no-store' && options.signal instanceof AbortSignal));
  assert.ok(result.results.every(row => Number.isFinite(row.elapsedMs)));
  assert.doesNotMatch(JSON.stringify(result), /fixture-private-body/);
});

test('rejects open redirects, lost destinations, missing auth enforcement, non-HTML and network errors', async () => {
  const result = await checkPublicRelease(async url => {
    const { pathname, search } = new URL(url);
    if (pathname === '/chat') return redirect('/chat', 'https://example.invalid');
    if (pathname === '/settings') return redirect('/chat');
    if (pathname === '/workspaces') return html();
    if (pathname === '/pricing') return Response.json({});
    if (pathname === '/privacy') throw new Error('private-network-details');
    return normal(pathname + search);
  });
  assert.equal(result.ok, false);
  assert.deepEqual(result.results.filter(row => !row.passed).map(row => row.path), ['/pricing', '/privacy', '/chat', '/settings', '/workspaces?project=release-probe']);
  assert.doesNotMatch(JSON.stringify(result), /private-network-details/);
});

test('fails closed on unauthenticated API success, redirects and non-JSON denials', async () => {
  const result = await checkPublicRelease(async url => {
    const { pathname, search } = new URL(url);
    if (pathname === '/api/files') return Response.json({ documents: ['fixture-private-data'] });
    if (pathname === '/api/workspaces') return redirect(pathname);
    if (pathname === '/api/workspaces/runs') return new Response('Unauthorized', { status: 401 });
    return normal(pathname + search);
  });
  assert.deepEqual(result.results.filter(row => !row.passed).map(row => row.path), ['/api/files', '/api/workspaces', '/api/workspaces/runs?overview=true']);
  assert.equal(result.ok, false);
  assert.doesNotMatch(JSON.stringify(result), /fixture-private-data/);
});

test('malformed and ambiguous redirects fail and release their bodies', async () => {
  let cancelled = false;
  const result = await checkPublicRelease(async url => {
    const { pathname, search } = new URL(url);
    if (pathname === '/chat') return new Response(new ReadableStream({ cancel() { cancelled = true; } }), { status: 307, headers: { location: 'https://[' } });
    if (pathname === '/settings') return new Response(null, { status: 307, headers: { location: '/auth?next=%2Fsettings&next=%2Fchat' } });
    if (pathname === '/workspaces') return redirect(pathname + search, 'https://user@www.chatotl.com');
    return normal(pathname + search);
  });
  assert.equal(cancelled, true);
  assert.deepEqual(result.results.filter(row => !row.passed).map(row => row.path), ['/chat', '/settings', '/workspaces?project=release-probe']);
});

test('deadline completes even if fetch ignores abort and discards a late response', { timeout: 1000 }, async () => {
  let late, signal, cancelled = false;
  const result = await checkPublicRelease(async (url, options) => {
    const { pathname, search } = new URL(url);
    if (pathname === '/pricing') { signal = options.signal; return new Promise(resolve => { late = resolve; }); }
    return normal(pathname + search);
  }, { timeoutMs: 20 });
  assert.equal(signal.aborted, true);
  assert.equal(result.ok, false);
  assert.deepEqual(result.results.filter(row => !row.passed).map(row => row.path), ['/pricing']);
  late(new Response(new ReadableStream({ cancel() { cancelled = true; } })));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(cancelled, true);
});
