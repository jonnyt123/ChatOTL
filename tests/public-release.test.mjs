import assert from 'node:assert/strict';
import test from 'node:test';
import { checkPublicRelease } from '../scripts/check-public-release.mjs';

const origin = 'https://www.chatotl.com';
const isProtected = path => /^\/(chat|settings|workspaces)(?:\?|$)/.test(path);
const html = () => new Response('fixture-private-body', { headers: { 'content-type': 'text/html; charset=utf-8' } });
const redirect = (path, base = origin) => new Response(null, { status: 307, headers: { location: `${base}/auth?next=${encodeURIComponent(path)}` } });

test('public release smoke checks eight anonymous routes without redirects or body disclosure', async () => {
  const calls = [];
  const result = await checkPublicRelease(async (url, options) => {
    const { pathname, search } = new URL(url); const path = pathname + search;
    calls.push({ url, options });
    return isProtected(path) ? redirect(path) : html();
  });
  assert.equal(result.ok, true);
  assert.equal(calls.length, 8);
  assert.ok(calls.every(({ url, options }) => new URL(url).origin === origin && options.method === 'GET' && options.redirect === 'manual' && options.cache === 'no-store' && options.signal instanceof AbortSignal));
  assert.ok(result.results.every(row => Number.isFinite(row.elapsedMs)));
  assert.doesNotMatch(JSON.stringify(result), /fixture-private-body/);
});

test('rejects open redirects, lost destinations, missing auth enforcement, non-HTML and network errors', async () => {
  const result = await checkPublicRelease(async url => {
    const { pathname } = new URL(url);
    if (pathname === '/chat') return redirect('/chat', 'https://example.invalid');
    if (pathname === '/settings') return redirect('/chat');
    if (pathname === '/workspaces') return html();
    if (pathname === '/pricing') return Response.json({});
    if (pathname === '/privacy') throw new Error('private-network-details');
    return html();
  });
  assert.equal(result.ok, false);
  assert.deepEqual(result.results.filter(row => !row.passed).map(row => row.path), ['/pricing', '/privacy', '/chat', '/settings', '/workspaces?project=release-probe']);
  assert.doesNotMatch(JSON.stringify(result), /private-network-details/);
});
