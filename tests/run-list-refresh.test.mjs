import assert from 'node:assert/strict';
import test from 'node:test';
import { readRunList } from '../lib/workspaces/run-list-refresh.ts';

const payload = { runs: [], runnable: true, backgroundAvailable: false, canAdvance: false, hasProjectFiles: true };
const parent = () => new AbortController();

test('reads a fresh scoped run list, including a legitimate empty result', async () => {
  const result = await readRunList('a/b', parent().signal, async (url, options) => {
    assert.equal(url, '/api/workspaces/runs?workspace=a%2Fb');
    assert.equal(options.cache, 'no-store');
    return Response.json(payload);
  });
  assert.deepEqual(result, payload);
});

test('rejects failed HTTP and malformed payloads instead of replacing saved runs', async () => {
  for (const response of [new Response(null, { status: 503 }), Response.json({ ...payload, runs: null }), Response.json({ ...payload, runnable: 'true' }), Response.json({ ...payload, runs: [null] })]) {
    await assert.rejects(readRunList('x', parent().signal, async () => response));
  }
});

test('deadline settles even when transport ignores abort; a later retry can succeed', { timeout: 1000 }, async () => {
  let late, signal, discarded = false;
  await assert.rejects(readRunList('x', parent().signal, (_url, options) => {
    signal = options.signal;
    return new Promise(resolve => { late = resolve; });
  }, 10), /timed out/);
  assert.equal(signal.aborted, true);
  late(new Response(new ReadableStream({ cancel() { discarded = true; } })));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(discarded, true);
  assert.deepEqual(await readRunList('x', parent().signal, async () => Response.json(payload)), payload);
});

test('parent cancellation interrupts stalled decoding and an already-aborted parent sends no request', { timeout: 1000 }, async () => {
  const controller = parent();
  let decode;
  const pending = readRunList('x', controller.signal, async () => ({ ok: true, json: () => new Promise(resolve => { decode = resolve; }) }));
  await Promise.resolve();
  controller.abort();
  await assert.rejects(pending, /cancelled/);
  decode(payload);
  await assert.rejects(readRunList('x', controller.signal, async () => assert.fail('unexpected request')), /cancelled/);
});
