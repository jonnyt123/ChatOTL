import assert from 'node:assert/strict';
import test from 'node:test';
import { loadSavedFiles } from '../lib/files/saved-file-load.ts';

const flush = () => new Promise(resolve => setImmediate(resolve));

test('reports a deadline even when fetch ignores abort and ignores a late success', async () => {
  let resolveRequest, signal;
  const events = [];
  const failed = new Promise(resolve => {
    loadSavedFiles({ timeoutMs: 10, request: (_url, options) => {
      signal = options.signal;
      return new Promise(done => { resolveRequest = done; });
    }, onSuccess: value => events.push(value), onFailure: () => { events.push('failed'); resolve(); } });
  });
  await failed;
  assert.equal(signal.aborted, true);
  resolveRequest(Response.json({ documents: ['late'] }));
  await flush();
  assert.deepEqual(events, ['failed']);
});

test('HTTP and malformed responses fail once; a separate retry can succeed', async () => {
  for (const response of [new Response(null, { status: 503 }), Response.json({ documents: null })]) {
    const events = [];
    await new Promise(resolve => loadSavedFiles({ request: async () => response,
      onSuccess: () => assert.fail(), onFailure: () => { events.push('failed'); resolve(); } }));
    assert.deepEqual(events, ['failed']);
  }
  const result = await new Promise(resolve => loadSavedFiles({ request: async () => Response.json({ documents: ['restored'] }),
    onSuccess: resolve, onFailure: () => assert.fail() }));
  assert.deepEqual(result, ['restored']);
});

test('disposing a request aborts it and suppresses late failure or completion', async () => {
  let signal, rejectRequest;
  const dispose = loadSavedFiles({ request: (_url, options) => {
    signal = options.signal;
    return new Promise((_resolve, reject) => { rejectRequest = reject; });
  }, onSuccess: () => assert.fail(), onFailure: () => assert.fail() });
  dispose();
  assert.equal(signal.aborted, true);
  rejectRequest(new Error('late failure'));
  await flush();
});

test('deadline covers stalled body decoding, not only response headers', async () => {
  let finishBody;
  const events = [];
  await new Promise(resolve => loadSavedFiles({ timeoutMs: 10, request: async () => ({ ok: true,
    json: () => new Promise(done => { finishBody = done; }) }),
    onSuccess: value => events.push(value), onFailure: () => { events.push('failed'); resolve(); } }));
  finishBody({ documents: [] });
  await flush();
  assert.deepEqual(events, ['failed']);
});
