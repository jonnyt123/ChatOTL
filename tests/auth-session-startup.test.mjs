import assert from 'node:assert/strict';
import { test } from 'node:test';
import { setImmediate as flush } from 'node:timers/promises';
import { AUTH_STARTUP_TIMEOUT_MS, startAuthSessionCheck } from '../lib/auth/session-startup.ts';

function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

test('stalled session check releases the form and ignores late authenticated response', async () => {
  assert.equal(AUTH_STARTUP_TIMEOUT_MS, 5000);
  const session = deferred();
  const recovered = deferred();
  const calls = [];
  const stop = startAuthSessionCheck(
    () => session.promise,
    () => calls.push('redirect'),
    () => { calls.push('recover'); recovered.resolve(); },
    10,
  );
  try {
    await recovered.promise;
    assert.deepEqual(calls, ['recover']);
    session.resolve(true);
    await flush();
    assert.deepEqual(calls, ['recover']);
  } finally { stop(); }
});

test('timely authenticated response redirects exactly once', async () => {
  const calls = [];
  const stop = startAuthSessionCheck(
    async () => true, () => calls.push('redirect'), () => calls.push('recover'),
  );
  try {
    await flush();
    assert.deepEqual(calls, ['redirect']);
  } finally { stop(); }
});

test('unauthenticated and rejected session checks recover without redirecting', async () => {
  for (const check of [async () => false, async () => { throw new Error('offline'); }]) {
    const calls = [];
    const stop = startAuthSessionCheck(check, () => calls.push('redirect'), () => calls.push('recover'));
    try {
      await flush();
      assert.deepEqual(calls, ['recover']);
    } finally { stop(); }
  }
});

test('cleanup prevents late navigation and recovery', async () => {
  const session = deferred();
  const calls = [];
  const stop = startAuthSessionCheck(
    () => session.promise, () => calls.push('redirect'), () => calls.push('recover'), 10,
  );
  stop();
  session.resolve(true);
  await flush();
  assert.deepEqual(calls, []);
});

test('late rejected session does not trigger a second recovery', async () => {
  const session = deferred();
  const recovered = deferred();
  let count = 0;
  const stop = startAuthSessionCheck(
    () => session.promise, () => assert.fail('unexpected redirect'),
    () => { count++; recovered.resolve(); }, 10,
  );
  try {
    await recovered.promise;
    session.reject(new Error('late network failure'));
    await flush();
    assert.equal(count, 1);
  } finally { stop(); }
});
