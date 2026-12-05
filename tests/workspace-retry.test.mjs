import assert from 'node:assert/strict';
import test from 'node:test';
import { requestedRetryDelay, RetryableWorkspaceError, runFailureUpdate } from '../lib/workspaces/run-state.ts';

const now = Date.parse('2026-12-04T00:00:00Z');

test('temporary workspace failures schedule bounded backoff and honor provider wait', () => {
  const run = { attempts: 2, max_steps: 3 };
  assert.deepEqual(runFailureUpdate(run, new RetryableWorkspaceError(), now), {
    state: 'queued', last_error: null, retry_at: '2026-12-04T00:02:00.000Z',
  });
  assert.equal(runFailureUpdate(run, new RetryableWorkspaceError(180_000), now).retry_at, '2026-12-04T00:03:00.000Z');
});

test('retry-after supports delay seconds and HTTP dates', () => {
  assert.equal(requestedRetryDelay('90', now), 90_000);
  assert.equal(requestedRetryDelay('Fri, 04 Dec 2026 00:01:30 GMT', now), 90_000);
  assert.equal(requestedRetryDelay('1000000', now), 86_400_000);
  for (const value of [null, 'garbage', 'Thu, 03 Dec 2026 23:59:59 GMT']) {
    assert.equal(requestedRetryDelay(value, now), 0);
  }
});

test('nonretryable errors and exhausted attempts never return to the queue', () => {
  assert.equal(runFailureUpdate({ attempts: 1, max_steps: 3 }, new Error('invalid'), now).state, 'failed');
  const result = runFailureUpdate({ attempts: 3, max_steps: 3 }, new RetryableWorkspaceError(), now);
  assert.equal(result.state, 'limit');
  assert.equal(result.retry_at, null);
});
