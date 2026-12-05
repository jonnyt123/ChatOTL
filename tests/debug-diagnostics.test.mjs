import assert from 'node:assert/strict';
import test from 'node:test';
import { classifyRequest, safeRequestRef, activeDebugExpiry, DEBUG_DURATION_MS, isDebugCode, safeCount, makeReport } from '../lib/debug/diagnostics.ts';

test('diagnostic request classification strips queries and dynamic identifiers, and excludes cross-origin traffic', () => {
  const origin = 'https://www.chatotl.com';
  assert.deepEqual(classifyRequest('/api/workspaces/runs?workspace=secret', origin), {endpoint:'/api/workspaces/runs',method:'GET'});
  assert.deepEqual(classifyRequest('/api/workspaces/runs/private-id/archive?token=private', origin), {endpoint:'/api/workspaces/runs/:id/archive',method:'GET'});
  assert.deepEqual(classifyRequest('/api/private-secret', origin, {method:'POST'}), {endpoint:'/api/other',method:'POST'});
  assert.equal(classifyRequest('https://elsewhere.test/api/chat', origin), null);
  assert.equal(classifyRequest('/chat?private=secret', origin), null);
});
test('only bounded known codes, counts and Vercel references are accepted', () => {
  assert.equal(safeRequestRef('iad1::sfo1::abc123-456'), 'iad1::sfo1::abc123-456');
  assert.equal(safeRequestRef('Bearer private-secret'), undefined);
  assert.equal(safeCount(101), undefined);
  assert.equal(safeCount(5), 5);
  assert.equal(isDebugCode('WORKSPACE_FAILED'), true);
  assert.equal(isDebugCode('private prompt'), false);
  const report=makeReport([{at:'2026-12-05T00:00:00Z',code:'HTTP_ERROR',status:500,endpoint:'/api/chat'}]);
  assert.equal(JSON.parse(report).entries[0].status,500);
});
test('temporary activation cannot extend beyond thirty minutes', () => {
  const now = 1796515200000;
  assert.equal(activeDebugExpiry(String(now + DEBUG_DURATION_MS), now), now + DEBUG_DURATION_MS);
  assert.equal(activeDebugExpiry(String(now + DEBUG_DURATION_MS + 1), now), null);
  assert.equal(activeDebugExpiry(String(now), now), null);
  assert.equal(activeDebugExpiry('invalid', now), null);
});
