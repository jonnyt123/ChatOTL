import test from 'node:test';
import assert from 'node:assert/strict';
import { createOverviewPoll } from '../lib/workspaces/overview-poll.ts';

const flush = () => new Promise(resolve => setImmediate(resolve));
function harness(refresh) {
  const timers = new Map(); let id = 0; let shown = true;
  const poll = createOverviewPoll({ refresh, visible: () => shown,
    schedule: (fn, delay) => { timers.set(++id, { fn, delay }); return id; },
    cancel: key => timers.delete(key) });
  return { poll, timers, hide: () => { shown = false; poll.wake(); }, show: () => { shown = true; poll.wake(); },
    async fire(delay) { const item = [...timers].find(([, t]) => t.delay === delay); assert.ok(item, `timer ${delay}`); timers.delete(item[0]); item[1].fn(); await flush(); } };
}

test('initial failure retries without a focus change and stops on idle', async () => {
  let calls = 0; const h = harness(async () => { if (++calls === 1) throw Error('network'); return 'idle'; });
  h.poll.wake(); await flush(); await h.fire(15_000); assert.equal(calls, 2); assert.equal(h.timers.size, 0); h.poll.dispose();
});
test('initial failure has bounded retries and focus can recover', async () => {
  let calls = 0; const h = harness(async () => { calls++; throw Error('network'); });
  h.poll.wake(); await flush(); for (const delay of [15_000, 30_000, 60_000]) await h.fire(delay);
  assert.equal(calls, 4); assert.equal(h.timers.size, 0); h.poll.wake(); await flush(); assert.equal(calls, 5); h.poll.dispose();
});
test('active polling pauses when hidden, resumes on visibility and stops on terminal response', async () => {
  let calls = 0; const h = harness(async () => ++calls === 1 ? 'active' : 'stop');
  h.poll.wake(); await flush(); h.hide(); assert.equal(h.timers.size, 0); h.show(); await flush(); assert.equal(calls, 2); assert.equal(h.timers.size, 0); h.poll.dispose();
});
test('hung request is aborted, duplicate wake is ignored, disposal cancels recovery', async () => {
  let calls = 0; let signal; const h = harness(s => { calls++; signal = s; return new Promise((_, reject) => s.addEventListener('abort', () => reject(Error('aborted')), { once: true })); });
  h.poll.wake(); h.poll.wake(); assert.equal(calls, 1); await h.fire(12_000); assert.equal(signal.aborted, true); await h.fire(15_000); assert.equal(calls, 2); h.poll.dispose(); await flush(); assert.equal(signal.aborted, true); assert.equal(h.timers.size, 0);
});

test('a request that ignores abort cannot lock polling or change the next schedule', async () => {
  let calls = 0, late, firstSignal;
  const h = harness(s => {
    if (++calls === 1) { firstSignal = s; return new Promise(resolve => { late = resolve; }); }
    return Promise.resolve('idle');
  });
  h.poll.wake(); await h.fire(12_000); assert.equal(firstSignal.aborted, true);
  await h.fire(15_000); assert.equal(calls, 2); assert.equal(h.timers.size, 0);
  late('active'); await flush(); assert.equal(h.timers.size, 0); h.poll.dispose();
});
test('disposing an abort-ignoring request never schedules another poll', async () => {
  let late, signal;
  const h = harness(s => { signal = s; return new Promise(resolve => { late = resolve; }); });
  h.poll.wake(); h.poll.dispose(); await flush();
  assert.equal(signal.aborted, true); late('active'); await flush(); assert.equal(h.timers.size, 0);
});
