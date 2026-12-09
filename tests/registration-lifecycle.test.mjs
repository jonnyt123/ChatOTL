import assert from 'node:assert/strict';
import test from 'node:test';
import { persistRegistration, canDiscardUpload, isReadyDocument } from '../lib/files/registration-lifecycle.ts';

const ok = { ok: true };
const conflict = { ok: false, status: 409, error: 'Already claimed' };
const failure = { ok: false, status: 500, error: 'Write failed' };
const ready = { ok: true, document: { id: 'fixture', status: 'ready' } };

function fixture() {
  let status = null, release;
  const gate = new Promise(resolve => { release = resolve; });
  let indexed = false, attached = false, failed = 0;
  const operations = {
    async claim() { if (status !== null) return conflict; status = 'processing'; return ok; },
    async index() { await gate; indexed = true; return ok; },
    async attach() { attached = true; return ok; },
    async publish() { assert.ok(indexed && attached); status = 'ready'; return ready; },
    async markFailed() { failed++; if (status === 'processing') status = 'failed'; },
  };
  return { operations, release, state: () => ({ status, indexed, attached, failed }) };
}

test('concurrent registrations publish exactly once, without cleanup by the loser', async () => {
  const f = fixture();
  const first = persistRegistration(f.operations);
  await Promise.resolve();
  assert.equal(f.state().status, 'processing');
  assert.deepEqual(await persistRegistration(f.operations), conflict);
  assert.equal(f.state().failed, 0);
  f.release();
  assert.deepEqual(await first, ready);
  assert.deepEqual(f.state(), { status: 'ready', indexed: true, attached: true, failed: 0 });
});

test('failed indexing or linking cannot publish a partial document', async () => {
  for (const stage of ['index', 'attach']) {
    const f = fixture(); f.release();
    f.operations[stage] = async () => failure;
    assert.deepEqual(await persistRegistration(f.operations), failure);
    assert.equal(f.state().status, 'failed');
    assert.equal(f.state().failed, 1);
  }
});

test('an ambiguous publication preserves a possibly committed document', async () => {
  const f = fixture(); f.release();
  const publish = f.operations.publish;
  f.operations.publish = async () => { await publish(); throw new Error('Lost HTTP response'); };
  assert.equal((await persistRegistration(f.operations)).ok, false);
  assert.equal(f.state().status, 'ready');
  assert.equal(f.state().failed, 0);
  assert.equal(canDiscardUpload(true), false);
});

test('an unconfirmed claim never marks another request failed', async () => {
  const f = fixture();
  f.operations.claim = async () => { throw new Error('Connection lost'); };
  assert.equal((await persistRegistration(f.operations)).ok, false);
  assert.equal(f.state().failed, 0);
});

test('only pre-registration storage cleanup and ready attachments are permitted', () => {
  assert.equal(canDiscardUpload(false), true);
  assert.equal(canDiscardUpload(true), false);
  for (const status of ['processing', 'failed', 'unknown']) assert.equal(isReadyDocument({ status }), false);
  assert.equal(isReadyDocument({ status: 'ready' }), true);
});
