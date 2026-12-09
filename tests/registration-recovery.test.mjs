import assert from 'node:assert/strict';
import test from 'node:test';
import { matchesRegistrationChunks, reconcileRegistration } from '../lib/files/registration-recovery.ts';

const expected = ['first', 'second'];
const ok = { ok: true };
const ready = { ok: true, document: { id: 'doc', status: 'ready' } };
const rows = expected.map((content, chunk_index) => ({ content, chunk_index }));

test('verifies complete exact index without relying on row order', () => {
  assert.equal(matchesRegistrationChunks(expected, [...rows].reverse()), true);
  for (const bad of [[], [rows[0]], [rows[0], rows[0]], [...rows, { chunk_index: 2, content: 'extra' }], [rows[0], { chunk_index: 1, content: 'different' }]]) {
    assert.equal(matchesRegistrationChunks(expected, bad), false);
  }
});

test('simultaneous recovery fills missing chunks once and preserves already committed rows', async () => {
  const stored = new Map([[0, 'first']]);
  const links = new Set();
  let status = 'processing';
  let publications = 0;
  const ops = {
    async insertMissing() {
      await Promise.resolve();
      expected.forEach((content, i) => { if (!stored.has(i)) stored.set(i, content); });
      return ok;
    },
    async readChunks() { return [...stored].map(([chunk_index, content]) => ({ chunk_index, content })); },
    async attach() { links.add('conversation'); return ok; },
    async publish() {
      if (status !== 'ready') { status = 'ready'; publications++; }
      return ready;
    },
  };
  assert.deepEqual(await Promise.all([reconcileRegistration(expected, ops), reconcileRegistration(expected, ops)]), [ready, ready]);
  assert.equal(publications, 1);
  assert.equal(stored.size, 2);
  assert.equal(links.size, 1);
});

test('conflicting or unavailable index cannot be attached or published', async () => {
  for (const actual of [null, [rows[0]], [rows[0], { chunk_index: 1, content: 'wrong' }]]) {
    const result = await reconcileRegistration(expected, {
      async insertMissing() { return ok; }, async readChunks() { return actual; },
      async attach() { assert.fail('unsafe attach'); }, async publish() { assert.fail('unsafe publish'); },
    });
    assert.equal(result.ok, false);
  }
});

test('lost publish response does not undo a ready document; retry recovers it', async () => {
  let status = 'failed';
  const ops = { async insertMissing() { return ok; }, async readChunks() { return rows; }, async attach() { return ok; },
    async publish() { status = 'ready'; throw new Error('lost response'); } };
  assert.equal((await reconcileRegistration(expected, ops)).ok, false);
  assert.equal(status, 'ready');
  assert.deepEqual(await reconcileRegistration(expected, { ...ops, async publish() { return ready; } }), ready);
});
