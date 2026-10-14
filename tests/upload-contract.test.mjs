import assert from 'node:assert/strict';
import test from 'node:test';
import {
  MAX_FILE_BYTES,
  makeUploadPath,
  parseUploadRegistration,
  safeFileName,
  validateUploadFile,
} from '../lib/files/upload-contract.ts';

const userId = '11111111-1111-4111-8111-111111111111';
const otherUserId = '33333333-3333-4333-8333-333333333333';
const id = '22222222-2222-4222-8222-222222222222';
const conversationId = '44444444-4444-4444-8444-444444444444';

function payload(overrides = {}) {
  return {
    id,
    name: 'private notes.txt',
    sizeBytes: 115,
    mimeType: 'text/plain',
    storagePath: makeUploadPath(userId, id, 'private notes.txt'),
    conversationId,
    ...overrides,
  };
}

test('allows supported files up to the documented 15 MB cap', () => {
  assert.equal(validateUploadFile('research.PDF', MAX_FILE_BYTES), null);
  assert.equal(validateUploadFile('notes.md', 1), null);
  assert.match(validateUploadFile('notes.txt', 0), /between 1 byte and 15 MB/);
  assert.match(validateUploadFile('notes.txt', MAX_FILE_BYTES + 1), /15 MB/);
  assert.match(validateUploadFile('notes.txt', 1.5), /15 MB/);
  assert.match(validateUploadFile('unsafe.exe', 200), /Unsupported file type/);
  assert.match(validateUploadFile('../notes.txt', 10), /valid name/);
  assert.match(validateUploadFile('a\\notes.txt', 10), /valid name/);
  assert.match(validateUploadFile('a\nnotes.txt', 10), /valid name/);
  assert.equal(safeFileName('my private notes.txt'), 'my_private_notes.txt');
});

test('binds registered uploads to the authenticated account and exact object key', () => {
  const value = parseUploadRegistration(payload(), userId);
  assert.equal(value.error, null);
  assert.deepEqual(value.value, payload());

  assert.match(parseUploadRegistration(payload(), otherUserId).error ?? '', /signed-in user/);
  assert.match(parseUploadRegistration(payload({ storagePath: 'public/anything.txt' }), userId).error ?? '', /signed-in user/);
  assert.match(parseUploadRegistration(payload({ storagePath: makeUploadPath(userId, id, 'other.txt') }), userId).error ?? '', /signed-in user/);
  assert.match(parseUploadRegistration(payload({ id: 'bad-uuid' }), userId).error ?? '', /document ID/);
  assert.match(parseUploadRegistration(payload({ sizeBytes: -1 }), userId).error ?? '', /15 MB/);
  assert.match(parseUploadRegistration(payload({ conversationId: 'bad' }), userId).error ?? '', /conversation ID/);
  assert.match(parseUploadRegistration(payload({ mimeType: 'text/plain\nunsafe: true' }), userId).error ?? '', /content type/);
});

test('accepts optional conversationId and empty MIME type safely', () => {
  const result = parseUploadRegistration(payload({ conversationId: null, mimeType: '' }), userId);
  assert.equal(result.error, null);
  assert.equal(result.value?.conversationId, null);
  assert.equal(result.value?.mimeType, 'application/octet-stream');
  assert.equal(parseUploadRegistration(null, userId).value, null);
});
