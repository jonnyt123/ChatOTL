import assert from 'node:assert/strict';
import test from 'node:test';
import { makeUploadPath, parseUploadRegistration } from '../lib/files/upload-contract.ts';

const user = '11111111-1111-4111-8111-111111111111';
const id = '22222222-2222-4222-8222-222222222222';
const name = 'notes.txt';
const payload = { id, name, sizeBytes: 1, storagePath: makeUploadPath(user, id, name) };

test('rejects every ASCII control character in registered MIME metadata', () => {
  for (const code of [...Array.from({ length: 32 }, (_, i) => i), 127]) {
    const result = parseUploadRegistration({ ...payload, mimeType: 'text/plain' + String.fromCharCode(code) }, user);
    assert.equal(result.value, null, `control ${code}`);
    assert.equal(result.error, 'Invalid file content type.');
  }
});

test('retains normal MIME values and optional fallback', () => {
  for (const mimeType of ['text/plain', 'text/plain; charset=utf-8', 'application/pdf', '', undefined]) {
    const result = parseUploadRegistration({ ...payload, mimeType }, user);
    assert.equal(result.error, null);
    assert.equal(result.value.mimeType, mimeType || 'application/octet-stream');
  }
});
