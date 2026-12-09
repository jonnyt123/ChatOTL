import assert from 'node:assert/strict';
import test from 'node:test';
import { chunkText } from '../lib/files/chunk-text.ts';

test('extracted NUL separators cannot reach PostgreSQL text columns', () => {
  assert.deepEqual(chunkText('Customer\0number\0 42'), ['Customer number  42']);
  assert.deepEqual(chunkText('\0\0\t\0'), []);
});

test('normalizes standalone carriage returns and retains readable Unicode', () => {
  assert.deepEqual(chunkText('one\rtwo\r\n😀\r漢字'), ['one\ntwo\n😀\n漢字']);
});

test('replaces malformed UTF-16 without changing valid surrogate pairs', () => {
  assert.deepEqual(chunkText('a\uD800b\uDC00c😀'), ['a\uFFFDb\uFFFDc😀']);
});
