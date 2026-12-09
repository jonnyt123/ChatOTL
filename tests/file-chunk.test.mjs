import assert from 'node:assert/strict';
import test from 'node:test';
import { chunkText } from '../lib/files/chunk-text.ts';

test('a short paragraph boundary does not skip content before the next fixed stride', () => {
  const marker = 'IMPORTANT_UNIQUE_FACT_391';
  const text = 'a'.repeat(800) + '\n' + 'b'.repeat(200) + marker + 'c'.repeat(1800);
  const chunks = chunkText(text);
  assert.ok(chunks.some(chunk => chunk.includes(marker)), 'unique fact must be indexed');
  assert.ok(chunks.every(chunk => chunk.length <= 1800));
  assert.ok(chunks.at(-1).endsWith('c'.repeat(50)));
});

test('hard cuts keep an exact overlap for long unbroken text', () => {
  const text = Array.from({ length: 5000 }, (_, i) => String.fromCharCode(65 + i % 26)).join('');
  const chunks = chunkText(text);
  assert.equal(chunks.length, 4);
  assert.equal(chunks[0], text.slice(0, 1800));
  for (let i = 1; i < chunks.length; i++) assert.equal(chunks[i - 1].slice(-250), chunks[i].slice(0, 250));
  assert.equal(chunks[0] + chunks.slice(1).map(chunk => chunk.slice(250)).join(''), text);
});

test('normalizes whitespace, retains nonempty text and preserves existing storage limits', () => {
  assert.deepEqual(chunkText('  first\r\n\n\n\nsecond  '), ['first\n\n\nsecond']);
  assert.deepEqual(chunkText(' \r\n '), []);
  const chunks = chunkText('x'.repeat(800_000));
  assert.equal(chunks.length, 300);
  assert.ok(chunks.every(chunk => chunk.length <= 1800));
});

test('chunk boundaries do not split a UTF-16 surrogate pair', () => {
  const chunks = chunkText('a'.repeat(1799) + '😀' + 'b'.repeat(1548) + '😀' + 'c'.repeat(2000));
  assert.ok(chunks.every(chunk => !/[\uD800-\uDBFF]$|^[\uDC00-\uDFFF]/u.test(chunk)));
  assert.ok(chunks.some(chunk => chunk.includes('😀')));
});
