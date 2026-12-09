import assert from 'node:assert/strict';
import test from 'node:test';
import { discardReferenceBody, readReferenceText } from '../lib/chat/reference-response.ts';

const encoder = new TextEncoder();
const never = () => new Promise(() => {});

test('oversized body rejects without awaiting provider cancellation', { timeout: 1000 }, async () => {
  const stream = new ReadableStream({ start(c) { c.enqueue(encoder.encode('oversized')); }, cancel: never });
  await assert.rejects(readReferenceText(new Response(stream), 2, new AbortController().signal), /too large/);
  assert.equal(stream.locked, false);
});

test('truncation returns bounded text and releases a stalled cancel operation', { timeout: 1000 }, async () => {
  const stream = new ReadableStream({ start(c) { c.enqueue(encoder.encode('abcdef')); }, cancel: never });
  assert.equal(await readReferenceText(new Response(stream), 3, new AbortController().signal, true), 'abc');
  assert.equal(stream.locked, false);
});

test('abort interrupts a pending read even if provider cancellation never settles', { timeout: 1000 }, async () => {
  const controller = new AbortController();
  const stream = new ReadableStream({ cancel: never });
  const pending = readReferenceText(new Response(stream), 100, controller.signal);
  controller.abort();
  await assert.rejects(pending, { name: 'AbortError' });
  assert.equal(stream.locked, false);
});

test('split UTF-8 is preserved and discarded error bodies do not block', async () => {
  const bytes = encoder.encode('Café');
  const stream = new ReadableStream({ start(c) { c.enqueue(bytes.slice(0, 4)); c.enqueue(bytes.slice(4)); c.close(); } });
  assert.equal(await readReferenceText(new Response(stream), bytes.length, new AbortController().signal), 'Café');
  let cancelled = false;
  discardReferenceBody(new Response(new ReadableStream({ cancel() { cancelled = true; return never(); } }), { status: 503 }));
  assert.equal(cancelled, true);
});
