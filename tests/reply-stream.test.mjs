import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readChatReply, RetryableChatReplyError, ChatReplyDebugError } from '../lib/chat/reply-stream.ts';

const saved = { id: 'message-1', role: 'assistant', content: 'Café', created_at: '2026-07-28T00:00:00Z' };
const encoder = new TextEncoder();

function makeStream(chunks) {
  return new ReadableStream({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(typeof chunk === 'string' ? encoder.encode(chunk) : chunk);
      controller.close();
    },
  });
}

test('decodes split UTF-8 and a final saved reply without a newline', async () => {
  const bytes = encoder.encode(JSON.stringify({ type: 'delta', text: 'Café' }) + '\r\n\n' +
    JSON.stringify({ type: 'done', message: saved }));
  const split = bytes.indexOf(0xc3) + 1;
  const deltas = [];
  const reply = await readChatReply(makeStream([bytes.slice(0, split), bytes.slice(split)]),
    (delta) => deltas.push(delta));
  assert.deepEqual(deltas, ['Café']);
  assert.deepEqual(reply, saved);
});

test('reports interruption instead of accepting a partial reply', async () => {
  const deltas = [];
  await assert.rejects(readChatReply(makeStream(['{"type":"delta","text":"Partial"}\n']),
    (delta) => deltas.push(delta)), /interrupted/);
  assert.deepEqual(deltas, ['Partial']);
});

test('finishes at the persisted reply and releases the stream', async () => {
  let cancelled = false;
  const stream = new ReadableStream({
    start(controller) {
      controller.enqueue(encoder.encode(JSON.stringify({ type: 'done', message: saved }) + '\n'));
    },
    cancel() { cancelled = true; },
  });
  assert.deepEqual(await readChatReply(stream, () => assert.fail()), saved);
  assert.equal(cancelled, true);
  assert.equal(stream.locked, false);
});

test('rejects a server error or an invalid completion and releases the lock', async () => {
  for (const [frame, expected] of [
    [{ type: 'error', error: 'Try again later.' }, /Try again later/],
    [{ type: 'done', message: { ...saved, role: 'user' } }, /confirm/],
    [{ type: 'delta', text: 42 }, /invalid reply/],
  ]) {
    const stream = makeStream([JSON.stringify(frame) + '\n']);
    await assert.rejects(readChatReply(stream, () => assert.fail()), expected);
    assert.equal(stream.locked, false);
  }
});

test('offers a retry only for a confirmed failure before saving the reply', async () => {
  const frame = { type: 'error', error: 'Response failed.', retryable: true };
  await assert.rejects(readChatReply(makeStream([JSON.stringify(frame)]), () => assert.fail()),
    RetryableChatReplyError);

  const uncertain = { type: 'error', error: 'Could not confirm the reply was saved.', retryable: false };
  await assert.rejects(readChatReply(makeStream([JSON.stringify(uncertain)]), () => assert.fail()),
    (error) => !(error instanceof RetryableChatReplyError) && error.message === uncertain.error);
});

test('limits unfinished frames', async () => {
  await assert.rejects(readChatReply(makeStream(['x'.repeat(1_000_001)]), () => assert.fail()), /too large/);
});

test('aborting a pending reply cancels the reader and releases its lock', async () => {
  let cancelled = false;
  const controller = new AbortController();
  const stream = new ReadableStream({ cancel() { cancelled = true; } });
  const reply = readChatReply(stream, () => assert.fail(), controller.signal);
  controller.abort();
  await assert.rejects(reply, { name: 'AbortError' });
  assert.equal(cancelled, true);
  assert.equal(stream.locked, false);
});

test('stream diagnostic codes use a fixed allowlist and retain retry semantics', async () => {
  for (const [debugCode, expected] of [['CHAT_STREAM_SAVE','CHAT_STREAM_SAVE'], ['CHAT_STREAM_PROVIDER','CHAT_STREAM_PROVIDER'], ['private-message','CHAT_STREAM_FAILED']]) {
    const frame = { type: 'error', error: 'Response failed.', retryable: true, debugCode };
    await assert.rejects(readChatReply(makeStream([JSON.stringify(frame)]), () => assert.fail()),
      error => error instanceof RetryableChatReplyError && error.debugCode === expected);
  }
  await assert.rejects(readChatReply(makeStream(['{"type":"delta","text":"Partial"}\n']), () => {}),
    error => error instanceof ChatReplyDebugError && error.debugCode === 'CHAT_STREAM_INTERRUPTED');
});
