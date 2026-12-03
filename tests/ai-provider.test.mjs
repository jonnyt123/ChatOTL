import assert from 'node:assert/strict';
import { test } from 'node:test';
import { OpenAICompatibleProvider } from '../lib/ai/providers.ts';

const provider = new OpenAICompatibleProvider({
  apiKey: 'test-key',
  baseUrl: 'https://provider.example',
  defaultModel: 'test-model',
});
const input = { messages: [{ role: 'user', content: 'Hello' }] };

async function collect(stream) {
  const tokens = [];
  for await (const token of stream) tokens.push(token);
  return tokens;
}

function streamResponse(chunks) {
  return new Response(new ReadableStream({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(chunk);
      controller.close();
    },
  }));
}

test('stream preserves split UTF-8 and the last frame without a newline', async (t) => {
  const encoder = new TextEncoder();
  const bytes = encoder.encode('data: {"choices":[{"delta":{"content":"é"}}]}\r\ndata: {"choices":[{"delta":{"content":"last"},"finish_reason":"stop"}]}');
  const split = bytes.indexOf(0xc3) + 1;
  t.mock.method(globalThis, 'fetch', async () => streamResponse([bytes.slice(0, split), bytes.slice(split)]));
  assert.deepEqual(await collect(provider.streamChatCompletion(input)), ['é', 'last']);
});

test('stream stops at DONE and rejects provider error frames', async (t) => {
  const encoder = new TextEncoder();
  const fetch = t.mock.method(globalThis, 'fetch', async () => streamResponse([
    encoder.encode('data: [DONE]\n\ndata: {"error":{"message":"ignored"}}\n\n'),
  ]));
  assert.deepEqual(await collect(provider.streamChatCompletion(input)), []);
  fetch.mock.mockImplementation(async () => streamResponse([
    encoder.encode('data: {"error":{"message":"private provider detail"}}\n\n'),
  ]));
  await assert.rejects(collect(provider.streamChatCompletion(input)), {
    message: 'AI provider reported a streaming error.',
  });
});

test('non-streaming failures keep raw provider details out of the error', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => new Response('private provider detail', { status: 401 }));
  await assert.rejects(provider.createChatCompletion(input), {
    message: 'AI provider request failed (HTTP 401).',
  });
});

test('caller cancellation reaches the provider request', async (t) => {
  t.mock.method(globalThis, 'fetch', async (_url, options) => {
    options.signal.throwIfAborted();
    assert.fail('Expected the provider request to be cancelled');
  });
  const controller = new AbortController();
  controller.abort();
  await assert.rejects(provider.createChatCompletion({ ...input, signal: controller.signal }), {
    name: 'AbortError',
  });
});

test('rejects an upstream disconnect after partial text', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => streamResponse([
    new TextEncoder().encode('data: {"choices":[{"delta":{"content":"Hello! How can I"},"finish_reason":null}]}\n\n'),
  ]));
  await assert.rejects(collect(provider.streamChatCompletion(input)), /ended before confirming completion/);
});

test('rejects a reply that hits the provider output limit', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => streamResponse([
    new TextEncoder().encode('data: {"choices":[{"delta":{"content":"Partial reply"},"finish_reason":"length"}]}\n\ndata: [DONE]\n\n'),
  ]));
  await assert.rejects(collect(provider.streamChatCompletion(input)), /ended the reply before it was complete/);
});

test('accepts a complete fragmented greeting with the provider end marker', async (t) => {
  const parts = ['Hello', '! How', ' can I', ' help you today?'];
  const sse = parts.map((content) => 'data: ' + JSON.stringify({
    choices: [{ delta: { content }, finish_reason: null }],
  }) + '\r\n\r\n').join('') + 'data: [DONE]\r\n\r\n';
  const bytes = new TextEncoder().encode(sse);
  const chunks = [];
  for (let offset = 0; offset < bytes.length; offset += 7) chunks.push(bytes.slice(offset, offset + 7));
  t.mock.method(globalThis, 'fetch', async () => streamResponse(chunks));
  assert.equal((await collect(provider.streamChatCompletion(input))).join(''), 'Hello! How can I help you today?');
});
