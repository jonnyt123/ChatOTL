export type SavedChatReply = {
  id: string;
  role: 'assistant';
  content: string;
  created_at: string;
  model?: string | null;
  metadata?: unknown;
};

export class ChatReplyDebugError extends Error {
  readonly debugCode: 'CHAT_STREAM_PROVIDER' | 'CHAT_STREAM_SAVE' | 'CHAT_STREAM_INTERRUPTED' | 'CHAT_STREAM_INVALID' | 'CHAT_STREAM_FAILED';
  constructor(message: string, debugCode: ChatReplyDebugError['debugCode']) { super(message); this.debugCode = debugCode; }
}
export class RetryableChatReplyError extends ChatReplyDebugError {
  constructor(message: string, debugCode: ChatReplyDebugError['debugCode'] = 'CHAT_STREAM_FAILED') { super(message, debugCode); }
}

const MAX_FRAME_LENGTH = 1_000_000;

function parseFrame(line: string): Record<string, unknown> {
  let frame: unknown;
  try {
    frame = JSON.parse(line);
  } catch {
    throw new Error('ChatOTL sent an unreadable reply. Please try again.');
  }
  if (!frame || typeof frame !== 'object' || Array.isArray(frame)) {
    throw new Error('ChatOTL sent an invalid reply. Please try again.');
  }
  return frame as Record<string, unknown>;
}

function isSavedReply(value: unknown): value is SavedChatReply {
  if (!value || typeof value !== 'object') return false;
  const reply = value as Record<string, unknown>;
  return typeof reply.id === 'string' && reply.id.length > 0 &&
    reply.role === 'assistant' && typeof reply.content === 'string' &&
    typeof reply.created_at === 'string' &&
    (reply.model === undefined || reply.model === null || typeof reply.model === 'string');
}

export async function readChatReply(
  stream: ReadableStream<Uint8Array>,
  onDelta: (delta: string) => void,
  signal?: AbortSignal,
): Promise<SavedChatReply> {
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  let pending = '';
  const cancel = () => { void reader.cancel().catch(() => undefined); };
  signal?.addEventListener('abort', cancel, { once: true });

  try {
    signal?.throwIfAborted();
    while (true) {
      const { value, done } = await reader.read();
      signal?.throwIfAborted();
      pending += decoder.decode(value, { stream: !done });
      const lines = pending.split('\n');
      pending = done ? '' : (lines.pop() ?? '');
      if (pending.length > MAX_FRAME_LENGTH) {
        throw new Error('ChatOTL sent a reply that was too large.');
      }

      for (const line of lines) {
        if (line.length > MAX_FRAME_LENGTH) {
          throw new Error('ChatOTL sent a reply that was too large.');
        }
        if (!line.trim()) continue;
        const frame = parseFrame(line);
        switch (frame.type) {
          case 'delta':
            if (typeof frame.text !== 'string') {
              throw new Error('ChatOTL sent an invalid reply. Please try again.');
            }
            if (frame.text) onDelta(frame.text);
            break;
          case 'done':
            if (isSavedReply(frame.message)) return frame.message;
            throw new Error('ChatOTL could not confirm the reply was saved.');
          case 'error': {
            const message = typeof frame.error === 'string' && frame.error
              ? frame.error
              : 'AI response failed. Please try again.';
            const code = frame.debugCode === 'CHAT_STREAM_PROVIDER' || frame.debugCode === 'CHAT_STREAM_SAVE' ? frame.debugCode : 'CHAT_STREAM_FAILED';
            throw frame.retryable === true ? new RetryableChatReplyError(message, code) : new ChatReplyDebugError(message, code);
          }
          default:
            throw new Error('ChatOTL sent an invalid reply. Please try again.');
        }
      }
      if (done) throw new ChatReplyDebugError('The reply was interrupted before it could be confirmed.', 'CHAT_STREAM_INTERRUPTED');
    }
  } finally {
    signal?.removeEventListener('abort', cancel);
    if (signal?.aborted) cancel();
    else await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}
