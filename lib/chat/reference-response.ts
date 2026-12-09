/** Bounded reference-provider bodies; cancellation must never delay a reply. */
export function discardReferenceBody(response: Response | null | undefined) {
  void response?.body?.cancel().catch(() => undefined);
}

export async function readReferenceText(response: Response, limit: number, signal: AbortSignal, truncate = false) {
  if (!response.body) {
    signal.throwIfAborted();
    return '';
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let count = 0;
  let result = '';
  let cancelling = false;
  const cancel = () => {
    if (cancelling) return;
    cancelling = true;
    void reader.cancel().catch(() => undefined);
  };
  signal.addEventListener('abort', cancel, { once: true });
  try {
    signal.throwIfAborted();
    while (true) {
      const { value, done } = await reader.read();
      signal.throwIfAborted();
      if (done) return result + decoder.decode();
      const remaining = limit - count;
      if (value.byteLength > remaining) {
        if (!truncate) throw new Error('Plugin response was too large.');
        return result + decoder.decode(value.subarray(0, remaining));
      }
      count += value.byteLength;
      result += decoder.decode(value, { stream: true });
    }
  } finally {
    signal.removeEventListener('abort', cancel);
    cancel();
    reader.releaseLock();
  }
}
