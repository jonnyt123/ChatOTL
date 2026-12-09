type Options<T> = {
  onSuccess: (documents: T[]) => void;
  onFailure: () => void;
  request?: typeof fetch;
  timeoutMs?: number;
};

/** Complete once, even when a stalled response does not honor cancellation. */
export function loadSavedFiles<T>({ onSuccess, onFailure, request = fetch, timeoutMs = 10_000 }: Options<T>) {
  const controller = new AbortController();
  let finished = false;
  function finish(deliver: () => void) {
    if (finished) return;
    finished = true;
    clearTimeout(timer);
    deliver();
  }
  const timer = setTimeout(() => {
    controller.abort();
    finish(onFailure);
  }, timeoutMs);
  void (async () => {
    try {
      const response = await request('/api/files', { cache: 'no-store', signal: controller.signal });
      if (!response.ok) throw new Error('File list unavailable.');
      const data = await response.json();
      if (!Array.isArray(data?.documents)) throw new Error('Invalid file list.');
      finish(() => onSuccess(data.documents as T[]));
    } catch {
      finish(onFailure);
    }
  })();
  return () => {
    finished = true;
    clearTimeout(timer);
    controller.abort();
  };
}
