export type RunList<T> = {
  runs: T[];
  runnable: boolean;
  backgroundAvailable: boolean;
  canAdvance: boolean;
  hasProjectFiles: boolean;
};

/** Bound both headers and body decoding without relying on transport cancellation. */
export async function readRunList<T>(workspaceId: string, parent: AbortSignal, request: typeof fetch = fetch, timeoutMs = 10_000): Promise<RunList<T>> {
  const controller = new AbortController();
  let stop: () => void = () => undefined;
  const aborted = new Promise<never>((_, reject) => {
    stop = () => {
      controller.abort();
      reject(new Error('Workspace refresh cancelled or timed out.'));
    };
  });
  const timer = setTimeout(stop, timeoutMs);
  parent.addEventListener('abort', stop, { once: true });
  try {
    if (parent.aborted) stop();
    const pending = (async () => {
      if (controller.signal.aborted) throw new Error('Workspace refresh cancelled.');
      const response = await request('/api/workspaces/runs?workspace=' + encodeURIComponent(workspaceId), {
        signal: controller.signal, cache: 'no-store',
      });
      if (controller.signal.aborted || !response.ok) {
        void response.body?.cancel().catch(() => undefined);
        throw new Error('Could not refresh workspace runs.');
      }
      const result = await response.json() as RunList<T> | null;
      if (controller.signal.aborted || !result || !Array.isArray(result.runs) ||
          !result.runs.every(run => run && typeof run === 'object') ||
          typeof result.runnable !== 'boolean' || typeof result.backgroundAvailable !== 'boolean' ||
          typeof result.canAdvance !== 'boolean' || typeof result.hasProjectFiles !== 'boolean') {
        throw new Error('Invalid workspace run list.');
      }
      return result;
    })();
    return await Promise.race([pending, aborted]);
  } finally {
    clearTimeout(timer);
    parent.removeEventListener('abort', stop);
  }
}
