type RefreshResult = 'active' | 'idle' | 'stop';
type Options = {
  refresh: (signal: AbortSignal) => Promise<RefreshResult>;
  visible: () => boolean;
  schedule?: (callback: () => void, delay: number) => ReturnType<typeof setTimeout>;
  cancel?: (timer: ReturnType<typeof setTimeout>) => void;
};

/** Refresh only while visible; retry transient failures with bounded backoff. */
export function createOverviewPoll({ refresh, visible, schedule = setTimeout, cancel = clearTimeout }: Options) {
  let timer: ReturnType<typeof setTimeout> | undefined;
  let deadline: ReturnType<typeof setTimeout> | undefined;
  let request: AbortController | undefined;
  let disposed = false;
  let failures = 0;
  let active = false;
  function clearTimer() {
    if (timer !== undefined) cancel(timer);
    timer = undefined;
  }
  function queue(delay: number) {
    if (!disposed && visible()) timer = schedule(() => { timer = undefined; void tick(); }, delay);
  }
  async function tick() {
    if (disposed || request || !visible()) return;
    clearTimer();
    const current = new AbortController();
    request = current;
    let rejectAbort: (() => void) | undefined;
    const aborted = new Promise<never>((_, reject) => {
      rejectAbort = () => reject(new Error('Refresh aborted'));
      current.signal.addEventListener('abort', rejectAbort, { once: true });
    });
    deadline = schedule(() => current.abort(), 12_000);
    try {
      // Abort the logical refresh even if a transport never settles on abort.
      // The caller must check the signal before publishing any late data.
      const result = await Promise.race([refresh(current.signal), aborted]);
      if (current.signal.aborted) throw new Error('Refresh aborted');
      failures = 0;
      active = result === 'active';
      if (active) queue(15_000);
    } catch {
      failures++;
      // Active runs keep recovering; initial discovery gets three retries.
      if (active || failures <= 3) queue(Math.min(15_000 * 2 ** (failures - 1), 60_000));
    } finally {
      if (rejectAbort) current.signal.removeEventListener('abort', rejectAbort);
      if (deadline !== undefined) cancel(deadline);
      deadline = undefined;
      request = undefined;
    }
  }
  return {
    wake() {
      if (!visible()) { clearTimer(); return; }
      if (disposed || request) return;
      failures = 0;
      void tick();
    },
    dispose() {
      disposed = true;
      clearTimer();
      if (deadline !== undefined) cancel(deadline);
      request?.abort();
    },
  };
}
