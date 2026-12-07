export const AUTH_STARTUP_TIMEOUT_MS = 5000;

/** Bound UI startup without letting a stale request navigate after recovery. */
export function startAuthSessionCheck(
  check: () => Promise<boolean>,
  onAuthenticated: () => void,
  onRecover: () => void,
  timeoutMs = AUTH_STARTUP_TIMEOUT_MS,
): () => void {
  let settled = false;
  function finish(callback: () => void) {
    if (settled) return;
    settled = true;
    clearTimeout(timer);
    callback();
  }
  const timer = setTimeout(() => finish(onRecover), timeoutMs);
  void Promise.resolve().then(check).then(
    authenticated => finish(authenticated ? onAuthenticated : onRecover),
    () => finish(onRecover),
  );
  return () => {
    settled = true;
    clearTimeout(timer);
  };
}
