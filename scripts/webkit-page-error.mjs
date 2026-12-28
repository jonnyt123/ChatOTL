export function isExpectedWebKitPrefetchCancellation(message, origin) {
  const suffix = ' due to access control checks.';
  if (typeof message !== 'string' || !message.endsWith(suffix)) return false;
  const originalUrl = message.slice(0, -suffix.length);
  const requestPath = originalUrl.startsWith('/') ? originalUrl.slice(1) : originalUrl;
  try {
    const cancelled = new URL('http://' + requestPath);
    return cancelled.origin === origin && cancelled.searchParams.has('_rsc');
  } catch {
    return false;
  }
}
