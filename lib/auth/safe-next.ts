/** Validate post-authentication navigation for both browser and server callers.
 *
 * Checking only startsWith('/') is not sufficient: WHATWG URLs treat
 * backslashes as slashes on special schemes, and encoded dot-segments can
 * normalize into a protocol-relative // destination.
 */
const SAFE_BASE_ORIGIN = 'https://chatotl.invalid';
const FORBIDDEN = /[\\\x00-\x20\x7f]/;

export function safeAuthNext(value: string | null | undefined): string {
  if (!value || !value.startsWith('/') || FORBIDDEN.test(value)) return '/chat';

  try {
    const next = new URL(value, SAFE_BASE_ORIGIN);
    if (
      next.origin !== SAFE_BASE_ORIGIN ||
      !next.pathname.startsWith('/') ||
      next.pathname.startsWith('//') ||
      next.pathname.includes('\\')
    ) {
      return '/chat';
    }
    return next.pathname + next.search + next.hash;
  } catch {
    return '/chat';
  }
}
