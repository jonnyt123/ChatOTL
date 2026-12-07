/** Only bypass session initialization for clearly anonymous account-entry visits.
 * A callback URL or any cookie keeps the normal Supabase validation path.
 */
export function isCookieFreeAccountEntry(cookieHeader: string, search: string, hash: string): boolean {
  if (cookieHeader.trim() || hash) return false;
  const params = new URLSearchParams(search);
  for (const key of params.keys()) {
    if (key !== 'mode' && key !== 'next' && !key.startsWith('utm_')) return false;
  }
  return true;
}
