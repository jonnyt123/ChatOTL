/** Local presentation only: never rewrite stored conversation titles or timestamps. */
export type HistoryEntry = { id: string; title: string; updated_at: string };
export type HistoryPeriod = 'today' | 'yesterday' | 'week' | 'older';
export const HISTORY_LABELS: Record<HistoryPeriod, string> = {
  today: 'Today', yesterday: 'Yesterday', week: 'Previous 7 days', older: 'Older',
};

function searchKey(value: string) {
  return value.normalize('NFKD').replace(/\p{M}/gu, '').toLowerCase();
}

export function filterConversationHistory<T extends Pick<HistoryEntry, 'title'>>(entries: readonly T[], query: string): T[] {
  const terms = searchKey(query).trim().split(/\s+/).filter(Boolean);
  if (!terms.length) return [...entries];
  return entries.filter(entry => {
    const title = searchKey(entry.title);
    return terms.every(term => title.includes(term));
  });
}

export function groupConversationHistory<T extends HistoryEntry>(entries: readonly T[], now = new Date()) {
  const midnight = (daysAgo: number) =>
    new Date(now.getFullYear(), now.getMonth(), now.getDate() - daysAgo).getTime();
  const today = midnight(0), yesterday = midnight(1), week = midnight(6);
  const groups: Record<HistoryPeriod, T[]> = { today: [], yesterday: [], week: [], older: [] };
  // Calendar boundaries, rather than fixed 24-hour offsets, handle DST changes.
  const ordered = entries.map(entry => ({ entry, timestamp: Date.parse(entry.updated_at) }))
    .sort((a, b) => (Number.isFinite(b.timestamp) ? b.timestamp : -Infinity) - (Number.isFinite(a.timestamp) ? a.timestamp : -Infinity));
  for (const { entry, timestamp } of ordered) {
    const period = timestamp >= today ? 'today' : timestamp >= yesterday ? 'yesterday' : timestamp >= week ? 'week' : 'older';
    groups[period].push(entry);
  }
  return (Object.keys(groups) as HistoryPeriod[]).filter(period => groups[period].length > 0)
    .map(period => ({ period, label: HISTORY_LABELS[period], entries: groups[period] }));
}
