export type OmittedLines = { kind: 'omitted'; count: number };

/** Keep every changed row and up to two context rows on each side of a change. */
export function compactDiffLines<T extends { kind: 'equal' | 'removed' | 'added' }>(lines: readonly T[]): (T | OmittedLines)[] {
  const result: (T | OmittedLines)[] = [];
  const context = 2;
  for (let start = 0; start < lines.length;) {
    if (lines[start].kind !== 'equal') {
      result.push(lines[start++]);
      continue;
    }
    let end = start + 1;
    while (end < lines.length && lines[end].kind === 'equal') end++;
    const left = start > 0 ? Math.min(context, end - start) : 0;
    const right = end < lines.length ? Math.min(context, end - start - left) : 0;
    for (let i = start; i < start + left; i++) result.push(lines[i]);
    const omitted = end - start - left - right;
    if (omitted > 0) result.push({ kind: 'omitted', count: omitted });
    for (let i = end - right; i < end; i++) result.push(lines[i]);
    start = end;
  }
  return result;
}

/** Count actual changed rows by displayed page; omitted context is not a change. */
export function changedDiffPages(lines: readonly { kind: 'equal' | 'removed' | 'added' | 'omitted' }[], pageSize: number): { page: number; count: number }[] {
  if (!Number.isSafeInteger(pageSize) || pageSize < 1) throw new RangeError('Invalid comparison page size');
  const counts = new Map<number, number>();
  lines.forEach((line, index) => {
    if (line.kind !== 'added' && line.kind !== 'removed') return;
    const page = Math.floor(index / pageSize);
    counts.set(page, (counts.get(page) ?? 0) + 1);
  });
  return [...counts].map(([page, count]) => ({ page, count }));
}

/** Search the displayed rows only; folded unchanged lines remain omitted. */
export function findDiffMatches(lines: readonly ({ kind: 'omitted' } | { kind: 'equal' | 'removed' | 'added'; text: string })[], query: string, changedOnly = false): number[] {
  const needle = query.trim().toLocaleLowerCase();
  if (!needle) return [];
  const matches: number[] = [];
  lines.forEach((line, index) => {
    if (line.kind !== 'omitted' && (!changedOnly || line.kind !== 'equal') && line.text.toLocaleLowerCase().includes(needle)) matches.push(index);
  });
  return matches;
}

/** Contiguous changed rows form one change group, even across page boundaries. */
export function diffChangeGroups(lines: readonly { kind: 'equal' | 'removed' | 'added' | 'omitted' }[]): { start: number; end: number }[] {
  const groups: { start: number; end: number }[] = [];
  for (let index = 0; index < lines.length; index++) {
    if (lines[index].kind !== 'added' && lines[index].kind !== 'removed') continue;
    const last = groups.at(-1);
    if (last && last.end === index - 1) last.end = index;
    else groups.push({ start: index, end: index });
  }
  return groups;
}

/** Navigate between change groups without requiring the user to enter search text. */
export function nextDiffChange(groups: readonly { start: number; end: number }[], anchor: number, direction: -1 | 1): number | null {
  if (!groups.length) return null;
  if (direction === 1) return (groups.find(group => group.start > anchor) ?? groups[0]).start;
  for (let i = groups.length - 1; i >= 0; i--) {
    if (groups[i].end < anchor) return groups[i].start;
  }
  return groups[groups.length - 1].start;
}

/** Locate an exact original or saved line number, never an approximate row. */
export function findDiffLine(lines: readonly ({ kind: 'omitted' } | { kind: 'equal' | 'removed' | 'added'; before?: number; after?: number })[], side: 'before' | 'after', input: string): number | null {
  const value = input.trim();
  if (!/^[0-9]+$/.test(value)) return null;
  const number = Number(value);
  if (!Number.isSafeInteger(number) || number < 1) return null;
  const index = lines.findIndex(line => line.kind !== 'omitted' && line[side] === number);
  return index < 0 ? null : index;
}
