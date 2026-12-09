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
