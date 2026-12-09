export type DiffLine = { kind: 'equal' | 'removed' | 'added'; text: string; before?: number; after?: number };
const MAX_CELLS = 250_000;

/** Bounded line comparison; common edges remain exact even for large changes. */
export function compareFileLines(previous: string, current: string): { lines: DiffLine[]; coarse: boolean } {
  const a = previous === '' ? [] : previous.split('\n');
  const b = current === '' ? [] : current.split('\n');
  const lines: DiffLine[] = [];
  let i = 0, j = 0;
  const equal = () => { lines.push({ kind: 'equal', text: a[i], before: ++i, after: ++j }); };
  const remove = () => { lines.push({ kind: 'removed', text: a[i], before: ++i }); };
  const add = () => { lines.push({ kind: 'added', text: b[j], after: ++j }); };
  while (i < a.length && j < b.length && a[i] === b[j]) equal();
  let endA = a.length, endB = b.length;
  while (endA > i && endB > j && a[endA - 1] === b[endB - 1]) { endA--; endB--; }
  const n = endA - i, m = endB - j;
  const coarse = n > 0 && m > 0 && (n + 1) * (m + 1) > MAX_CELLS;
  if (coarse || !n || !m) {
    while (i < endA) remove();
    while (j < endB) add();
  } else {
    const width = m + 1;
    const table = new Uint32Array((n + 1) * width);
    const offsetA = i, offsetB = j;
    for (let x = n - 1; x >= 0; x--) {
      for (let y = m - 1; y >= 0; y--) {
        table[x * width + y] = a[offsetA + x] === b[offsetB + y]
          ? table[(x + 1) * width + y + 1] + 1
          : Math.max(table[(x + 1) * width + y], table[x * width + y + 1]);
      }
    }
    while (i < endA && j < endB) {
      const x = i - offsetA, y = j - offsetB;
      if (a[i] === b[j]) equal();
      else if (table[(x + 1) * width + y] >= table[x * width + y + 1]) remove();
      else add();
    }
    while (i < endA) remove();
    while (j < endB) add();
  }
  while (i < a.length && j < b.length) equal();
  return { lines, coarse };
}
