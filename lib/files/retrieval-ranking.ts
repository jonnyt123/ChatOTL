export type RetrievalChunk = { document_id: string; chunk_index: number; content: string };
export const RETRIEVAL_CANDIDATES = 48;
export const RETRIEVAL_LIMIT = 10;
const STOP = new Set('a an and are as at be by can could did do does for from had has have how i in is it its me of on or please should that the their this to was were what when where which who why will with would you your'.split(' '));

function words(text: string): string[] {
  return text.normalize('NFKC').toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];
}

/** Rank only already-authorized candidates. Unique query terms, not repetition,
 * drive relevance; equal scores are resolved reproducibly. */
export function rankFileChunks<T extends RetrievalChunk>(rows: readonly T[], question: string, documentIds: readonly string[], limit = RETRIEVAL_LIMIT): T[] {
  const order = new Map(documentIds.map((id, index) => [id, index]));
  const seen = new Set<string>();
  const candidates = rows.filter(row => {
    if (!order.has(row.document_id)) return false;
    const key = JSON.stringify([row.document_id, row.chunk_index]);
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
  const terms = [...new Set(words(question).filter(word => !STOP.has(word)))].slice(0, 32);
  const tokenSets = candidates.map(row => new Set(words(row.content)));
  const weights = terms.map(term => 1 + Math.log((candidates.length + 1) / (1 + tokenSets.filter(set => set.has(term)).length)));
  const ranked = candidates.map((row, index) => ({ row, score: terms.reduce((sum, term, i) => sum + (tokenSets[index].has(term) ? weights[i] : 0), 0) }));
  const tie = (a: T, b: T) => (order.get(a.document_id)! - order.get(b.document_id)!) || a.chunk_index - b.chunk_index;
  ranked.sort((a, b) => b.score - a.score || tie(a.row, b.row));
  if (ranked.some(item => item.score > 0)) return ranked.slice(0, limit).map(item => item.row);
  // No lexical signal: round-robin across attached files, starting at the first chunk.
  const groups = new Map(documentIds.map(id => [id, [] as T[]]));
  for (const row of candidates) groups.get(row.document_id)!.push(row);
  for (const group of groups.values()) group.sort((a, b) => a.chunk_index - b.chunk_index);
  const result: T[] = [];
  for (let offset = 0; result.length < limit; offset++) {
    let found = false;
    for (const group of groups.values()) {
      if (offset >= group.length) continue;
      found = true;
      result.push(group[offset]);
      if (result.length === limit) break;
    }
    if (!found) break;
  }
  return result;
}
