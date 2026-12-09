import assert from 'node:assert/strict';
import test from 'node:test';
import { performance } from 'node:perf_hooks';
import { rankFileChunks, RETRIEVAL_CANDIDATES, RETRIEVAL_LIMIT } from '../lib/files/retrieval-ranking.ts';

// Synthetic candidate windows, not measured database FTS results. All rows are
// already authorized and passed to the production ranking implementation.
function fixture(index, position) {
  const ids = ['a', 'b', 'c', 'd'];
  const question = `delivery invoice reference${index}`;
  const rows = Array.from({ length: 64 }, (_, i) => ({
    document_id: ids[i % 4], chunk_index: Math.floor(i / 4),
    content: `delivery invoice historical entry ${i} ` + 'standard notes '.repeat(80),
  }));
  rows[position].content = `delivery invoice reference${index} actual answer ${index}`;
  return { ids, question, rows, target: rows[position] };
}

function benchmark() {
  const cases = Array.from({ length: 120 }, (_, i) => fixture(i, i % 64));
  let oldHits = 0, hits = 0, coverage = 0, oldChars = 0, chars = 0;
  const timings = [];
  for (const { ids, question, rows, target } of cases) {
    const old = rows.slice(0, RETRIEVAL_LIMIT);
    const candidates = rows.slice(0, RETRIEVAL_CANDIDATES);
    coverage += Number(candidates.includes(target));
    const start = performance.now();
    const ranked = rankFileChunks(candidates, question, ids);
    timings.push(performance.now() - start);
    oldHits += Number(old.includes(target)); hits += Number(ranked.includes(target));
    oldChars += old.reduce((n, r) => n + r.content.length, 0);
    chars += ranked.reduce((n, r) => n + r.content.length, 0);
    assert.equal(ranked.length, RETRIEVAL_LIMIT);
    if (candidates.includes(target)) assert.equal(ranked[0], target);
  }
  timings.sort((a, b) => a - b);
  return { cases: cases.length, oldHits, hits, coverage, oldChars, chars,
    medianMs: timings[Math.floor(timings.length / 2)], p95Ms: timings[Math.ceil(timings.length * .95) - 1] };
}

test('bounded ranking recovers relevant in-window candidates and exposes the window ceiling', () => {
  const result = benchmark();
  assert.deepEqual([result.cases, result.oldHits, result.coverage, result.hits], [120, 20, 96, 96]);
  assert.ok(result.chars <= result.oldChars);
  console.log('Synthetic retrieval benchmark:', JSON.stringify(result));
});

test('no-match fallback covers all eight files with the unchanged context cap', () => {
  const ids = Array.from({ length: 8 }, (_, i) => `file${i}`);
  const rows = Array.from({ length: 48 }, (_, i) => ({ document_id: ids[i % 8], chunk_index: Math.floor(i / 8), content: 'unrelated text' }));
  const ranked = rankFileChunks(rows, 'unknown', ids);
  assert.equal(ranked.length, 10);
  assert.deepEqual(ranked.slice(0, 8).map(r => r.document_id), ids);
});
