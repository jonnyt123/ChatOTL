import assert from 'node:assert/strict';
import test from 'node:test';
import { compactDiffLines, changedDiffPages, findDiffMatches } from '../lib/workspaces/line-diff-view.ts';

const equal = n => ({ kind: 'equal', text: `line ${n}`, before: n, after: n });
const changed = (kind, text) => ({ kind, text });

test('retains exact changed rows and context while folding leading, middle and trailing unchanged runs', () => {
  const removal = changed('removed', 'old');
  const addition = changed('added', 'new');
  const rows = [...Array.from({ length: 10 }, (_, i) => equal(i + 1)), removal,
    ...Array.from({ length: 10 }, (_, i) => equal(i + 11)), addition,
    ...Array.from({ length: 10 }, (_, i) => equal(i + 21))];
  const result = compactDiffLines(rows);
  assert.deepEqual(result, [{ kind: 'omitted', count: 8 }, equal(9), equal(10), removal,
    equal(11), equal(12), { kind: 'omitted', count: 6 }, equal(19), equal(20), addition,
    equal(21), equal(22), { kind: 'omitted', count: 8 }]);
  assert.equal(result[3], removal);
  assert.equal(result[9], addition);
  assert.equal(rows.length, 32);
});

test('short overlapping context never duplicates or removes a row', () => {
  const rows = [changed('removed', 'a'), equal(1), equal(2), equal(3), changed('added', 'b')];
  assert.deepEqual(compactDiffLines(rows), rows);
});

test('empty, all-changed and entirely unchanged comparisons are represented accurately', () => {
  assert.deepEqual(compactDiffLines([]), []);
  const rows = [changed('removed', 'a'), changed('added', 'b')];
  assert.deepEqual(compactDiffLines(rows), rows);
  assert.deepEqual(compactDiffLines([equal(1), equal(2)]), [{ kind: 'omitted', count: 2 }]);
});

test('jump pages retain every changed row and ignore omitted context', () => {
  const rows = [...Array.from({ length: 200 }, (_, i) => equal(i + 1)), changed('removed', 'before'),
    changed('added', 'after'), ...Array.from({ length: 198 }, (_, i) => equal(i + 201)), changed('added', 'later')];
  assert.deepEqual(changedDiffPages(rows, 200), [{ page: 1, count: 2 }, { page: 2, count: 1 }]);
  assert.deepEqual(changedDiffPages(compactDiffLines(rows), 200), [{ page: 0, count: 3 }]);
  assert.deepEqual(changedDiffPages([equal(1), { kind: 'omitted', count: 100 }], 200), []);
  assert.throws(() => changedDiffPages(rows, 0), RangeError);
});

test('comparison search returns ordered literal matches across pages without modifying rows', () => {
  const rows = [...Array.from({ length: 200 }, (_, i) => equal(i + 1)),
    changed('removed', 'Alpha [token]'), changed('added', 'alpha [token]'),
    { kind: 'omitted', count: 500 }, changed('added', 'different')];
  assert.deepEqual(findDiffMatches(rows, ' ALPHA [TOKEN] '), [200, 201]);
  assert.deepEqual(findDiffMatches(rows, '['), [200, 201]);
  assert.deepEqual(findDiffMatches(rows, ' '), []);
  assert.deepEqual(findDiffMatches(rows, 'nonexistent'), []);
  assert.equal(rows[200].text, 'Alpha [token]');
});
