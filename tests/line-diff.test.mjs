import test from 'node:test';
import assert from 'node:assert/strict';
import { compareFileLines } from '../lib/workspaces/line-diff.ts';

function reconstruct(result, side) {
  return result.lines.filter(line => line[side] !== undefined).map(line => line.text).join('\n');
}

test('aligns changed and inserted lines and preserves exact line numbers', () => {
  const result = compareFileLines('a\nold\nb\nc', 'a\nnew\nb\nextra\nc');
  assert.deepEqual(result.lines, [
    { kind: 'equal', text: 'a', before: 1, after: 1 },
    { kind: 'removed', text: 'old', before: 2 },
    { kind: 'added', text: 'new', after: 2 },
    { kind: 'equal', text: 'b', before: 3, after: 3 },
    { kind: 'added', text: 'extra', after: 4 },
    { kind: 'equal', text: 'c', before: 4, after: 5 },
  ]);
  assert.equal(result.coarse, false);
});

test('empty files, terminal newlines, repeated lines and Unicode reconstruct both sides', () => {
  for (const [a, b] of [['', 'x'], ['x', ''], ['a\n', 'a'], ['x\nx\ny', 'x\ny\nx'], ['😀\n漢字', '😀\né'], ['', '']]) {
    const result = compareFileLines(a, b);
    assert.equal(reconstruct(result, 'before'), a);
    assert.equal(reconstruct(result, 'after'), b);
    for (const side of ['before', 'after']) assert.deepEqual(result.lines.flatMap(line => line[side] === undefined ? [] : [line[side]]), Array.from({ length: result.lines.filter(line => line[side] !== undefined).length }, (_, i) => i + 1));
  }
});

test('large unrelated middles use bounded coarse comparison and retain shared edges', () => {
  const a = ['start', ...Array.from({ length: 600 }, (_, i) => 'old' + i), 'end'].join('\n');
  const b = ['start', ...Array.from({ length: 600 }, (_, i) => 'new' + i), 'end'].join('\n');
  const result = compareFileLines(a, b);
  assert.equal(result.coarse, true);
  assert.equal(result.lines[0].kind, 'equal');
  assert.equal(result.lines.at(-1).kind, 'equal');
  assert.equal(reconstruct(result, 'before'), a);
  assert.equal(reconstruct(result, 'after'), b);
});
