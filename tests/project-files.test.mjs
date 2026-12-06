import assert from 'node:assert/strict';
import test from 'node:test';
import { mergeProjectFiles } from '../lib/workspaces/project-files.ts';

const file = (path, content = '') => ({ path, content });

test('project file changes preserve unchanged files and apply explicit removals', () => {
  const previous = [file('README.md', '# Project'), file('src/index.js', 'old'), file('scratch.txt')];
  const next = mergeProjectFiles(previous, [file('src/index.js', 'new')], ['scratch.txt']);
  assert.deepEqual(next, [file('README.md', '# Project'), file('src/index.js', 'new')]);
  assert.equal(previous[1].content, 'old');
  assert.deepEqual(mergeProjectFiles(undefined), []);
});

test('archive paths reject traversal, absolute paths, reserved names and secrets', () => {
  for (const path of ['../a', '/x', 'C:/x', 'dir\\file', 'dir//file', 'dir/./file', 'nul.txt',
    '.git/config', 'config/.env.local', 'config/.env', 'folder./index.js', 'a/']) {
    assert.throws(() => mergeProjectFiles([], [file(path)]), /Invalid project file path/, path);
  }
  assert.deepEqual(mergeProjectFiles([], [file('.env.example', 'SERVICE_URL=')]), [file('.env.example', 'SERVICE_URL=')]);
});

test('archive rejects collisions, file and folder conflicts, and excess data', () => {
  assert.throws(() => mergeProjectFiles([file('README.md')], [file('readme.MD')]), /archive limits/);
  assert.throws(() => mergeProjectFiles([file('src')], [file('src/index.js')]), /Conflicting project file paths/);
  assert.throws(() => mergeProjectFiles([], [file('src/index.js')], ['src/index.js']), /Conflicting project file changes/);
  assert.throws(() => mergeProjectFiles([], [file('large.txt', '😀'.repeat(6_001))]), /Invalid project file content/);
  assert.throws(() => mergeProjectFiles([], [file('a', 'x'.repeat(24_000)), file('b', 'x'.repeat(24_000)), file('c', 'x'.repeat(24_000))]), /archive limits/);
});

test('portable removals reject duplicates and case-ambiguous changes without altering the snapshot', () => {
  const previous = [file('README.md', 'original')];
  for (const [changed, removed] of [
    [[], ['readme.md']],
    [[], ['README.md', 'README.md']],
    [[], ['README.md', 'readme.md']],
    [[file('readme.md', 'new')], ['README.md']],
  ]) assert.throws(() => mergeProjectFiles(previous, changed, removed), /Conflicting project file changes/);
  assert.deepEqual(previous, [file('README.md', 'original')]);
  assert.deepEqual(mergeProjectFiles(previous, [], ['README.md']), []);
});
