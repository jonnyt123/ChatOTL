import assert from 'node:assert/strict';
import test from 'node:test';
import { reviewFiles, reviewCounts, filterReviewFiles, reviewEmptyMessage, contentSearchSummary } from '../lib/workspaces/file-review.ts';

const before = [{ path: 'README.md', content: '' }, { path: 'src/old.ts', content: 'old' }, { path: 'same.txt', content: 'same' }];
const after = [{ path: 'README.md', content: 'new' }, { path: 'src/new.ts', content: '' }, { path: 'same.txt', content: 'same' }];

test('classifies empty files, changed files and deleted files without mutating either snapshot', () => {
  const files = reviewFiles(after, before);
  assert.deepEqual(reviewCounts(files), { Added: 1, Updated: 1, Removed: 1, unchanged: 1 });
  assert.equal(files.find(f => f.path === 'README.md').previous, '');
  assert.equal(files.find(f => f.path === 'src/new.ts').content, '');
  assert.deepEqual(files.find(f => f.path === 'src/old.ts'), { path: 'src/old.ts', previous: 'old', change: 'Removed' });
  assert.equal(before.length, 3);
  assert.equal(after.length, 3);
});

test('combines case-insensitive path search with each change filter', () => {
  const files = reviewFiles(after, before);
  const paths = (query, filter) => filterReviewFiles(files, query, filter, true).map(f => f.path);
  assert.deepEqual(paths(' SRC/ ', 'changed'), ['src/new.ts', 'src/old.ts']);
  assert.deepEqual(paths('', 'Added'), ['src/new.ts']);
  assert.deepEqual(paths('', 'Updated'), ['README.md']);
  assert.deepEqual(paths('', 'Removed'), ['src/old.ts']);
  assert.deepEqual(paths('', 'unchanged'), ['same.txt']);
  assert.deepEqual(paths('same', 'changed'), []);
});

test('unknown baseline disables change filters; known empty baseline marks all files added', () => {
  const unknown = reviewFiles(after);
  assert.deepEqual(unknown, after);
  assert.deepEqual(filterReviewFiles(unknown, 'readme', 'Removed', false), [after[0]]);
  assert.equal(reviewCounts(reviewFiles(after, [])).Added, 3);
  assert.deepEqual(reviewCounts(reviewFiles([], before)), { Added: 0, Updated: 0, Removed: 3, unchanged: 0 });
});

test('preserves the existing search empty state and distinguishes status filters', () => {
  assert.equal(reviewEmptyMessage('missing', 'all', true), 'No files match your search.');
  assert.equal(reviewEmptyMessage('missing', 'Removed', true), 'No files match your filters.');
  assert.equal(reviewEmptyMessage('', 'Removed', true), 'No files match your filters.');
  assert.equal(reviewEmptyMessage('missing', 'Removed', false), 'No files match your search.');
  assert.equal(reviewEmptyMessage('', 'all', true), 'No project files in this step.');
});

test('content scope searches selected snapshots, removed and unchanged files correctly', () => {
  const files = reviewFiles([{path:'a.txt',content:'new\nNEEDLE\nneedle'},{path:'same.txt',content:'needle'},{path:'added.txt',content:'needle'}],
    [{path:'a.txt',content:'old needle'},{path:'same.txt',content:'needle'},{path:'gone.txt',content:'needle'}]);
  assert.deepEqual(filterReviewFiles(files,'needle','all',true,'saved').map(f=>f.path),['a.txt','same.txt','added.txt']);
  assert.deepEqual(filterReviewFiles(files,'needle','all',true,'previous').map(f=>f.path),['a.txt','same.txt','gone.txt']);
  assert.deepEqual(filterReviewFiles(files,'needle','changed',true,'previous').map(f=>f.path),['a.txt','gone.txt']);
  assert.deepEqual(contentSearchSummary(files[0],' NEEDLE ','saved',true),{count:2,firstLine:2});
  assert.deepEqual(contentSearchSummary(files[0],'needle','previous',true),{count:1,firstLine:1});
  assert.equal(contentSearchSummary(files[2],'needle','previous',true),null);
  assert.equal(contentSearchSummary(files[0],'needle','path',true),null);
  assert.equal(contentSearchSummary(files[0],' ','saved',true),null);
});
