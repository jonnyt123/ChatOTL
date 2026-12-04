import assert from 'node:assert/strict';
import test from 'node:test';
import { checkRequiredProjectFiles, MAX_PROJECT_FILES, readRequiredProjectFiles } from '../lib/workspaces/project-files.ts';

test('required file paths follow the same limits and portable path rules as generated files', () => {
  assert.deepEqual(readRequiredProjectFiles(['README.md', 'src/index.ts']), ['README.md', 'src/index.ts']);
  assert.deepEqual(readRequiredProjectFiles([]), []);
  assert.throws(() => readRequiredProjectFiles('README.md'));
  assert.throws(() => readRequiredProjectFiles(['../README.md']));
  assert.throws(() => readRequiredProjectFiles(['README.md', 'readme.md']));
  assert.throws(() => readRequiredProjectFiles(Array.from({ length: MAX_PROJECT_FILES + 1 }, (_, index) => index + '.md')));
});

test('deliverable checks distinguish exact paths, whitespace-only files, and absent files', () => {
  assert.deepEqual(checkRequiredProjectFiles(['README.md', 'src/index.ts', 'summary.md'], [
    { path: 'README.md', content: '# Project' },
    { path: 'src/index.ts', content: ' \n\t ' },
    { path: 'Summary.md', content: 'Wrong capitalization' },
  ]), [
    { path: 'README.md', status: 'present' },
    { path: 'src/index.ts', status: 'empty' },
    { path: 'summary.md', status: 'missing' },
  ]);
});
