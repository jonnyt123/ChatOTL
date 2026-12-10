import assert from 'node:assert/strict';
import test from 'node:test';
import { mergeProjectFiles, projectFileCapacity, editProjectFile, applyProjectFileOperation, readProjectRevisionOperation, planProjectFileCopy, selectProjectFiles } from '../lib/workspaces/project-files.ts';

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

test('capacity counts UTF-8 bytes and the current snapshot rather than removed files', () => {
  const previous = [file('README.md', '😀é'), file('remove.txt', 'old')];
  const current = mergeProjectFiles(previous, [file('README.md', '😀')], ['remove.txt']);
  assert.deepEqual(projectFileCapacity(current), {
    filesUsed: 1, bytesUsed: 4, maxFiles: 24, maxFileBytes: 24000,
    maxTotalBytes: 60000, remainingFiles: 23, remainingBytes: 59996,
  });
  assert.equal(projectFileCapacity(previous).bytesUsed, 9);
  assert.equal(projectFileCapacity([]).remainingBytes, 60000);
});

test('manual file revisions preserve prior versions and enforce existing limits', () => {
  const original = [file('README.md', 'old'), file('src/index.js', 'original')];
  const revised = editProjectFile(original, 'src/index.js', 'edited');
  assert.deepEqual(revised, [file('README.md', 'old'), file('src/index.js', 'edited')]);
  assert.equal(original[1].content, 'original');
  for (const [path, content] of [['src/INDEX.js','new'], ['src/index.js','original'], ['../bad','new'], ['src/index.js','😀'.repeat(6001)]]) {
    assert.throws(() => editProjectFile(original, path, content));
  }
});

test('file lifecycle creates, renames, deletes and rejects overwrites atomically', () => {
  const base = [file('README.md','old'), file('src/a.js','code')];
  const created = applyProjectFileOperation(base, {action:'create',path:'new.txt',content:''});
  const renamed = applyProjectFileOperation(created,{action:'rename',path:'src/a.js',newPath:'src/A.js'});
  assert.equal(renamed.find(f=>f.path==='src/A.js').content,'code');
  const deleted = applyProjectFileOperation(renamed,{action:'delete',path:'new.txt'});
  assert.equal(deleted.length,2);
  assert.equal(base[1].path,'src/a.js');
  for(const op of [{action:'create',path:'readme.md',content:''},{action:'rename',path:'src/a.js',newPath:'README.md'},{action:'delete',path:'unknown'},{action:'create',path:'src',content:''},{action:'rename',path:'src/a.js',newPath:'../x'}]) assert.throws(()=>applyProjectFileOperation(base,op));
  assert.deepEqual(readProjectRevisionOperation({path:'README.md',content:'x'}),{action:'edit',path:'README.md',content:'x'});
  assert.deepEqual(readProjectRevisionOperation({action:'restore',restoreStep:1}),{action:'restore',restoreStep:1});
  assert.throws(()=>readProjectRevisionOperation({action:'restore',restoreStep:0}));
});

test('copy and single-file restore create a new version without changing the source snapshot', () => {
  const source = file('src/a.js', '😀 original');
  const current = [source, file('README.md','keep')];
  const copy = planProjectFileCopy(current, source, ' src/b.js ');
  assert.deepEqual(copy,{action:'create',path:'src/b.js',content:source.content});
  assert.equal(applyProjectFileOperation(current,copy).find(f=>f.path==='src/b.js').content,source.content);
  assert.equal(current.length,2);
  const restored = planProjectFileCopy([current[1]], source, source.path);
  assert.deepEqual(applyProjectFileOperation([current[1]],restored), [current[1],source]);
  for (const dest of ['SRC/A.JS','../escape','.env','src','README.md']) assert.throws(()=>planProjectFileCopy(current,source,dest));
  assert.throws(()=>planProjectFileCopy([file('a','x'.repeat(24000)),file('b','x'.repeat(24000))],file('old','x'.repeat(12001)),'c'),/archive limits/);
});

test('selective export only accepts distinct exact validated saved paths', () => {
  const snapshot = [file('README.md','keep'),file('src/index.js','😀 source'),file('src/style.css','style')];
  assert.deepEqual(selectProjectFiles(snapshot,['src/index.js','README.md']),[snapshot[0],snapshot[1]]);
  for (const paths of [[],['README.md','README.md'],['readme.md'],['removed.txt'],['../escape'],['.env']]) {
    assert.throws(()=>selectProjectFiles(snapshot,paths));
  }
  assert.throws(()=>selectProjectFiles([...snapshot,file('../escape')],['README.md']));
  assert.equal(snapshot.length,3);
});

test('bulk UTF-8 import is atomic, validates paths and never overwrites existing files', () => {
  const previous = [file('README.md','keep')];
  const files = [file('notes.txt','😀 imported'),file('config.json','{}')];
  const operation = readProjectRevisionOperation({action:'import',files});
  assert.deepEqual(applyProjectFileOperation(previous,operation),[files[1],files[0],previous[0]]);
  assert.deepEqual(previous,[file('README.md','keep')]);
  for (const invalid of [[],[file('readme.md')],[file('a'),file('A')],[file('../escape')],[file('.env')],[file('a','x\0y')],[file('large','😀'.repeat(6001))],[file('a','x'.repeat(24000)),file('b','x'.repeat(24000)),file('c','x'.repeat(24000))],[file('folder'),file('folder/child')]]) {
    assert.throws(()=>applyProjectFileOperation(previous,readProjectRevisionOperation({action:'import',files:invalid})));
  }
  assert.deepEqual(previous,[file('README.md','keep')]);
});
