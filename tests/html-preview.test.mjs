import assert from 'node:assert/strict';
import test from 'node:test';
import { localStylesheetPath, PREVIEW_CSP } from '../lib/workspaces/html-preview.ts';

test('preview CSS resolves only local project files, never remote or non-CSS URLs', () => {
  assert.equal(localStylesheetPath('demo/index.html','theme.css'),'demo/theme.css');
  assert.equal(localStylesheetPath('demo/index.html','../base.css'),'base.css');
  for (const href of ['https://other.test/a.css','//other.test/a.css','data:text/css,x','javascript:foo','theme.css?secret=1','theme.css#x','theme.js','\\evil.css']) {
    assert.equal(localStylesheetPath('demo/index.html',href),null,href);
  }
  for (const rule of ["default-src 'none'","script-src 'none'","connect-src 'none'","form-action 'none'","base-uri 'none'"]) assert.ok(PREVIEW_CSP.includes(rule));
});
