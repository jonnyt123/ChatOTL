import assert from 'node:assert/strict';
import test from 'node:test';
import { normalizeConversationTitle, readRevision } from '../lib/chat/conversation-management.ts';

test('conversation names are bounded and whitespace-normalized without changing meaningful text', () => {
  assert.equal(normalizeConversationTitle('  Café   plans \n 2026  '), 'Café plans 2026');
  for (const title of ['', '  ', 'x'.repeat(101), 'bad\u0000name']) assert.equal(normalizeConversationTitle(title), null);
  assert.equal(normalizeConversationTitle('x'.repeat(100)), 'x'.repeat(100));
});
test('only explicit valid edit and regeneration requests are accepted', () => {
  assert.deepEqual(readRevision('edit','  revised text\n '),{mode:'edit',text:'revised text'});
  assert.deepEqual(readRevision('regenerate',undefined),{mode:'regenerate'});
  for (const [mode,text] of [['edit',' '],['edit','x'.repeat(200001)],['edit',null],['regenerate','injected'],['unknown','text']]) assert.equal(readRevision(mode,text),null);
});
