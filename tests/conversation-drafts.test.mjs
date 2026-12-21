import test from 'node:test';
import assert from 'node:assert/strict';
import { conversationDraftKey as key, readConversationDraft as read, writeConversationDraft as write, moveConversationDraft as move, rekeyConversationDrafts } from '../lib/chat/conversation-drafts.ts';
test('unsent drafts are isolated by owner and conversation, including new chats', () => {
  const a=key('owner','a'), b=key('owner','b'), fresh=key('owner',null);
  const drafts=write(write(write({},a,'Alpha'),b,'Beta'),fresh,'New');
  assert.equal(read(drafts,a),'Alpha'); assert.equal(read(drafts,b),'Beta'); assert.equal(read(drafts,fresh),'New');
  assert.equal(read(drafts,key('other','a')),'');
  assert.equal(read(write(drafts,a,''),b),'Beta');
  assert.equal(read(drafts,a),'Alpha');
});
test('new-chat creation transfers text typed during submission without retaining a duplicate', () => {
  const from=key('owner',null), to=key('owner','created');
  const drafts=write({},from,'Next prompt');
  const result=move(drafts,from,to);
  assert.equal(read(result,from),''); assert.equal(read(result,to),'Next prompt');
  assert.equal(move(result,from,to),result);
});

test('drafts created before auth hydration transfer into the resolved account namespace', () => {
  const pending = key(null, null);
  const pendingExisting = key(null, 'existing');
  const drafts = write(write({}, pending, 'Early new-chat draft'), pendingExisting, 'Existing-chat draft');
  const resolved = rekeyConversationDrafts(drafts, null, 'owner');
  assert.equal(read(resolved, key('owner', null)), 'Early new-chat draft');
  assert.equal(read(resolved, key('owner', 'existing')), 'Existing-chat draft');
  assert.equal(read(resolved, pending), '');
  assert.equal(read(rekeyConversationDrafts(resolved, 'owner', 'other'), key('other', null)), '');
});
