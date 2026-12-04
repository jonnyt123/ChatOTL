import assert from 'node:assert/strict';
import test from 'node:test';
import { chatSystemPrompt, CHAT_FORMAT_GUIDANCE, DEFAULT_CHAT_SYSTEM_PROMPT, PLAIN_REPLY_GUIDANCE } from '../lib/chat/system-prompt.ts';

test('new chats use plain-language guidance', () => {
  assert.equal(chatSystemPrompt(null), DEFAULT_CHAT_SYSTEM_PROMPT + '\n\n' + CHAT_FORMAT_GUIDANCE + ' ' + PLAIN_REPLY_GUIDANCE);
  assert.equal(chatSystemPrompt('   '), chatSystemPrompt(null));
});

test('existing conversation instructions and plain-language guidance both reach the model', () => {
  const custom = 'Help a team of database engineers. Keep SQL examples precise.';
  assert.equal(chatSystemPrompt(' ' + custom + ' '), custom + '\n\n' + CHAT_FORMAT_GUIDANCE + ' ' + PLAIN_REPLY_GUIDANCE);
  assert.ok(CHAT_FORMAT_GUIDANCE.includes('follow the current request first'));
  assert.ok(CHAT_FORMAT_GUIDANCE.includes('return just that output'));
  assert.ok(PLAIN_REPLY_GUIDANCE.includes('when the user has no style preference'));
});
