import assert from 'node:assert/strict';
import test from 'node:test';
import { chatSystemPrompt, DEFAULT_CHAT_SYSTEM_PROMPT, PLAIN_REPLY_GUIDANCE } from '../lib/chat/system-prompt.ts';

test('new chats use plain-language guidance', () => {
  assert.equal(chatSystemPrompt(null), DEFAULT_CHAT_SYSTEM_PROMPT + '\n\n' + PLAIN_REPLY_GUIDANCE);
  assert.equal(chatSystemPrompt('   '), chatSystemPrompt(null));
});

test('existing conversation instructions and plain-language guidance both reach the model', () => {
  const custom = 'Help a team of database engineers. Keep SQL examples precise.';
  assert.equal(chatSystemPrompt(' ' + custom + ' '), custom + '\n\n' + PLAIN_REPLY_GUIDANCE);
  assert.ok(PLAIN_REPLY_GUIDANCE.includes('Match the tone and level of detail the user asks for.'));
});
