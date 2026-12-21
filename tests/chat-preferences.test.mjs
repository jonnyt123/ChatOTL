import assert from 'node:assert/strict';
import test from 'node:test';
import { readChatPreferences } from '../lib/chat/preferences.ts';

function clientWith(results) {
  const selected = [];
  return {
    selected,
    client: {
      from(table) {
        assert.equal(table, 'user_settings');
        return {
          select(columns) {
            selected.push(columns);
            return {
              eq(column, value) {
                assert.equal(column, 'user_id');
                assert.equal(value, 'user-1');
                return {
                  maybeSingle() {
                    return Promise.resolve(results.shift());
                  },
                };
              },
            };
          },
        };
      },
    },
  };
}

test('reads the current chat preferences including auto-read', async () => {
  const fake = clientWith([{ data: { system_instructions: 'Be concise', chat_idea_buttons: false, auto_read_responses: true }, error: null }]);
  const result = await readChatPreferences(fake.client, 'user-1');
  assert.equal(result.data.auto_read_responses, true);
  assert.equal(result.ideaButtonsAvailable, true);
  assert.equal(result.autoReadResponsesAvailable, true);
  assert.deepEqual(fake.selected, ['system_instructions,chat_idea_buttons,auto_read_responses']);
});

test('falls back when only the auto-read migration is missing', async () => {
  const missingColumn = { data: null, error: { code: '42703', message: 'column user_settings.auto_read_responses does not exist' } };
  const fake = clientWith([missingColumn, { data: { system_instructions: '', chat_idea_buttons: true }, error: null }]);
  const result = await readChatPreferences(fake.client, 'user-1');
  assert.equal(result.error, null);
  assert.equal(result.data.auto_read_responses, false);
  assert.equal(result.ideaButtonsAvailable, true);
  assert.equal(result.autoReadResponsesAvailable, false);
  assert.equal(fake.selected.length, 2);
});

test('falls back to legacy instructions when both preference migrations are missing', async () => {
  const missing = { data: null, error: { code: '42703', message: 'column is missing' } };
  const fake = clientWith([missing, missing, { data: { system_instructions: 'Be direct' }, error: null }]);
  const result = await readChatPreferences(fake.client, 'user-1');
  assert.equal(result.data.system_instructions, 'Be direct');
  assert.equal(result.data.chat_idea_buttons, true);
  assert.equal(result.data.auto_read_responses, false);
  assert.equal(result.ideaButtonsAvailable, false);
  assert.equal(result.autoReadResponsesAvailable, false);
});

test('does not hide non-schema preference read failures', async () => {
  const fake = clientWith([{ data: null, error: { code: '42501', message: 'permission denied' } }]);
  const result = await readChatPreferences(fake.client, 'user-1');
  assert.equal(result.error.code, '42501');
  assert.equal(fake.selected.length, 1);
});
