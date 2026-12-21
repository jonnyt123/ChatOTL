import assert from 'node:assert/strict';
import test from 'node:test';
import { filterConversationHistory, groupConversationHistory } from '../lib/chat/conversation-history.ts';

const entry = (id, title, day, hour = 12) => ({ id, title, updated_at: new Date(2026, 11, day, hour).toISOString() });
test('conversation history matches unordered terms, accents and Unicode equivalents without modifying titles', () => {
  const rows = [entry('1', 'Café project planning', 10), entry('2', 'Project budget', 9), entry('3', 'CAFE notes', 8)];
  assert.deepEqual(filterConversationHistory(rows, '  PROJECT  cafe ').map(x => x.id), ['1']);
  assert.deepEqual(filterConversationHistory(rows, 'cafe\u0301').map(x => x.id), ['1','3']);
  assert.deepEqual(filterConversationHistory(rows, '   '), rows);
  assert.notEqual(filterConversationHistory(rows, ''), rows);
  assert.equal(rows[0].title, 'Café project planning');
});
test('conversation history groups local calendar dates, sorts by activity and retains invalid timestamps', () => {
  const rows = [entry('old', 'old', 3), entry('recent', 'recent', 4), entry('morning', 'morning', 10, 0), entry('yesterday','yesterday',9), entry('afternoon','afternoon',10,13), {id:'invalid', title:'invalid',updated_at:'invalid'}];
  const result = groupConversationHistory(rows, new Date(2026,11,10,15));
  assert.deepEqual(result.map(g => [g.period, g.entries.map(x => x.id)]), [
    ['today',['afternoon','morning']], ['yesterday',['yesterday']], ['week',['recent']], ['older',['old','invalid']]
  ]);
  assert.equal(rows[0].id,'old');
  assert.deepEqual(groupConversationHistory([],new Date(2026,11,10)),[]);
});
test('same-time entries keep existing order and future clock skew stays visible', () => {
  const rows = [entry('a','a',10),entry('b','b',10),entry('future','future',11)];
  assert.deepEqual(groupConversationHistory(rows,new Date(2026,11,10))[0].entries.map(x=>x.id),['future','a','b']);
});

test('search accepts workspace records without timestamps and retains their extra fields', () => {
  const rows = [{id:'a',title:'Café Project',status:'complete'},{id:'b',title:'Other',status:'in_progress'}];
  assert.deepEqual(filterConversationHistory(rows,'project cafe'),[rows[0]]);
  assert.equal(filterConversationHistory(rows,'cafe')[0],rows[0]);
});
