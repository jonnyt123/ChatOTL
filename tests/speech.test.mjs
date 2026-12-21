import assert from 'node:assert/strict';
import test from 'node:test';
import { speechTextFromReply } from '../lib/chat/speech.ts';

test('read-aloud text removes Markdown presentation without losing the reply', () => {
  assert.equal(
    speechTextFromReply('# Heading\n\nA **bold** answer with *emphasis* and [documentation](https://example.com).'),
    'Heading A bold answer with emphasis and documentation.',
  );
});

test('read-aloud skips fenced code and preserves surrounding explanation', () => {
  assert.equal(
    speechTextFromReply('Before the code.\n\n\x60\x60\x60ts\nconst value = 1;\n\x60\x60\x60\n\nAfter the code.'),
    'Before the code. After the code.',
  );
});

test('read-aloud handles lists, quotes, tables, images, and empty replies', () => {
  assert.equal(
    speechTextFromReply('> Note\n- first item\n2. second item\n\n| Name | Value |\n| --- | --- |\n| A | B |\n\n![diagram](https://example.com/a.png)'),
    'Note first item second item , Name , Value , A , B , diagram',
  );
  assert.equal(speechTextFromReply('  \n  '), '');
});
