import assert from 'node:assert/strict';
import test from 'node:test';
import { speechTextFromReply, splitSpeechText, unlockSpeechSynthesis, speakReply, cancelSpeech } from '../lib/chat/speech.ts';

test('read-aloud text removes Markdown presentation without losing the reply', () => {
  assert.equal(
    speechTextFromReply('# Heading\n\nA **bold** answer with *emphasis* and [documentation](https://example.com).'),
    'Heading A bold answer with emphasis and documentation.',
  );
});

test('read-aloud skips complete and unfinished fenced code while preserving explanation', () => {
  assert.equal(
    speechTextFromReply('Before the code.\n\n\x60\x60\x60ts\nconst value = 1;\n\x60\x60\x60\n\nAfter the code.'),
    'Before the code. After the code.',
  );
  assert.equal(speechTextFromReply('Before.\n\n~~~js\nconst x = 1;'), 'Before.');
});

test('read-aloud handles lists, quotes, tables, images, and empty replies', () => {
  assert.equal(
    speechTextFromReply('> Note\n- first item\n2. second item\n\n| Name | Value |\n| --- | --- |\n| A | B |\n\n![diagram](https://example.com/a.png)'),
    'Note first item second item Name , Value A , B diagram',
  );
  assert.equal(speechTextFromReply('  \n  '), '');
});

test('long replies are split at sentence boundaries and remain complete', () => {
  const reply = `${'A'.repeat(40)}. ${'B'.repeat(40)}. ${'C'.repeat(40)}`;
  const chunks = splitSpeechText(reply, 50);

  assert.deepEqual(chunks, [`${'A'.repeat(40)}.`, `${'B'.repeat(40)}.`, 'C'.repeat(40)]);
  assert.ok(chunks.every((chunk) => chunk.length <= 50));
  assert.equal(chunks.join(' '), reply);
});

test('long unbroken and supplementary Unicode text is never truncated or split mid-character', () => {
  const reply = '🧭'.repeat(31);
  const chunks = splitSpeechText(reply, 31);

  assert.ok(chunks.length > 1);
  assert.ok(chunks.every((chunk) => chunk.length <= 31));
  assert.equal(chunks.join(''), reply);
});

test('speech controls safely report unavailable APIs during server-side rendering', () => {
  assert.equal(unlockSpeechSynthesis(), false);
  assert.equal(speakReply('A reply.'), false);
  assert.doesNotThrow(() => cancelSpeech());
});

test('speech API failures remain non-fatal to the generated chat reply', (t) => {
  const previousWindow = Object.getOwnPropertyDescriptor(globalThis, 'window');
  const previousUtterance = Object.getOwnPropertyDescriptor(globalThis, 'SpeechSynthesisUtterance');

  class FailingUtterance {
    constructor(text) {
      this.text = text;
    }

    addEventListener() {}
  }

  Object.defineProperty(globalThis, 'window', {
    configurable: true,
    value: {
      speechSynthesis: {
        speak() {
          throw new Error('Speech playback is unavailable.');
        },
        cancel() {
          throw new Error('Speech playback is unavailable.');
        },
      },
    },
  });
  Object.defineProperty(globalThis, 'SpeechSynthesisUtterance', {
    configurable: true,
    value: FailingUtterance,
  });

  t.after(() => {
    if (previousWindow) Object.defineProperty(globalThis, 'window', previousWindow);
    else Reflect.deleteProperty(globalThis, 'window');
    if (previousUtterance) Object.defineProperty(globalThis, 'SpeechSynthesisUtterance', previousUtterance);
    else Reflect.deleteProperty(globalThis, 'SpeechSynthesisUtterance');
  });

  assert.equal(unlockSpeechSynthesis(), false);
  assert.equal(speakReply('A reply.'), false);
  assert.doesNotThrow(() => cancelSpeech());
});
