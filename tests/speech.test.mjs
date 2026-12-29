import assert from 'node:assert/strict';
import test from 'node:test';
import { speechTextFromReply, splitSpeechText, unlockSpeechSynthesis, speakReply, cancelSpeech } from '../lib/chat/speech.ts';

function installSpeechApi(t) {
  const previousWindow = Object.getOwnPropertyDescriptor(globalThis, 'window');
  const previousUtterance = Object.getOwnPropertyDescriptor(globalThis, 'SpeechSynthesisUtterance');
  const spoken = [];
  let cancelCount = 0;

  class FakeUtterance {
    constructor(text) {
      this.text = text;
      this.lang = '';
      this.volume = 1;
      this.rate = 1;
      this.listeners = new Map();
    }

    addEventListener(type, listener, options = {}) {
      const listeners = this.listeners.get(type) ?? new Set();
      listeners.add({ listener, once: options.once === true });
      this.listeners.set(type, listeners);
    }

    emit(type) {
      const listeners = this.listeners.get(type);
      if (!listeners) return;
      for (const entry of [...listeners]) {
        if (entry.once) listeners.delete(entry);
        entry.listener({ type });
      }
    }
  }

  const speechSynthesis = {
    speak(utterance) {
      spoken.push(utterance);
    },
    cancel() {
      cancelCount += 1;
    },
  };

  Object.defineProperty(globalThis, 'window', {
    configurable: true,
    value: { speechSynthesis },
  });
  Object.defineProperty(globalThis, 'SpeechSynthesisUtterance', {
    configurable: true,
    value: FakeUtterance,
  });

  t.after(() => {
    if (previousWindow) Object.defineProperty(globalThis, 'window', previousWindow);
    else Reflect.deleteProperty(globalThis, 'window');
    if (previousUtterance) Object.defineProperty(globalThis, 'SpeechSynthesisUtterance', previousUtterance);
    else Reflect.deleteProperty(globalThis, 'SpeechSynthesisUtterance');
  });

  return {
    spoken,
    get cancelCount() { return cancelCount; },
  };
}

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

test('speech queues bounded chunks one at a time and reports completion once', (t) => {
  const speech = installSpeechApi(t);
  const reply = 'A sentence for the speech queue. '.repeat(100);
  const expected = splitSpeechText(speechTextFromReply(reply));
  const completions = [];

  assert.ok(expected.length > 1);
  assert.equal(speakReply(reply, (failed) => completions.push(failed)), true);
  assert.equal(speech.spoken.length, 1, 'Only the first chunk should be submitted initially.');

  for (let index = 0; index < expected.length; index += 1) {
    const utterance = speech.spoken[index];
    assert.equal(utterance.text, expected[index]);
    assert.ok(utterance.text.length <= 1800);
    utterance.emit('end');
    assert.equal(
      speech.spoken.length,
      Math.min(index + 2, expected.length),
      'The next chunk should be submitted only after the current chunk ends.',
    );
  }

  assert.deepEqual(completions, [undefined], 'Completion should be reported exactly once after the last chunk.');
});

test('speech errors stop the remaining chunks and report one failed completion', (t) => {
  const speech = installSpeechApi(t);
  const reply = 'A sentence for the speech queue. '.repeat(100);
  const completions = [];

  assert.equal(speakReply(reply, (failed) => completions.push(failed)), true);
  assert.equal(speech.spoken.length, 1);
  speech.spoken[0].emit('error');
  speech.spoken[0].emit('end');

  assert.equal(speech.spoken.length, 1, 'A failed chunk must not enqueue the rest of the reply.');
  assert.deepEqual(completions, [true], 'A late end event must not report a second completion.');
});

test('cancelling speech prevents late utterance events from advancing or completing the queue', (t) => {
  const speech = installSpeechApi(t);
  const reply = 'A sentence for the speech queue. '.repeat(100);
  const completions = [];

  assert.equal(speakReply(reply, (failed) => completions.push(failed)), true);
  assert.equal(speech.spoken.length, 1);
  cancelSpeech();
  speech.spoken[0].emit('end');
  speech.spoken[0].emit('error');

  assert.equal(speech.cancelCount, 1);
  assert.equal(speech.spoken.length, 1, 'Late events from a cancelled utterance must not advance the queue.');
  assert.deepEqual(completions, [], 'Cancellation is not a playback failure or successful completion.');
});

test('speech unlock uses a silent primer without adding spoken text', (t) => {
  const speech = installSpeechApi(t);

  assert.equal(unlockSpeechSynthesis(), true);
  assert.equal(speech.spoken.length, 1);
  assert.equal(speech.spoken[0].text, '');
  assert.equal(speech.spoken[0].volume, 0);
  assert.equal(speech.spoken[0].rate, 10);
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
