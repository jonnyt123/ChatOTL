import assert from 'node:assert/strict';
import test from 'node:test';
import { isExpectedWebKitPrefetchCancellation } from '../scripts/webkit-page-error.mjs';

const origin = 'http://127.0.0.1:3100';

test('allowlists only same-origin RSC prefetch cancellations reported by WebKit', () => {
  assert.equal(
    isExpectedWebKitPrefetchCancellation(
      '/127.0.0.1:3100/pricing?_rsc=7zwvHo1u-e552snI due to access control checks.',
      origin,
    ),
    true,
  );
  assert.equal(
    isExpectedWebKitPrefetchCancellation(
      '/127.0.0.1:3100/?_rsc=6he08rOtjDm7z2VJ due to access control checks.',
      origin,
    ),
    true,
  );
});

test('does not hide other origins, missing RSC markers, or different browser errors', () => {
  assert.equal(
    isExpectedWebKitPrefetchCancellation(
      '/evil.example:3100/pricing?_rsc=abc due to access control checks.',
      origin,
    ),
    false,
  );
  assert.equal(
    isExpectedWebKitPrefetchCancellation(
      '/127.0.0.1:3100/pricing due to access control checks.',
      origin,
    ),
    false,
  );
  assert.equal(
    isExpectedWebKitPrefetchCancellation(
      '/127.0.0.1:3100/pricing?_rsc=abc TypeError: Load failed',
      origin,
    ),
    false,
  );
  assert.equal(isExpectedWebKitPrefetchCancellation('Uncaught TypeError', origin), false);
});
