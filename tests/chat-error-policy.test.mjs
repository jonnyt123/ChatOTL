import assert from 'node:assert/strict';
import test from 'node:test';
import { chatErrorText, isUpgradeRequired } from '../lib/chat/error-policy.ts';

test('only explicit paid-feature/quota errors recommend upgrading', () => {
  assert.equal(isUpgradeRequired(429, { upgradeRequired: true }), true);
  assert.equal(isUpgradeRequired(402, { upgradeRequired: true }), true);
  assert.equal(isUpgradeRequired(500, { upgradeRequired: true }), false);
  assert.equal(isUpgradeRequired(429, { error: 'database unavailable' }), false);
  assert.equal(isUpgradeRequired(401, { upgradeRequired: true }), false);
  assert.equal(isUpgradeRequired(200, { upgradeRequired: true }), false);
  assert.equal(isUpgradeRequired(429, null), false);
  assert.equal(isUpgradeRequired(429, 'true'), false);
});

test('network interruptions are actionable without exposing backend details', () => {
  assert.match(chatErrorText(new TypeError('Failed to fetch')), /Connection interrupted/);
  assert.match(chatErrorText(new TypeError('NetworkError when attempting to fetch resource')), /Connection interrupted/);
  assert.equal(chatErrorText(new Error('Image generation is only available on paid plans.')), 'Image generation is only available on paid plans.');
  assert.equal(chatErrorText({ message: 'private database diagnostic' }), 'Could not send your message. Please try again.');
});
