import assert from 'node:assert/strict';
import test from 'node:test';
import {
  isSupersededCancellation,
  resolveBoundSubscriptionUserId,
} from '../lib/billing/webhook-ownership.ts';

const newUser = '11111111-1111-4111-8111-111111111111';
const legacyUser = '22222222-2222-4222-8222-222222222222';

test('events from legacy customers without a new-app customer binding are ignored', () => {
  assert.equal(resolveBoundSubscriptionUserId(null, legacyUser), null);
  assert.equal(resolveBoundSubscriptionUserId(undefined, newUser), null);
  assert.equal(resolveBoundSubscriptionUserId(undefined, undefined), null);
});

test('new-app customer binding authorizes events with matching or absent metadata', () => {
  assert.equal(resolveBoundSubscriptionUserId(newUser, newUser), newUser);
  assert.equal(resolveBoundSubscriptionUserId(newUser, undefined), newUser);
  assert.equal(resolveBoundSubscriptionUserId(newUser, ''), newUser);
});

test('metadata cannot reassign a bound Stripe customer to an unrelated account', () => {
  assert.throws(
    () => resolveBoundSubscriptionUserId(newUser, legacyUser),
    /metadata does not match the linked account/,
  );
});

test('out-of-order cancellation of a previous subscription does not downgrade the new one', () => {
  assert.equal(isSupersededCancellation('sub_new', 'sub_old', 'canceled'), true);
  assert.equal(isSupersededCancellation('sub_new', 'sub_new', 'canceled'), false);
  assert.equal(isSupersededCancellation(null, 'sub_old', 'canceled'), false);
  assert.equal(isSupersededCancellation('sub_new', 'sub_old', 'active'), false);
});
