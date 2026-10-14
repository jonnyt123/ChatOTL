import assert from 'node:assert/strict';
import test from 'node:test';
import {
  shouldApplySubscriptionUpdate,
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

test('same subscription ID may always refresh, including cancellation, renewal, and retries', () => {
  for (const status of ['active', 'trialing', 'past_due', 'unpaid', 'paused', 'canceled', 'incomplete_expired']) {
    assert.equal(shouldApplySubscriptionUpdate('sub_current', 'active', 'sub_current', status), true, status);
  }
});

test('stale status events from an older subscription cannot overwrite an active replacement', () => {
  for (const status of ['active', 'trialing', 'past_due', 'unpaid', 'paused', 'canceled', 'incomplete_expired']) {
    assert.equal(shouldApplySubscriptionUpdate('sub_new', 'active', 'sub_old', status), false, status);
  }
});

test('a canceled or expired subscription can be replaced with a new managed subscription', () => {
  for (const prior of ['canceled', 'incomplete_expired', 'inactive']) {
    for (const incoming of ['incomplete', 'active', 'trialing', 'past_due', 'unpaid', 'paused']) {
      assert.equal(shouldApplySubscriptionUpdate('sub_old', prior, 'sub_new', incoming), true, `${prior} -> ${incoming}`);
    }
  }
});

test('a new or replacement subscription does not accept unrelated terminal events', () => {
  for (const status of ['canceled', 'incomplete_expired', 'inactive', 'unknown']) {
    assert.equal(shouldApplySubscriptionUpdate(null, null, 'sub_old', status), false);
    assert.equal(shouldApplySubscriptionUpdate('sub_old', 'canceled', 'sub_older', status), false);
  }
  assert.equal(shouldApplySubscriptionUpdate(null, 'inactive', 'sub_new', 'active'), true);
  assert.equal(shouldApplySubscriptionUpdate(null, null, '', 'active'), false);
});

test('managed subscriptions cannot be replaced until the previous one terminates', () => {
  for (const current of ['active', 'trialing', 'past_due', 'unpaid', 'paused', 'incomplete']) {
    assert.equal(shouldApplySubscriptionUpdate('sub_current', current, 'sub_unrelated', 'active'), false, current);
  }
});
