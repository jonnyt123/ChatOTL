import assert from 'node:assert/strict';
import test from 'node:test';
import { checkoutEnabled, hasManagedSubscription } from '../lib/billing/checkout-policy.ts';

test('billing remains disabled unless explicitly enabled after migration', () => {
  assert.equal(checkoutEnabled(undefined), false);
  assert.equal(checkoutEnabled(''), false);
  assert.equal(checkoutEnabled('false'), false);
  assert.equal(checkoutEnabled('TRUE'), false);
  assert.equal(checkoutEnabled('true'), true);
});

test('Stripe subscriptions that may still incur charges cannot be duplicated', () => {
  for (const status of ['active', 'trialing', 'past_due', 'unpaid', 'paused', 'incomplete']) {
    assert.equal(hasManagedSubscription([status]), true, status);
  }
  assert.equal(hasManagedSubscription(['canceled']), false);
  assert.equal(hasManagedSubscription(['incomplete_expired']), false);
  assert.equal(hasManagedSubscription([]), false);
  assert.equal(hasManagedSubscription(['canceled', 'active']), true);
});
