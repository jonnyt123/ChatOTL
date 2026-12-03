import assert from 'node:assert/strict';
import test from 'node:test';
import { checkoutEnabled, hasManagedSubscription, parseCheckoutSelection, stripePriceMatches } from '../lib/billing/checkout-policy.ts';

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

test('checkout only accepts published paid plans and billing terms', () => {
  assert.deepEqual(parseCheckoutSelection({ plan: 'pro' }), { plan: 'pro', interval: 'month' });
  assert.deepEqual(parseCheckoutSelection({ plan: 'unlimited', interval: 'year' }), { plan: 'unlimited', interval: 'year' });
  for (const invalid of [null, [], {}, { plan: 'free' }, { plan: 'pro', interval: null }, { plan: 'pro', interval: 'week' }]) {
    assert.equal(parseCheckoutSelection(invalid), null);
  }
});

test('Stripe price must match the published recurring base price and term', () => {
  const price = {
    active: true, currency: 'usd', type: 'recurring', billing_scheme: 'per_unit', unit_amount: 999,
    recurring: { interval: 'month', interval_count: 1, usage_type: 'licensed' },
  };
  assert.equal(stripePriceMatches(price, 999, 'month'), true);
  assert.equal(stripePriceMatches(price, 999, 'year'), false);
  assert.equal(stripePriceMatches(price, 2499, 'month'), false);
  for (const wrong of [
    { active: false }, { currency: 'cad' }, { type: 'one_time' }, { billing_scheme: 'tiered' },
    { unit_amount: null }, { recurring: null }, { recurring: { ...price.recurring, interval_count: 3 } },
    { recurring: { ...price.recurring, usage_type: 'metered' } },
  ]) {
    assert.equal(stripePriceMatches({ ...price, ...wrong }, 999, 'month'), false);
  }
});
