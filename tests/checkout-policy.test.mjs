import assert from 'node:assert/strict';
import test from 'node:test';
import { checkoutEnabled, hasCheckoutConfiguration, hasManagedSubscription, parseCheckoutSelection, stripePriceMatches } from '../lib/billing/checkout-policy.ts';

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

test('checkout requires four distinct prices, credentials and a webhook secret', () => {
  const env = {
    STRIPE_SECRET_KEY: 'sk_test_fixture',
    STRIPE_WEBHOOK_SECRET: 'whsec_fixture',
    SUPABASE_SERVICE_ROLE_KEY: 'fixture-service-role',
    STRIPE_PRICE_PRO: 'price_pro',
    STRIPE_PRICE_PRO_YEARLY: 'price_proYear',
    STRIPE_PRICE_UNLIMITED: 'price_unlimited',
    STRIPE_PRICE_UNLIMITED_YEARLY: 'price_unlimitedYear',
  };
  assert.equal(hasCheckoutConfiguration(env), true);
  for (const name of Object.keys(env)) {
    assert.equal(hasCheckoutConfiguration({ ...env, [name]: '' }), false, name);
  }
  assert.equal(hasCheckoutConfiguration({ ...env, STRIPE_PRICE_PRO: 'not-a-price' }), false);
  assert.equal(hasCheckoutConfiguration({ ...env, STRIPE_WEBHOOK_SECRET: 'not-a-secret' }), false);
  assert.equal(hasCheckoutConfiguration({ ...env, STRIPE_PRICE_UNLIMITED: env.STRIPE_PRICE_PRO }), false);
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
