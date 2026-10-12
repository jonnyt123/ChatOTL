import assert from 'node:assert/strict';
import test from 'node:test';
import { planForPriceId, priceIdForPlan } from '../lib/stripe.ts';

const values = {
  STRIPE_PRICE_PRO: 'price_test_pro_month',
  STRIPE_PRICE_UNLIMITED: 'price_test_unlimited_month',
  STRIPE_PRICE_PRO_YEARLY: 'price_test_pro_year',
  STRIPE_PRICE_UNLIMITED_YEARLY: 'price_test_unlimited_year',
};
for (const [key, value] of Object.entries(values)) process.env[key] = value;

test('monthly checkout selects the correct paid plan price', () => {
  assert.equal(priceIdForPlan('pro'), values.STRIPE_PRICE_PRO);
  assert.equal(priceIdForPlan('unlimited', 'month'), values.STRIPE_PRICE_UNLIMITED);
});

test('annual checkout selects the correct annual price', () => {
  assert.equal(priceIdForPlan('pro', 'year'), values.STRIPE_PRICE_PRO_YEARLY);
  assert.equal(priceIdForPlan('unlimited', 'year'), values.STRIPE_PRICE_UNLIMITED_YEARLY);
});

test('webhook price mapping recognizes all four plans', () => {
  assert.equal(planForPriceId(values.STRIPE_PRICE_PRO), 'pro');
  assert.equal(planForPriceId(values.STRIPE_PRICE_PRO_YEARLY), 'pro');
  assert.equal(planForPriceId(values.STRIPE_PRICE_UNLIMITED), 'unlimited');
  assert.equal(planForPriceId(values.STRIPE_PRICE_UNLIMITED_YEARLY), 'unlimited');
  assert.equal(planForPriceId('price_unknown'), null);
  assert.equal(planForPriceId(null), null);
});

test('missing price configuration fails closed', () => {
  delete process.env.STRIPE_PRICE_PRO_YEARLY;
  assert.throws(() => priceIdForPlan('pro', 'year'), /Missing Stripe price ID/);
  process.env.STRIPE_PRICE_PRO_YEARLY = values.STRIPE_PRICE_PRO_YEARLY;
});
