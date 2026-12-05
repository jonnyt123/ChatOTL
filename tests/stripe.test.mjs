import assert from 'node:assert/strict';
import test from 'node:test';
import { hasCheckoutConfiguration, planForPriceId, priceIdForPlan } from '../lib/stripe.ts';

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
  assert.equal(hasCheckoutConfiguration({ ...env, SUPABASE_SERVICE_ROLE_KEY: '', SUPABASE_SECRET_KEY: 'fixture-secret' }), true);
  for (const name of Object.keys(env)) {
    assert.equal(hasCheckoutConfiguration({ ...env, [name]: '' }), false, name);
  }
  assert.equal(hasCheckoutConfiguration({ ...env, STRIPE_PRICE_PRO: 'not-a-price' }), false);
  assert.equal(hasCheckoutConfiguration({ ...env, STRIPE_WEBHOOK_SECRET: 'not-a-secret' }), false);
  assert.equal(hasCheckoutConfiguration({ ...env, STRIPE_PRICE_UNLIMITED: env.STRIPE_PRICE_PRO }), false);
});
