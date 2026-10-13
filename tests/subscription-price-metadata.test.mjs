import assert from 'node:assert/strict';
import test from 'node:test';
import { subscriptionPriceMetadata } from '../lib/billing/subscription-price-metadata.ts';

test('webhook records the exact monthly Stripe price and interval', () => {
  assert.deepEqual(subscriptionPriceMetadata({
    id: 'price_pro_month', recurring: { interval: 'month' },
  }, ['price_pro_year']), { stripe_price_id: 'price_pro_month', billing_interval: 'month' });
});

test('webhook records the exact annual Stripe price and interval', () => {
  assert.deepEqual(subscriptionPriceMetadata({
    id: 'price_pro_year', recurring: { interval: 'year' },
  }, ['price_pro_year']), { stripe_price_id: 'price_pro_year', billing_interval: 'year' });
});

test('annual price configuration is fallback when Stripe item lacks recurring details', () => {
  assert.deepEqual(subscriptionPriceMetadata({ id: 'price_unlimited_year' }, ['price_pro_year', 'price_unlimited_year']), {
    stripe_price_id: 'price_unlimited_year', billing_interval: 'year',
  });
  assert.deepEqual(subscriptionPriceMetadata({ id: 'price_unlimited_month' }, ['price_unlimited_year']), {
    stripe_price_id: 'price_unlimited_month', billing_interval: 'month',
  });
});

test('metadata of a missing price does not invent a billing interval', () => {
  assert.deepEqual(subscriptionPriceMetadata(null), {
    stripe_price_id: null, billing_interval: null,
  });
});

test('Stripe recurring metadata takes precedence over price ID fallback', () => {
  assert.deepEqual(subscriptionPriceMetadata({ id: 'price_annual', recurring: { interval: 'month' } }, ['price_annual']), {
    stripe_price_id: 'price_annual', billing_interval: 'month',
  });
});
