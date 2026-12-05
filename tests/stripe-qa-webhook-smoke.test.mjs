import assert from 'node:assert/strict';
import test from 'node:test';
import {
  QA_WEBHOOK_URL,
  syntheticInvoiceEvent,
  verifyQaSmokeTarget,
  runWebhookSmoke,
} from '../scripts/stripe-qa-webhook-smoke.mjs';

const validEnvironment = {
  CHATOTL_BILLING_QA: 'true',
  STRIPE_CHECKOUT_ENABLED: 'false',
  NEXT_PUBLIC_SITE_URL: 'https://chat-otl-billing-qa.vercel.app',
  NEXT_PUBLIC_SUPABASE_URL: 'https://isolatedqa123.supabase.co/',
  CHATOTL_BILLING_QA_SUPABASE_PROJECT_REF: 'isolatedqa123',
  NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY: 'sb_publishable_UnitTestOnly',
  SUPABASE_SERVICE_ROLE_KEY: 'UnitTestServiceRoleOnly',
  STRIPE_SECRET_KEY: 'rk_test_UnitTestOnly',
  STRIPE_WEBHOOK_SECRET: 'whsec_UnitTestOnlyDisposableSigner123',
  STRIPE_PRICE_PRO: 'price_1U1SWtAjz4gjLdDi5dxf0iPI',
  STRIPE_PRICE_PRO_YEARLY: 'price_1U1SWtAjz4gjLdDir1MTqAU7',
  STRIPE_PRICE_UNLIMITED: 'price_1U1SWuAjz4gjLdDizRBzi9Bv',
  STRIPE_PRICE_UNLIMITED_YEARLY: 'price_1U1SWuAjz4gjLdDizZNR1ooD',
};

test('smoke target is pinned to QA only and cannot point to production', () => {
  assert.equal(QA_WEBHOOK_URL, 'https://chat-otl-billing-qa.vercel.app/api/billing/webhook');
  assert.equal(verifyQaSmokeTarget(validEnvironment).ok, true);
  for (const [key, value] of [
    ['NEXT_PUBLIC_SITE_URL', 'https://www.chatotl.com'],
    ['NEXT_PUBLIC_SITE_URL', 'https://chat-otl.vercel.app'],
    ['NEXT_PUBLIC_SUPABASE_URL', 'https://hajxcajifomaeiojidah.supabase.co/'],
    ['STRIPE_SECRET_KEY', 'sk_live_UnitTestOnly'],
    ['STRIPE_CHECKOUT_ENABLED', 'true'],
  ]) {
    const failed = verifyQaSmokeTarget({ ...validEnvironment, [key]: value });
    assert.equal(failed.ok, false, `${key} must fail closed`);
  }
});

test('synthetic event is in test mode and has no subscription reference or customer binding', () => {
  const event = JSON.parse(syntheticInvoiceEvent());
  assert.equal(event.type, 'invoice.paid');
  assert.equal(event.livemode, false);
  assert.equal(event.data.object.paid, true);
  assert.equal(event.data.object.parent, null);
  assert.equal(event.data.object.subscription, undefined);
  assert.equal(event.data.object.customer, undefined);
  assert.equal(event.data.object.metadata, undefined);
  assert.equal(JSON.parse(syntheticInvoiceEvent(true)).livemode, true);
  assert.throws(() => syntheticInvoiceEvent('false'));
});

test('invalid configuration performs no HTTP request and prints no secrets', async () => {
  const secret = 'SensitiveSmokeTestKeyShouldNotLeak';
  const result = await runWebhookSmoke({
    ...validEnvironment,
    STRIPE_SECRET_KEY: `sk_live_${secret}`,
  });
  assert.equal(result.ok, false);
  assert.deepEqual(result.probes, []);
  assert.doesNotMatch(JSON.stringify(result), /SensitiveSmokeTestKeyShouldNotLeak/);
});
