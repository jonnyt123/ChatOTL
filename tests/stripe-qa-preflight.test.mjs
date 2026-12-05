import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import test from 'node:test';
import { verifyStripeQaEnvironment } from '../scripts/stripe-qa-preflight.mjs';

function qaEnvironment(overrides = {}) {
  return {
    CHATOTL_BILLING_QA: 'true',
    STRIPE_CHECKOUT_ENABLED: 'false',
    NEXT_PUBLIC_SITE_URL: 'https://chat-otl-billing-qa.vercel.app',
    NEXT_PUBLIC_SUPABASE_URL: 'https://qaprojectxyzabc.supabase.co/',
    CHATOTL_BILLING_QA_SUPABASE_PROJECT_REF: 'qaprojectxyzabc',
    NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY: 'sb_publishable_DisposableUnitTestKey',
    SUPABASE_SERVICE_ROLE_KEY: 'DisposableUnitTestServiceRoleKey',
    STRIPE_SECRET_KEY: 'rk_test_DisposableUnitTestKey',
    STRIPE_WEBHOOK_SECRET: 'whsec_DisposableUnitTestSigningSecret',
    STRIPE_PRICE_PRO: 'price_1U1SWtAjz4gjLdDi5dxf0iPI',
    STRIPE_PRICE_PRO_YEARLY: 'price_1U1SWtAjz4gjLdDir1MTqAU7',
    STRIPE_PRICE_UNLIMITED: 'price_1U1SWuAjz4gjLdDizRBzi9Bv',
    STRIPE_PRICE_UNLIMITED_YEARLY: 'price_1U1SWuAjz4gjLdDizZNR1ooD',
    ...overrides,
  };
}

test('isolated sandbox configuration passes but never authorizes customer payments', () => {
  const result = verifyStripeQaEnvironment(qaEnvironment());
  assert.deepEqual(result.errors, []);
  assert.equal(result.ok, true);
  assert.equal(result.checks.stripeKeyEnvironment, 'test');
  assert.equal(result.checks.checkoutEnabled, false);
  assert.equal(result.checks.signedWebhookDeliveryVerified, false);
  assert.equal(result.checks.productionGoLiveAuthorized, false);
});

test('live and legacy ChatOTL Supabase projects must never be used for QA', () => {
  for (const ref of ['hajxcajifomaeiojidah', 'labgltvrnqpemznwcfrk']) {
    const result = verifyStripeQaEnvironment(
      qaEnvironment({ NEXT_PUBLIC_SUPABASE_URL: `https://${ref}.supabase.co/` }),
    );
    assert.equal(result.ok, false);
    assert.match(result.errors.join(' '), /production or legacy/);
    assert.equal(result.checks.supabaseProjectRef, null);
  }
});

test('QA cannot accidentally use a production or unrelated application domain', () => {
  for (const bad of [
    'https://www.chatotl.com',
    'https://chatotl.com',
    'https://chat-otl.vercel.app',
    'http://chat-otl-billing-qa.vercel.app',
    'https://chat-otl-billing-qa.vercel.app.evil.com',
    'https://chat-otl-billing-qa.vercel.app/some-path',
    'https://chat-otl-billing-qa.vercel.app?fake=1',
  ]) {
    const result = verifyStripeQaEnvironment(qaEnvironment({ NEXT_PUBLIC_SITE_URL: bad }));
    assert.equal(result.ok, false, bad);
    assert.match(result.errors.join(' '), /dedicated ChatOTL billing QA hostname/);
  }
});

test('Stripe live or publishable API keys and unknown prices fail closed', () => {
  assert.equal(verifyStripeQaEnvironment(qaEnvironment({
    STRIPE_SECRET_KEY: 'sk_live_DisposableUnitTestKey',
  })).ok, false);
  assert.equal(verifyStripeQaEnvironment(qaEnvironment({
    STRIPE_SECRET_KEY: 'pk_test_DisposableUnitTestKey',
  })).ok, false);
  assert.equal(verifyStripeQaEnvironment(qaEnvironment({
    STRIPE_PRICE_PRO: 'price_fake',
  })).ok, false);
  assert.equal(verifyStripeQaEnvironment(qaEnvironment({
    STRIPE_CHECKOUT_ENABLED: 'true',
  })).ok, false);
});

test('missing or invalid sensitive configuration never appears in diagnostics', () => {
  const secret = 'VerySensitiveUnitTestKeyDoNotLog';
  const result = verifyStripeQaEnvironment(qaEnvironment({
    STRIPE_WEBHOOK_SECRET: secret,
    NEXT_PUBLIC_SUPABASE_URL: 'https://wrong-domain.example',
    STRIPE_SECRET_KEY: `sk_live_${secret}`,
  }));
  assert.equal(result.ok, false);
  assert.doesNotMatch(JSON.stringify(result), /VerySensitiveUnitTestKeyDoNotLog/);

  const printed = spawnSync(process.execPath, ['scripts/stripe-qa-preflight.mjs'], {
    cwd: process.cwd(),
    encoding: 'utf8',
    timeout: 10_000,
    env: qaEnvironment({ STRIPE_SECRET_KEY: `sk_live_${secret}` }),
  });
  assert.equal(printed.status, 1);
  assert.doesNotMatch(printed.stdout + printed.stderr, /VerySensitiveUnitTestKeyDoNotLog/);
});

test('QA accepts current server secrets but requires a pinned isolated project', () => {
  assert.equal(verifyStripeQaEnvironment(qaEnvironment({
    SUPABASE_SERVICE_ROLE_KEY: '', SUPABASE_SECRET_KEY: 'sb_secret_UnitTestOnly',
  })).ok, true);
  for (const patch of [
    { CHATOTL_BILLING_QA_SUPABASE_PROJECT_REF: '' },
    { CHATOTL_BILLING_QA_SUPABASE_PROJECT_REF: 'anotherproject' },
    { NEXT_PUBLIC_SUPABASE_URL: 'https://unrelatedproject.supabase.co/' },
    { SUPABASE_SERVICE_ROLE_KEY: '', SUPABASE_SECRET_KEY: ' ' },
  ]) assert.equal(verifyStripeQaEnvironment(qaEnvironment(patch)).ok, false);
});
