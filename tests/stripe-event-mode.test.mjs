import assert from 'node:assert/strict';
import test from 'node:test';
import Stripe from 'stripe';
import {
  modeFromStripeApiKey,
  stripeEventMatchesApiMode,
} from '../lib/billing/stripe-event-mode.ts';

test('strictly derives key mode without echoing secret key bytes', () => {
  assert.equal(modeFromStripeApiKey('sk_test_FakeKeyForTestOnly123'), false);
  assert.equal(modeFromStripeApiKey('rk_test_FakeKeyForTestOnly123'), false);
  assert.equal(modeFromStripeApiKey('sk_live_FakeKeyForTestOnly123'), true);
  assert.equal(modeFromStripeApiKey('rk_live_FakeKeyForTestOnly123'), true);
  assert.equal(modeFromStripeApiKey(undefined), null);
  assert.equal(modeFromStripeApiKey(''), null);
  assert.equal(modeFromStripeApiKey('sk_live_'), null);
  assert.equal(modeFromStripeApiKey('pk_test_public'), null);
  assert.equal(modeFromStripeApiKey('sk_live_fake\n'), null);
});

test('production must refuse correctly signed events from a test environment', () => {
  assert.equal(stripeEventMatchesApiMode(false, 'sk_live_FakeKeyForTestOnly123'), false);
  assert.equal(stripeEventMatchesApiMode(true, 'sk_live_FakeKeyForTestOnly123'), true);
  assert.equal(stripeEventMatchesApiMode(false, 'sk_test_FakeKeyForTestOnly123'), true);
  assert.equal(stripeEventMatchesApiMode(true, 'rk_test_FakeKeyForTestOnly123'), false);
  assert.equal(stripeEventMatchesApiMode(undefined, 'sk_live_FakeKeyForTestOnly123'), false);
  assert.equal(stripeEventMatchesApiMode('false', 'sk_test_FakeKeyForTestOnly123'), false);
  assert.equal(stripeEventMatchesApiMode(false, undefined), false);
});

test('real Stripe SDK HMAC signatures are verified before checking the event mode', () => {
  const client = new Stripe('sk_test_FakeKeyForTestOnly123');
  const secret = 'whsec_DisposableUnitTestOnlyDoNotUse';
  const payload = JSON.stringify({
    id: 'evt_test_local_only',
    object: 'event',
    type: 'invoice.paid',
    livemode: false,
    data: { object: { id: 'in_synthetic', object: 'invoice' } },
  });

  const signature = client.webhooks.generateTestHeaderString({ payload, secret });
  const event = client.webhooks.constructEvent(payload, signature, secret);
  assert.equal(event.type, 'invoice.paid');
  assert.equal(stripeEventMatchesApiMode(event.livemode, 'sk_test_FakeKeyForTestOnly123'), true);
  assert.equal(stripeEventMatchesApiMode(event.livemode, 'sk_live_FakeKeyForTestOnly123'), false);

  assert.throws(
    () => client.webhooks.constructEvent(payload.replace('invoice.paid', 'invoice.payment_failed'), signature, secret),
    /signature/i,
  );
  assert.throws(
    () => client.webhooks.constructEvent(payload, signature, 'whsec_WrongDisposableSecret'),
    /signature/i,
  );
});
