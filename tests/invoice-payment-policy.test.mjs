import assert from 'node:assert/strict';
import test from 'node:test';
import {
  subscriptionIdFromInvoice,
  checkoutCanSyncFromPaymentStatus,
  entitlementSafeSubscriptionStatus,
} from '../lib/billing/invoice-payment-policy.ts';

test('new and old Stripe invoice formats resolve the intended subscription', () => {
  assert.equal(subscriptionIdFromInvoice({
    parent: { type: 'subscription_details', subscription_details: { subscription: 'sub_new' } },
  }), 'sub_new');
  assert.equal(subscriptionIdFromInvoice({
    parent: { subscription_details: { subscription: { id: 'sub_expanded' } } },
  }), 'sub_expanded');
  assert.equal(subscriptionIdFromInvoice({ subscription: 'sub_legacy' }), 'sub_legacy');
  assert.equal(subscriptionIdFromInvoice({ subscription: { id: 'sub_legacy_expanded' } }), 'sub_legacy_expanded');
  assert.equal(subscriptionIdFromInvoice({ parent: {}, subscription: 'sub_fallback' }), 'sub_fallback');
  assert.equal(subscriptionIdFromInvoice({}), null);
  assert.equal(subscriptionIdFromInvoice(null), null);
});

test('only paid or no-payment-required Checkout completions authorize processing', () => {
  for (const status of [undefined, null, 'unpaid', 'pending', 'unknown']) {
    assert.equal(checkoutCanSyncFromPaymentStatus('checkout.session.completed', status), false);
  }
  assert.equal(checkoutCanSyncFromPaymentStatus('checkout.session.completed', 'paid'), true);
  assert.equal(checkoutCanSyncFromPaymentStatus('checkout.session.completed', 'no_payment_required'), true);
  assert.equal(checkoutCanSyncFromPaymentStatus('checkout.session.async_payment_succeeded', 'paid'), true);
  assert.equal(checkoutCanSyncFromPaymentStatus('checkout.session.async_payment_succeeded', 'unpaid'), true);
  assert.equal(checkoutCanSyncFromPaymentStatus('checkout.session.async_payment_failed', 'unpaid'), false);
  assert.equal(checkoutCanSyncFromPaymentStatus('customer.subscription.updated', 'paid'), false);
});

test('never unlock active paid tier before latest invoice proves payment', () => {
  assert.equal(entitlementSafeSubscriptionStatus('active', null), 'incomplete');
  assert.equal(entitlementSafeSubscriptionStatus('active', undefined), 'incomplete');
  assert.equal(entitlementSafeSubscriptionStatus('active', { paid: false, status: 'open' }), 'incomplete');
  assert.equal(entitlementSafeSubscriptionStatus('active', { paid: false, status: 'uncollectible' }), 'incomplete');
  assert.equal(entitlementSafeSubscriptionStatus('active', { paid: true }), 'active');
  assert.equal(entitlementSafeSubscriptionStatus('active', { status: 'paid' }), 'active');
});

test('do not rewrite unpaid, canceled or free-trial Stripe lifecycle states', () => {
  for (const status of ['trialing', 'past_due', 'unpaid', 'canceled', 'incomplete', 'incomplete_expired', 'paused']) {
    assert.equal(entitlementSafeSubscriptionStatus(status, null), status);
  }
});
