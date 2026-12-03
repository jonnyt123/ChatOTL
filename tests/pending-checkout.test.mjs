import assert from 'node:assert/strict';
import test from 'node:test';
import {
  checkoutIdempotencyKey,
  pendingCheckoutDecision,
} from '../lib/billing/pending-checkout.ts';

const user = '11111111-1111-4111-8111-111111111111';
const other = '22222222-2222-4222-8222-222222222222';
const priceId = 'price_pro';
const session = {
  mode: 'subscription',
  status: 'open',
  url: 'https://checkout.stripe.com/c/pay/test-session',
  metadata: { userId: user, plan: 'pro', interval: 'month', priceId },
};

test('no pending open subscription session means checkout may begin', () => {
  assert.deepEqual(pendingCheckoutDecision([], user, 'pro', 'month', priceId), { kind: 'none' });
  assert.deepEqual(
    pendingCheckoutDecision([{ ...session, status: 'complete' }], user, 'pro', 'month', priceId),
    { kind: 'none' },
  );
  assert.deepEqual(
    pendingCheckoutDecision([{ ...session, status: 'expired' }], user, 'pro', 'month', priceId),
    { kind: 'none' },
  );
});

test('an existing open session is reused only for the same user, plan and interval', () => {
  assert.deepEqual(pendingCheckoutDecision([session], user, 'pro', 'month', priceId), {
    kind: 'reuse',
    url: session.url,
  });
  assert.deepEqual(pendingCheckoutDecision([session], user, 'pro', 'month', 'price_old'), { kind: 'conflict' });
  assert.deepEqual(pendingCheckoutDecision([session], other, 'pro', 'month', priceId), { kind: 'conflict' });
  assert.deepEqual(pendingCheckoutDecision([session], user, 'pro', 'year', priceId), { kind: 'conflict' });
  assert.deepEqual(pendingCheckoutDecision([session], user, 'unlimited', 'month', priceId), { kind: 'conflict' });
});

test('unknown or competing open payment sessions fail closed', () => {
  assert.deepEqual(pendingCheckoutDecision([{ ...session, metadata: null }], user, 'pro', 'month', priceId), { kind: 'conflict' });
  assert.deepEqual(pendingCheckoutDecision([{ ...session, url: null }], user, 'pro', 'month', priceId), { kind: 'conflict' });
  assert.deepEqual(pendingCheckoutDecision([session, session], user, 'pro', 'month', priceId), { kind: 'conflict' });
  assert.deepEqual(pendingCheckoutDecision([{ ...session, mode: 'payment' }], user, 'pro', 'month', priceId), { kind: 'none' });
});

test('Stripe idempotency key folds rapid duplicate clicks, scopes plan and interval', () => {
  const first = checkoutIdempotencyKey(user, 'pro', 'month', 1_760_000_000_000);
  assert.equal(checkoutIdempotencyKey(user, 'pro', 'month', 1_760_000_002_000), first);
  assert.notEqual(checkoutIdempotencyKey(user, 'pro', 'month', 1_760_000_060_000), first);
  assert.notEqual(checkoutIdempotencyKey(user, 'pro', 'year', 1_760_000_000_000), first);
  assert.notEqual(checkoutIdempotencyKey(user, 'unlimited', 'month', 1_760_000_000_000), first);
  assert.notEqual(checkoutIdempotencyKey(other, 'pro', 'month', 1_760_000_000_000), first);
  assert.throws(() => checkoutIdempotencyKey(user, 'pro', 'month', -1), /Invalid/);
});
