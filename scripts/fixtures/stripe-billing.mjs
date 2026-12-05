import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import Stripe from 'stripe';

export const billingFixtureEnv = {
  CHATOTL_BILLING_QA: 'true',
  STRIPE_CHECKOUT_ENABLED: 'true',
  STRIPE_SECRET_KEY: 'sk_test_FixtureCheckoutOnly123',
  STRIPE_WEBHOOK_SECRET: 'whsec_FixtureWebhookOnly123',
  STRIPE_PRICE_PRO: 'price_FixtureProMonth',
  STRIPE_PRICE_PRO_YEARLY: 'price_FixtureProYear',
  STRIPE_PRICE_UNLIMITED: 'price_FixtureUnlimitedMonth',
  STRIPE_PRICE_UNLIMITED_YEARLY: 'price_FixtureUnlimitedYear',
};

const customerId = 'cus_fixture';
const checkoutUrl = 'https://checkout.stripe.test/session';
const portalUrl = 'https://billing.stripe.test/manage';
const prices = new Map([
  [billingFixtureEnv.STRIPE_PRICE_PRO, [999, 'month']],
  [billingFixtureEnv.STRIPE_PRICE_PRO_YEARLY, [9900, 'year']],
  [billingFixtureEnv.STRIPE_PRICE_UNLIMITED, [2499, 'month']],
  [billingFixtureEnv.STRIPE_PRICE_UNLIMITED_YEARLY, [24900, 'year']],
]);

export function createBillingFixture(user) {
  let checkout = null;
  let customerCreated = false;
  const checkoutCreations = new Map();
  let concurrentOpenChecks = null;
  let priceMismatch = false;
  let upstreamSubscription = null;
  let upstreamInvoice = null;
  let subscriptionLookupUnavailable = false;
  const jsonList = (data) => ({ object: 'list', data, has_more: false });

  async function handleStripe(request, url, json) {
    assert.equal(request.headers.authorization, 'Bearer ' + billingFixtureEnv.STRIPE_SECRET_KEY);
    const path = url.pathname;
    if (request.method === 'GET') {
      const pricePath = '/fixture/stripe/v1/prices/';
      if (path.startsWith(pricePath)) {
        const id = path.slice(pricePath.length);
        const price = prices.get(id);
        assert.ok(price, 'Checkout requested an unexpected price.');
        const [unit_amount, interval] = price;
        json({ id, active: true, currency: 'usd', type: 'recurring', billing_scheme: 'per_unit', unit_amount: priceMismatch ? unit_amount + 1 : unit_amount,
          recurring: { interval, interval_count: 1, usage_type: 'licensed' },
        });
        return;
      }
      if (path === '/fixture/stripe/v1/subscriptions') {
        assert.equal(url.searchParams.get('customer'), customerId);
        json(jsonList(upstreamSubscription ? [upstreamSubscription] : []));
        return;
      }
      if (path === '/fixture/stripe/v1/checkout/sessions') {
        assert.equal(url.searchParams.get('customer'), customerId);
        if (url.searchParams.get('status') !== 'open') {
          json(jsonList(checkout ? [checkout] : []));
          return;
        }
        const open = checkout?.status === 'open' ? [checkout] : [];
        if (concurrentOpenChecks) {
          await new Promise((resolve) => {
            concurrentOpenChecks.push(resolve);
            if (concurrentOpenChecks.length === 2) {
              const waiting = concurrentOpenChecks;
              concurrentOpenChecks = null;
              waiting.forEach((release) => release());
            }
          });
        }
        json(jsonList(open));
        return;
      }
      if (upstreamSubscription && path === '/fixture/stripe/v1/subscriptions/' + upstreamSubscription.id) {
        if (subscriptionLookupUnavailable) {
          json({ error: { type: 'api_error', message: 'Fixture subscription lookup unavailable.' } }, 503);
        } else {
          json(upstreamSubscription);
        }
        return;
      }
      if (upstreamInvoice && path === '/fixture/stripe/v1/invoices/' + upstreamInvoice.id) {
        json(upstreamInvoice);
        return;
      }
    }
    if (request.method === 'POST') {
      let raw = '';
      for await (const chunk of request) raw += chunk;
      const form = new URLSearchParams(raw);
      if (path === '/fixture/stripe/v1/customers') {
        assert.equal(request.headers['idempotency-key'], 'chatotl-stripe-customer-' + user.id);
        assert.equal(form.get('metadata[supabase_user_id]'), user.id);
        customerCreated = true;
        json({ id: customerId });
        return;
      }
      if (path === '/fixture/stripe/v1/checkout/sessions') {
        assert.equal(form.get('mode'), 'subscription');
        assert.equal(form.get('customer'), customerId);
        assert.equal(form.get('metadata[userId]'), user.id);
        assert.equal(form.get('subscription_data[metadata][userId]'), user.id);
        const priceId = form.get('line_items[0][price]');
        assert.ok(prices.has(priceId));
        assert.equal(form.get('metadata[priceId]'), priceId);
        const key = request.headers['idempotency-key'];
        assert.ok(key);
        const cached = checkoutCreations.get(key);
        if (cached) {
          if (cached.metadata.priceId !== priceId) json({ error: { type: 'idempotency_error', message: 'Conflicting Checkout parameters.' } }, 400);
          else json(cached);
          return;
        }
        checkout = {
          id: 'cs_test_fixture' + (checkoutCreations.size + 1),
          url: checkoutUrl, status: 'open', mode: 'subscription',
          metadata: { userId: user.id, plan: form.get('metadata[plan]'), interval: form.get('metadata[interval]'), priceId },
        };
        checkoutCreations.set(key, checkout);
        json(checkout);
        return;
      }
      if (path === '/fixture/stripe/v1/billing_portal/sessions') {
        assert.equal(form.get('customer'), customerId);
        json({ url: portalUrl });
        return;
      }
    }
    json({ error: { message: 'Unexpected Stripe fixture request.' } }, 400);
  }

  async function verifyLifecycle(page, appOrigin, readSubscription) {
    const checkoutRequest = (selection = { plan: 'pro', interval: 'year' }) =>
      page.request.post(appOrigin + '/api/billing/checkout', { data: selection });
    priceMismatch = true;
    const mismatch = await checkoutRequest();
    assert.equal(mismatch.status(), 503, await mismatch.text());
    assert.equal(customerCreated, false, 'A price mismatch must stop checkout before creating a customer.');
    assert.equal(checkout, null, 'A price mismatch must stop checkout before creating a session.');
    priceMismatch = false;

    concurrentOpenChecks = [];
    const competing = await Promise.all([
      checkoutRequest(),
      checkoutRequest({ plan: 'unlimited', interval: 'month' }),
    ]);
    assert.deepEqual(competing.map((response) => response.status()).sort(), [200, 409]);
    assert.equal(checkoutCreations.size, 1, 'Competing plan selections may create only one Checkout.');
    const winner = competing.find((response) => response.ok());
    assert.equal((await winner.json()).url, checkoutUrl);
    const selection = { plan: checkout.metadata.plan, interval: checkout.metadata.interval };
    const priceId = checkout.metadata.priceId;
    const originalId = checkout.id;
    const retry = await checkoutRequest(selection);
    assert.equal(retry.status(), 200, await retry.text());
    assert.equal((await retry.json()).url, checkoutUrl);
    assert.equal(checkoutCreations.size, 1);

    checkout.status = 'expired';
    const replacement = await checkoutRequest(selection);
    assert.equal(replacement.status(), 200, await replacement.text());
    assert.equal(checkoutCreations.size, 2, 'A new Checkout may start after expiration.');
    assert.notEqual(checkout.id, originalId);
    await page.goto(appOrigin + '/settings?billing=success');
    await page.getByText('Checking whether your paid plan is active…', { exact: true }).waitFor();
    const plan = (name) => page.getByRole('heading', { name, exact: true });
    await plan('free').waitFor();

    const signer = new Stripe(billingFixtureEnv.STRIPE_SECRET_KEY);
    async function sendEvent(type, object, secret = billingFixtureEnv.STRIPE_WEBHOOK_SECRET, id = 'evt_' + randomUUID()) {
      const payload = JSON.stringify({
        id, object: 'event', type, livemode: false, data: { object },
      });
      const signature = signer.webhooks.generateTestHeaderString({ payload, secret });
      return page.request.post(appOrigin + '/api/billing/webhook', {
        headers: { 'Content-Type': 'application/json', 'Stripe-Signature': signature },
        data: payload,
      });
    }
    const periodEnd = Math.floor(Date.now() / 1000) + 86400;
    upstreamSubscription = {
      id: 'sub_fixture', customer: customerId, status: 'active',
      latest_invoice: { status: 'open' }, metadata: { userId: user.id },
      items: { data: [{ price: { id: priceId, recurring: { interval: selection.interval } },
        current_period_end: periodEnd }] },
    };
    checkout.status = 'complete';
    const completion = { ...checkout, subscription: upstreamSubscription.id, payment_status: 'unpaid' };
    const unpaid = await sendEvent('checkout.session.completed', completion);
    assert.equal(unpaid.status(), 200, await unpaid.text());
    const openInvoice = await sendEvent('customer.subscription.updated', upstreamSubscription);
    assert.equal(openInvoice.status(), 200, await openInvoice.text());
    await page.reload();
    await plan('free').waitFor();

    upstreamSubscription.latest_invoice.status = 'paid';
    const paid = { ...completion, payment_status: 'paid' };
    const badSignature = await sendEvent('checkout.session.async_payment_succeeded', paid, 'whsec_WrongFixtureSecret');
    assert.equal(badSignature.status(), 400);
    await page.reload();
    await plan('free').waitFor();

    const deliverPaid = () => sendEvent('checkout.session.async_payment_succeeded', paid,
      billingFixtureEnv.STRIPE_WEBHOOK_SECRET, 'evt_fixture_payment');
    const granted = await deliverPaid();
    assert.equal(granted.status(), 200, await granted.text());
    const replayed = await deliverPaid();
    assert.equal(replayed.status(), 200, await replayed.text());
    await plan(selection.plan).waitFor();
    await page.getByText('Your paid plan is active.', { exact: true }).waitFor();
    const portal = await page.request.post(appOrigin + '/api/billing/portal');
    assert.equal(portal.status(), 200, await portal.text());
    assert.equal((await portal.json()).url, portalUrl);
    const duplicate = await checkoutRequest(selection);
    assert.equal(duplicate.status(), 409, await duplicate.text());

    const portalSelection = selection.plan === 'pro'
      ? { plan: 'unlimited', interval: 'month', price: billingFixtureEnv.STRIPE_PRICE_UNLIMITED }
      : { plan: 'pro', interval: 'year', price: billingFixtureEnv.STRIPE_PRICE_PRO_YEARLY };
    const item = upstreamSubscription.items.data[0];
    item.price = { id: portalSelection.price, recurring: { interval: portalSelection.interval } };
    item.current_period_end = periodEnd + 86_400;
    const switched = await sendEvent('customer.subscription.updated', upstreamSubscription);
    assert.equal(switched.status(), 200, await switched.text());
    await page.goto(appOrigin + '/settings');
    await plan(portalSelection.plan).waitFor();
    assert.equal(readSubscription().stripe_price_id, portalSelection.price);
    assert.equal(readSubscription().billing_interval, portalSelection.interval);
    assert.equal(readSubscription().current_period_end, new Date(item.current_period_end * 1000).toISOString());

    const previouslyActive = structuredClone(upstreamSubscription);
    upstreamInvoice = { id: 'in_fixture_renewal', status: 'open' };
    upstreamSubscription.latest_invoice = upstreamInvoice.id;
    upstreamSubscription.status = 'past_due';
    const paymentFailed = await sendEvent('invoice.payment_failed', {
      ...upstreamInvoice, subscription: upstreamSubscription.id,
    });
    assert.equal(paymentFailed.status(), 200, await paymentFailed.text());
    const outOfOrder = await sendEvent('customer.subscription.updated', previouslyActive);
    assert.equal(outOfOrder.status(), 200, await outOfOrder.text());
    assert.equal(readSubscription().status, 'past_due');
    await page.reload();
    await plan('free').waitFor();

    upstreamSubscription.status = 'active';
    upstreamInvoice.status = 'paid';
    item.current_period_end += 86_400;
    const renewal = {
      ...upstreamInvoice,
      parent: { type: 'subscription_details', subscription_details: { subscription: upstreamSubscription.id } },
    };
    const sendRenewal = () => sendEvent('invoice.paid', renewal, billingFixtureEnv.STRIPE_WEBHOOK_SECRET, 'evt_fixture_renewal');
    subscriptionLookupUnavailable = true;
    const failedDelivery = await sendRenewal();
    assert.equal(failedDelivery.status(), 500, await failedDelivery.text());
    assert.equal(readSubscription().status, 'past_due', 'A failed Stripe lookup cannot change entitlement.');
    subscriptionLookupUnavailable = false;
    const renewalRetry = await sendRenewal();
    assert.equal(renewalRetry.status(), 200, await renewalRetry.text());
    assert.equal(readSubscription().status, 'active');
    assert.equal(readSubscription().current_period_end, new Date(item.current_period_end * 1000).toISOString());
    await page.reload();
    await plan(portalSelection.plan).waitFor();

    upstreamSubscription.cancel_at_period_end = true;
    const scheduled = await sendEvent('customer.subscription.updated', upstreamSubscription);
    assert.equal(scheduled.status(), 200, await scheduled.text());
    await page.reload();
    await plan(portalSelection.plan).waitFor();
    await page.getByText(/Your subscription is set to cancel at the end of the period/).waitFor();

    upstreamSubscription.status = 'canceled';
    const canceled = await sendEvent('customer.subscription.deleted', upstreamSubscription);
    assert.equal(canceled.status(), 200, await canceled.text());
    await page.reload();
    await plan('free').waitFor();
    console.log('Billing lifecycle passed: price mismatch, simultaneous different-plan checkout, replacement after expiration, Checkout reuse, unpaid and invalid-signature rejection, paid entitlement, Customer Portal, plan switch, failed and recovered renewal, and scheduled and completed cancellation.');
  }

  return { handleStripe, verifyLifecycle };
}
