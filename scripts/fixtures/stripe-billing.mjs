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
const checkoutId = 'cs_test_fixture';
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
  let upstreamSubscription = null;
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
        json({ id, active: true, currency: 'usd', type: 'recurring', billing_scheme: 'per_unit', unit_amount,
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
        json(jsonList(checkout?.status === 'open' ? [checkout] : []));
        return;
      }
      if (upstreamSubscription && path === '/fixture/stripe/v1/subscriptions/' + upstreamSubscription.id) {
        json(upstreamSubscription);
        return;
      }
    }
    if (request.method === 'POST') {
      let raw = '';
      for await (const chunk of request) raw += chunk;
      const form = new URLSearchParams(raw);
      if (path === '/fixture/stripe/v1/customers') {
        assert.equal(customerCreated, false, 'Checkout must reuse the registered customer.');
        assert.equal(form.get('metadata[supabase_user_id]'), user.id);
        customerCreated = true;
        json({ id: customerId });
        return;
      }
      if (path === '/fixture/stripe/v1/checkout/sessions') {
        assert.equal(checkout, null, 'A repeat checkout must reuse the open session.');
        assert.equal(form.get('mode'), 'subscription');
        assert.equal(form.get('customer'), customerId);
        assert.equal(form.get('line_items[0][price]'), billingFixtureEnv.STRIPE_PRICE_PRO_YEARLY);
        assert.equal(form.get('metadata[userId]'), user.id);
        assert.equal(form.get('subscription_data[metadata][userId]'), user.id);
        checkout = {
          id: checkoutId, url: checkoutUrl, status: 'open', mode: 'subscription',
          metadata: { userId: user.id, plan: 'pro', interval: 'year', priceId: form.get('metadata[priceId]') },
        };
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

  async function verifyLifecycle(page, appOrigin) {
    const checkoutRequest = () => page.request.post(appOrigin + '/api/billing/checkout', {
      data: { plan: 'pro', interval: 'year' },
    });
    const first = await checkoutRequest();
    assert.equal(first.status(), 200, await first.text());
    assert.equal((await first.json()).url, checkoutUrl);
    const retry = await checkoutRequest();
    assert.equal(retry.status(), 200, await retry.text());
    assert.equal((await retry.json()).url, checkoutUrl);
    await page.goto(appOrigin + '/settings');
    const plan = (name) => page.getByRole('heading', { name: new RegExp('^' + name + '
    await plan('Free').waitFor();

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
      items: { data: [{ price: { id: billingFixtureEnv.STRIPE_PRICE_PRO_YEARLY, recurring: { interval: 'year' } },
        current_period_end: periodEnd }] },
    };
    checkout.status = 'complete';
    const completion = { ...checkout, subscription: upstreamSubscription.id, payment_status: 'unpaid' };
    const unpaid = await sendEvent('checkout.session.completed', completion);
    assert.equal(unpaid.status(), 200, await unpaid.text());
    const openInvoice = await sendEvent('customer.subscription.updated', upstreamSubscription);
    assert.equal(openInvoice.status(), 200, await openInvoice.text());
    await page.reload();
    await plan('Free').waitFor();

    upstreamSubscription.latest_invoice.status = 'paid';
    const paid = { ...completion, payment_status: 'paid' };
    const badSignature = await sendEvent('checkout.session.async_payment_succeeded', paid, 'whsec_WrongFixtureSecret');
    assert.equal(badSignature.status(), 400);
    await page.reload();
    await plan('Free').waitFor();

    const deliverPaid = () => sendEvent('checkout.session.async_payment_succeeded', paid,
      billingFixtureEnv.STRIPE_WEBHOOK_SECRET, 'evt_fixture_payment');
    const granted = await deliverPaid();
    assert.equal(granted.status(), 200, await granted.text());
    const replayed = await deliverPaid();
    assert.equal(replayed.status(), 200, await replayed.text());
    await page.reload();
    await plan('Pro').waitFor();
    const portal = await page.request.post(appOrigin + '/api/billing/portal');
    assert.equal(portal.status(), 200, await portal.text());
    assert.equal((await portal.json()).url, portalUrl);
    const duplicate = await checkoutRequest();
    assert.equal(duplicate.status(), 409, await duplicate.text());

    upstreamSubscription.status = 'canceled';
    const canceled = await sendEvent('customer.subscription.deleted', upstreamSubscription);
    assert.equal(canceled.status(), 200, await canceled.text());
    await page.reload();
    await plan('Free').waitFor();
    console.log('Billing lifecycle passed: Checkout reuse, unpaid and invalid-signature rejection, paid entitlement, billing portal, duplicate protection, and cancellation.');
  }

  return { handleStripe, verifyLifecycle };
}
, 'i') });
    await plan('Free').waitFor();

    const signer = new Stripe(billingFixtureEnv.STRIPE_SECRET_KEY);
    async function sendEvent(type, object, secret = billingFixtureEnv.STRIPE_WEBHOOK_SECRET) {
      const payload = JSON.stringify({
        id: 'evt_' + randomUUID(), object: 'event', type, livemode: false, data: { object },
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
      items: { data: [{ price: { id: billingFixtureEnv.STRIPE_PRICE_PRO_YEARLY, recurring: { interval: 'year' } },
        current_period_end: periodEnd }] },
    };
    checkout.status = 'complete';
    const completion = { ...checkout, subscription: upstreamSubscription.id, payment_status: 'unpaid' };
    const unpaid = await sendEvent('checkout.session.completed', completion);
    assert.equal(unpaid.status(), 200, await unpaid.text());
    const openInvoice = await sendEvent('customer.subscription.updated', upstreamSubscription);
    assert.equal(openInvoice.status(), 200, await openInvoice.text());
    await page.reload();
    await plan('Free').waitFor();

    upstreamSubscription.latest_invoice.status = 'paid';
    const paid = { ...completion, payment_status: 'paid' };
    const badSignature = await sendEvent('checkout.session.async_payment_succeeded', paid, 'whsec_WrongFixtureSecret');
    assert.equal(badSignature.status(), 400);
    await page.reload();
    await plan('Free').waitFor();

    const granted = await sendEvent('checkout.session.async_payment_succeeded', paid);
    assert.equal(granted.status(), 200, await granted.text());
    const replayed = await sendEvent('checkout.session.async_payment_succeeded', paid);
    assert.equal(replayed.status(), 200, await replayed.text());
    await page.reload();
    await plan('Pro').waitFor();
    const portal = await page.request.post(appOrigin + '/api/billing/portal');
    assert.equal(portal.status(), 200, await portal.text());
    assert.equal((await portal.json()).url, portalUrl);
    const duplicate = await checkoutRequest();
    assert.equal(duplicate.status(), 409, await duplicate.text());

    upstreamSubscription.status = 'canceled';
    const canceled = await sendEvent('customer.subscription.deleted', upstreamSubscription);
    assert.equal(canceled.status(), 200, await canceled.text());
    await page.reload();
    await plan('Free').waitFor();
    console.log('Billing lifecycle passed: Checkout reuse, unpaid and invalid-signature rejection, paid entitlement, billing portal, duplicate protection, and cancellation.');
  }

  return { handleStripe, verifyLifecycle };
}
