import { NextResponse } from 'next/server';
import Stripe from 'stripe';
import { checkoutEnabled, hasManagedSubscription, parseCheckoutSelection, stripePriceMatches } from '@/lib/billing/checkout-policy';
import { PAID_PRICE_USD_CENTS } from '@/lib/billing/plan-prices';
import { modeFromStripeApiKey } from '@/lib/billing/stripe-event-mode';
import { checkoutIdempotencyKey, pendingCheckoutDecision } from '@/lib/billing/pending-checkout';
import { getSiteUrl } from '@/lib/site-url';
import { createAdminClient } from '@/lib/supabase/admin';
import { createClient } from '@/lib/supabase/server';
import { getStripe, hasCheckoutConfiguration, priceIdForPlan } from '@/lib/stripe';

function checkoutAvailable() {
  return checkoutEnabled(process.env.STRIPE_CHECKOUT_ENABLED) &&
    modeFromStripeApiKey(process.env.STRIPE_SECRET_KEY) !== null &&
    hasCheckoutConfiguration(process.env);
}

function checkoutConflict() {
  return NextResponse.json({
    error: 'A checkout is already open or starting for this account. Retry shortly or use the existing Checkout link.',
  }, { status: 409 });
}

export async function GET() {
  return NextResponse.json(
    { enabled: checkoutAvailable() },
    { headers: { 'Cache-Control': 'no-store' } },
  );
}

export async function POST(request: Request) {
  try {
    const supabase = await createClient();
    const {
      data: { user },
    } = await supabase.auth.getUser();

    if (!user) return NextResponse.json({ error: 'Unauthorized.' }, { status: 401 });

    // Keep billing disabled until the NEW standalone Supabase project's
    // subscription entitlements and signed Stripe webhook delivery are verified.
    // Do not accept a payment that cannot unlock the customer's subscription.
    if (!checkoutAvailable()) {
      return NextResponse.json(
        { error: 'Checkout is temporarily unavailable while billing is being upgraded. No charge has been made.' },
        { status: 503, headers: { 'Retry-After': '3600' } },
      );
    }

    const selection = parseCheckoutSelection(await request.json().catch(() => null));
    if (!selection) {
      return NextResponse.json({ error: 'Choose Pro or Unlimited and a monthly or yearly term.' }, { status: 400 });
    }

    const { plan, interval } = selection;
    const stripe = getStripe();
    const priceId = priceIdForPlan(plan, interval);
    const price = await stripe.prices.retrieve(priceId);
    if (!stripePriceMatches(price, PAID_PRICE_USD_CENTS[plan][interval], interval)) {
      console.error('[ChatOTL] Checkout price does not match the published plan:', plan, interval);
      return NextResponse.json(
        { error: 'This plan is temporarily unavailable. No checkout was started.' },
        { status: 503 },
      );
    }

    const admin = createAdminClient();
    const siteUrl = getSiteUrl();

    const userId = user.id;
    function lookupCustomer() {
      return admin.from('subscriptions').select('stripe_customer_id').eq('user_id', userId).maybeSingle();
    }

    const { data: subscriptionRow, error: subscriptionError } = await lookupCustomer();
    if (subscriptionError) throw subscriptionError;

    let customerId: string | null = subscriptionRow?.stripe_customer_id ?? null;
    if (!customerId) {
      const customer = await stripe.customers.create(
        {
          email: user.email ?? undefined,
          metadata: { supabase_user_id: userId },
        },
        { idempotencyKey: `chatotl-stripe-customer-${userId}` },
      );

      if (!subscriptionRow) {
        const { error: insertError } = await admin.from('subscriptions').upsert({
          user_id: userId,
          plan: 'free',
          status: 'inactive',
          stripe_customer_id: customer.id,
          updated_at: new Date().toISOString(),
        }, { onConflict: 'user_id', ignoreDuplicates: true });
        if (insertError) throw insertError;
      }

      // Fill a missing binding without overwriting a plan changed by a concurrent webhook.
      const { error: bindError } = await admin.from('subscriptions')
        .update({ stripe_customer_id: customer.id, updated_at: new Date().toISOString() })
        .eq('user_id', userId)
        .is('stripe_customer_id', null);
      if (bindError) throw bindError;

      const { data: bound, error: lookupError } = await lookupCustomer();
      if (lookupError || !bound?.stripe_customer_id) throw lookupError ?? new Error('Could not bind Stripe customer.');
      customerId = bound.stripe_customer_id;
    }
    if (!customerId) throw new Error('Missing Stripe customer binding.');

    // Stripe lists the newest Checkout first. The observed session anchors
    // creation across plan changes and retries, rather than a changing time bucket.
    const latest = (await stripe.checkout.sessions.list({ customer: customerId, limit: 1 })).data[0];
    const pending = await stripe.checkout.sessions.list({
      customer: customerId,
      status: 'open',
      limit: 100,
    });

    // Check the authoritative subscription after the session reads. If an
    // observed Checkout completed meanwhile, its subscription blocks a second one.
    const existing = await stripe.subscriptions.list({
      customer: customerId,
      status: 'all',
      limit: 100,
    });
    if (existing.has_more || hasManagedSubscription(existing.data.map((item) => item.status))) {
      return NextResponse.json(
        { error: 'Check your existing subscriptions in Settings before starting another checkout.' },
        { status: 409 },
      );
    }

    if (pending.has_more) {
      return NextResponse.json(
        { error: 'Too many pending Checkout sessions. Contact support before starting another payment.' },
        { status: 409 },
      );
    }
    const openSessions = pending.data;
    const observedSessions = latest && !openSessions.some(({ id }) => id === latest.id)
      ? [...openSessions, latest]
      : openSessions;
    const existingCheckout = pendingCheckoutDecision(observedSessions, userId, plan, interval, priceId);
    if (existingCheckout.kind === 'reuse') {
      return NextResponse.json({ url: existingCheckout.url });
    }
    if (existingCheckout.kind === 'conflict') return checkoutConflict();

    const session = await stripe.checkout.sessions.create({
      mode: 'subscription',
      customer: customerId,
      line_items: [{ price: priceId, quantity: 1 }],
      allow_promotion_codes: true,
      success_url: `${siteUrl}/settings?billing=success`,
      cancel_url: `${siteUrl}/pricing?billing=cancelled`,
      metadata: {
        userId: user.id,
        plan,
        interval,
        priceId,
      },
      subscription_data: {
        metadata: {
          userId: user.id,
          plan,
          interval,
        },
      },
    }, {
      idempotencyKey: checkoutIdempotencyKey(customerId, latest?.id),
    });

    if (!session.url) throw new Error('Stripe did not return a checkout URL.');
    return NextResponse.json({ url: session.url });
  } catch (error) {
    if (error instanceof Stripe.errors.StripeError &&
        (error.type === 'StripeIdempotencyError' || error.code === 'idempotency_key_in_use')) {
      return checkoutConflict();
    }
    console.error('[ChatOTL] Checkout failed:', error);
    return NextResponse.json(
      { error: 'Could not start checkout.' },
      { status: 500 },
    );
  }
}
