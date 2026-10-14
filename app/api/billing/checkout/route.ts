import { NextResponse } from 'next/server';
import { checkoutEnabled, hasManagedSubscription } from '@/lib/billing/checkout-policy';
import { checkoutIdempotencyKey, pendingCheckoutDecision } from '@/lib/billing/pending-checkout';
import { getSiteUrl } from '@/lib/site-url';
import { createAdminClient } from '@/lib/supabase/admin';
import { createClient } from '@/lib/supabase/server';
import { getStripe, priceIdForPlan, type PaidPlan } from '@/lib/stripe';

export async function GET() {
  return NextResponse.json(
    { enabled: checkoutEnabled(process.env.STRIPE_CHECKOUT_ENABLED) },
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
    if (!checkoutEnabled(process.env.STRIPE_CHECKOUT_ENABLED)) {
      return NextResponse.json(
        { error: 'Checkout is temporarily unavailable while billing is being upgraded. No charge has been made.' },
        { status: 503, headers: { 'Retry-After': '3600' } },
      );
    }

    const body = await request.json();
    const plan = body.plan === 'pro' || body.plan === 'unlimited' ? (body.plan as PaidPlan) : null;
    if (!plan) return NextResponse.json({ error: 'Choose Pro or Unlimited.' }, { status: 400 });

    const interval = body.interval === 'year' ? 'year' : 'month';
    const stripe = getStripe();
    const admin = createAdminClient();
    const priceId = priceIdForPlan(plan, interval);
    const siteUrl = getSiteUrl();

    const { data: subscriptionRow, error: subscriptionError } = await admin
      .from('subscriptions')
      .select('stripe_customer_id')
      .eq('user_id', user.id)
      .maybeSingle();

    if (subscriptionError) throw subscriptionError;

    let customerId = subscriptionRow?.stripe_customer_id as string | null | undefined;
    if (customerId) {
      // Stripe, not a possibly delayed webhook mirror, is the billing source
      // of truth. Prevent accidental double subscriptions from repeat clicks.
      const existing = await stripe.subscriptions.list({
        customer: customerId,
        status: 'all',
        limit: 100,
      });
      if (hasManagedSubscription(existing.data.map((item) => item.status))) {
        return NextResponse.json(
          { error: 'You already have a subscription. Manage it from Settings rather than starting another checkout.' },
          { status: 409 },
        );
      }
    } else {
      const customer = await stripe.customers.create(
        {
          email: user.email ?? undefined,
          metadata: { supabase_user_id: user.id },
        },
        { idempotencyKey: `chatotl-stripe-customer-${user.id}` },
      );
      customerId = customer.id;

      const { error: customerSaveError } = await admin.from('subscriptions').upsert(
        {
          user_id: user.id,
          plan: 'free',
          status: 'inactive',
          stripe_customer_id: customerId,
          updated_at: new Date().toISOString(),
        },
        { onConflict: 'user_id' },
      );
      if (customerSaveError) throw customerSaveError;
    }

    // Guard the interval before a paid subscription exists: duplicate clicks
    // could otherwise create several independent open Checkout links.
    const pending = await stripe.checkout.sessions.list({
      customer: customerId,
      status: 'open',
      limit: 100,
    });
    if (pending.has_more) {
      return NextResponse.json(
        { error: 'Too many pending Checkout sessions. Contact support before starting another payment.' },
        { status: 409 },
      );
    }
    const existingCheckout = pendingCheckoutDecision(pending.data, user.id, plan, interval);
    if (existingCheckout.kind === 'reuse') {
      return NextResponse.json({ url: existingCheckout.url });
    }
    if (existingCheckout.kind === 'conflict') {
      return NextResponse.json(
        { error: 'A different Checkout session is already open for this account. Complete it or allow it to expire before starting another plan.' },
        { status: 409 },
      );
    }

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
      },
      subscription_data: {
        metadata: {
          userId: user.id,
          plan,
          interval,
        },
      },
    }, {
      idempotencyKey: checkoutIdempotencyKey(user.id, plan, interval, Date.now()),
    });

    if (!session.url) throw new Error('Stripe did not return a checkout URL.');
    return NextResponse.json({ url: session.url });
  } catch (error) {
    console.error('[ChatOTL] Checkout failed:', error);
    return NextResponse.json(
      { error: 'Could not start checkout.' },
      { status: 500 },
    );
  }
}
