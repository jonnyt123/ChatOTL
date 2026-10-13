import { NextResponse } from 'next/server';
import { createAdminClient } from '@/lib/supabase/admin';
import { subscriptionPriceMetadata } from '@/lib/billing/subscription-price-metadata';
import { getStripe, planForPriceId, type PaidPlan } from '@/lib/stripe';

export const runtime = 'nodejs';

type SubscriptionLike = {
  id: string;
  customer: string | { id?: string };
  status: string;
  cancel_at_period_end?: boolean;
  current_period_end?: number;
  metadata?: Record<string, string>;
  items?: {
    data?: Array<{
      price?: { id?: string; recurring?: { interval?: string | null } | null };
      current_period_end?: number;
    }>;
  };
};

function customerIdOf(subscription: SubscriptionLike) {
  return typeof subscription.customer === 'string'
    ? subscription.customer
    : subscription.customer?.id ?? null;
}

function planOf(subscription: SubscriptionLike): PaidPlan | null {
  const priceId = subscription.items?.data?.[0]?.price?.id;
  return planForPriceId(priceId);
}

async function syncSubscription(subscription: SubscriptionLike) {
  const plan = planOf(subscription);
  const customerId = customerIdOf(subscription);
  if (!plan || !customerId) return;

  const admin = createAdminClient();
  let userId = subscription.metadata?.userId;
  if (!userId) {
    const { data: existingCustomer, error: lookupError } = await admin.from('subscriptions')
      .select('user_id').eq('stripe_customer_id', customerId).maybeSingle();
    if (lookupError) throw lookupError;
    userId = existingCustomer?.user_id;
  }
  if (!userId) return;

  // A delayed deletion of an old subscription must not cancel a newer subscription.
  if (subscription.status === 'canceled') {
    const { data: existingRow, error: currentError } = await admin.from('subscriptions')
      .select('stripe_subscription_id').eq('user_id', userId).maybeSingle();
    if (currentError) throw currentError;
    if (existingRow?.stripe_subscription_id && existingRow.stripe_subscription_id !== subscription.id) return;
  }

  const billing = subscriptionPriceMetadata(subscription.items?.data?.[0]?.price, [
    process.env.STRIPE_PRICE_PRO_YEARLY,
    process.env.STRIPE_PRICE_UNLIMITED_YEARLY,
  ]);
  const endTimestamp = subscription.current_period_end ?? subscription.items?.data?.[0]?.current_period_end;
  const periodEnd = endTimestamp ? new Date(endTimestamp * 1000).toISOString() : null;

  const { error } = await admin.from('subscriptions').upsert(
    {
      user_id: userId,
      plan,
      status: subscription.status,
      stripe_customer_id: customerId,
      stripe_subscription_id: subscription.id,
      stripe_price_id: billing.stripe_price_id,
      billing_interval: billing.billing_interval,
      current_period_end: periodEnd,
      cancel_at_period_end: Boolean(subscription.cancel_at_period_end),
      updated_at: new Date().toISOString(),
    },
    { onConflict: 'user_id' },
  );

  if (error) throw error;
}

export async function POST(request: Request) {
  const signature = request.headers.get('stripe-signature');
  const webhookSecret = process.env.STRIPE_WEBHOOK_SECRET;

  if (!signature || !webhookSecret) {
    return NextResponse.json({ error: 'Stripe webhook configuration is incomplete.' }, { status: 400 });
  }

  try {
    const stripe = getStripe();
    const payload = await request.text();
    const event = stripe.webhooks.constructEvent(payload, signature, webhookSecret);

    if (event.type === 'checkout.session.completed') {
      const session = event.data.object;
      const subscriptionId =
        typeof session.subscription === 'string'
          ? session.subscription
          : session.subscription?.id;

      if (subscriptionId) {
        const subscription = await stripe.subscriptions.retrieve(subscriptionId);
        await syncSubscription(subscription as unknown as SubscriptionLike);
      }
    }

    if (
      event.type === 'customer.subscription.created' ||
      event.type === 'customer.subscription.updated' ||
      event.type === 'customer.subscription.deleted'
    ) {
      const eventSubscription = event.data.object as unknown as SubscriptionLike;
      // Re-fetch current state: delayed/out-of-order webhooks must not restore stale entitlements.
      const current = event.type === 'customer.subscription.deleted'
        ? eventSubscription
        : (await stripe.subscriptions.retrieve(eventSubscription.id)) as unknown as SubscriptionLike;
      await syncSubscription(current);
    }

    return NextResponse.json({ received: true });
  } catch (error) {
    console.error('[ChatOTL] Stripe webhook processing failed:', error);
    return NextResponse.json(
      { error: 'Stripe webhook could not be processed.' },
      { status: 400 },
    );
  }
}
