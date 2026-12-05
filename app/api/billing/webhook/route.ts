import { NextResponse } from 'next/server';
import type Stripe from 'stripe';
import { createAdminClient } from '@/lib/supabase/admin';
import { subscriptionPriceMetadata } from '@/lib/billing/subscription-price-metadata';
import { checkoutCanSyncFromPaymentStatus, entitlementSafeSubscriptionStatus, subscriptionIdFromInvoice, type LatestInvoicePayment } from '@/lib/billing/invoice-payment-policy';
import { shouldApplySubscriptionUpdate, resolveBoundSubscriptionUserId } from '@/lib/billing/webhook-ownership';
import { getStripe, planForPriceId, type PaidPlan } from '@/lib/stripe';
import { stripeEventMatchesApiMode } from '@/lib/billing/stripe-event-mode';

export const runtime = 'nodejs';

type SubscriptionLike = {
  id: string;
  customer: string | { id?: string };
  status: string;
  cancel_at_period_end?: boolean;
  current_period_end?: number;
  latest_invoice?: string | ({ id?: string } & NonNullable<LatestInvoicePayment>);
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
  const customerId = customerIdOf(subscription);
  if (!customerId) {
    throw new Error('A signed subscription event did not include a Stripe customer.');
  }

  const admin = createAdminClient();
  // This Stripe account also receives events from the old Lovable site.
  // Checkout registers the authenticated user's customer in the new database
  // BEFORE creating any Stripe Checkout session. Metadata cannot create a
  // binding or override the verified customer-to-user relationship.
  const { data: existingCustomer, error: lookupError } = await admin.from('subscriptions')
    .select('user_id,stripe_subscription_id,status')
    .eq('stripe_customer_id', customerId)
    .maybeSingle();
  if (lookupError) throw lookupError;
  const userId = resolveBoundSubscriptionUserId(existingCustomer?.user_id, subscription.metadata?.userId);
  if (!userId) {
    // Events from legacy/unrelated Stripe customers must not create accounts
    // or subscription entitlements in the standalone app.
    return;
  }

  const plan = planOf(subscription);
  if (!plan) {
    // An account already bound to ChatOTL purchased an unknown price.
    // Fail (and allow Stripe's retry policy) rather than silently grant
    // or acknowledge an incorrect subscription entitlement.
    throw new Error('A linked ChatOTL subscription has an unknown Stripe price.');
  }

  if (!shouldApplySubscriptionUpdate(
    existingCustomer?.stripe_subscription_id,
    existingCustomer?.status,
    subscription.id,
    subscription.status,
  )) {
    // An older subscription's late update/cancellation must not overwrite
    // a newer subscription. Repeated deliveries are safe (same ID is allowed).
    return;
  }

  const billing = subscriptionPriceMetadata(subscription.items?.data?.[0]?.price, [
    process.env.STRIPE_PRICE_PRO_YEARLY,
    process.env.STRIPE_PRICE_UNLIMITED_YEARLY,
  ]);
  let latestInvoice: LatestInvoicePayment = null;
  if (subscription.status === 'active') {
    const invoiceRef = subscription.latest_invoice;
    if (typeof invoiceRef === 'string') {
      latestInvoice = await getStripe().invoices.retrieve(invoiceRef);
    } else if (invoiceRef && typeof invoiceRef === 'object') {
      latestInvoice = invoiceRef;
    }
  }
  const safeStatus = entitlementSafeSubscriptionStatus(subscription.status, latestInvoice);

  const endTimestamp = subscription.current_period_end ?? subscription.items?.data?.[0]?.current_period_end;
  const periodEnd = endTimestamp ? new Date(endTimestamp * 1000).toISOString() : null;

  const { error } = await admin.from('subscriptions').upsert(
    {
      user_id: userId,
      plan,
      status: safeStatus,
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

  let event: Stripe.Event;
  try {
    event = getStripe().webhooks.constructEvent(await request.text(), signature, webhookSecret);
  } catch {
    return NextResponse.json({ error: 'Invalid Stripe webhook signature or payload.' }, { status: 400 });
  }

  // Reject signed test events on live billing and vice versa before touching the database.
  if (!stripeEventMatchesApiMode(event.livemode, process.env.STRIPE_SECRET_KEY)) {
    return NextResponse.json({ error: 'Stripe webhook mode does not match this endpoint.' }, { status: 400 });
  }

  try {
    const stripe = getStripe();
    if (
      event.type === 'checkout.session.completed' ||
      event.type === 'checkout.session.async_payment_succeeded'
    ) {
      const session = event.data.object;
      const subscriptionId =
        typeof session.subscription === 'string'
          ? session.subscription
          : session.subscription?.id;

      // Checkout may complete while an asynchronous debit is still unpaid.
      // Never grant paid access until payment succeeds.
      if (subscriptionId && checkoutCanSyncFromPaymentStatus(event.type, session.payment_status)) {
        const subscription = await stripe.subscriptions.retrieve(subscriptionId, {
          expand: ['latest_invoice'],
        });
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
        : (await stripe.subscriptions.retrieve(eventSubscription.id, {
            expand: ['latest_invoice'],
          })) as unknown as SubscriptionLike;
      await syncSubscription(current);
    }

    if (event.type === 'invoice.paid' || event.type === 'invoice.payment_failed') {
      const subscriptionId = subscriptionIdFromInvoice(event.data.object);
      if (subscriptionId) {
        const subscription = await stripe.subscriptions.retrieve(subscriptionId, {
          expand: ['latest_invoice'],
        });
        await syncSubscription(subscription as unknown as SubscriptionLike);
      }
    }

    return NextResponse.json({ received: true });
  } catch (error) {
    console.error('[ChatOTL] Stripe webhook processing failed:', error);
    return NextResponse.json(
      { error: 'Stripe webhook could not be processed.' },
      { status: 500 },
    );
  }
}
