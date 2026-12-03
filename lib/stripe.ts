import Stripe from 'stripe';
import { stripePriceIds } from '@/lib/billing/checkout-policy';

let stripeClient: Stripe | null = null;

export function getStripe() {
  if (stripeClient) return stripeClient;

  const secretKey = process.env.STRIPE_SECRET_KEY;
  if (!secretKey) throw new Error('Missing STRIPE_SECRET_KEY.');

  stripeClient = new Stripe(secretKey);
  return stripeClient;
}

export type PaidPlan = 'pro' | 'unlimited';
export type BillingInterval = 'month' | 'year';

export function priceIdForPlan(plan: PaidPlan, interval: BillingInterval = 'month') {
  const priceId = stripePriceIds(process.env)[plan][interval];

  if (!priceId) {
    throw new Error(`Missing Stripe price ID for ${plan}.`);
  }

  return priceId;
}

export function planForPriceId(priceId: string | null | undefined): PaidPlan | null {
  if (!priceId) return null;
  const ids = stripePriceIds(process.env);
  if (priceId === ids.pro.month || priceId === ids.pro.year) return 'pro';
  if (priceId === ids.unlimited.month || priceId === ids.unlimited.year) return 'unlimited';
  return null;
}
