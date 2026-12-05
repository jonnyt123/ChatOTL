import Stripe from 'stripe';
import { getSupabaseAdminKey } from './supabase/admin-key.mjs';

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

function stripePriceIds(env: NodeJS.ProcessEnv) {
  return {
    pro: { month: env.STRIPE_PRICE_PRO, year: env.STRIPE_PRICE_PRO_YEARLY },
    unlimited: { month: env.STRIPE_PRICE_UNLIMITED, year: env.STRIPE_PRICE_UNLIMITED_YEARLY },
  };
}

export function hasCheckoutConfiguration(env: NodeJS.ProcessEnv) {
  const { pro, unlimited } = stripePriceIds(env);
  const prices = [pro.month, pro.year, unlimited.month, unlimited.year];
  return Boolean(
    env.STRIPE_SECRET_KEY?.trim() &&
    /^whsec_[a-zA-Z0-9]+$/.test(env.STRIPE_WEBHOOK_SECRET ?? '') &&
    getSupabaseAdminKey(env) &&
    prices.every((price) => /^price_[a-zA-Z0-9]+$/.test(price ?? '')) &&
    new Set(prices).size === prices.length,
  );
}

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
