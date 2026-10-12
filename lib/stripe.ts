import Stripe from 'stripe';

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
  const priceId = interval === 'year'
    ? plan === 'pro' ? process.env.STRIPE_PRICE_PRO_YEARLY : process.env.STRIPE_PRICE_UNLIMITED_YEARLY
    : plan === 'pro' ? process.env.STRIPE_PRICE_PRO : process.env.STRIPE_PRICE_UNLIMITED;

  if (!priceId) {
    throw new Error(`Missing Stripe price ID for ${plan}.`);
  }

  return priceId;
}

export function planForPriceId(priceId: string | null | undefined): PaidPlan | null {
  if (!priceId) return null;
  if (priceId === process.env.STRIPE_PRICE_PRO || priceId === process.env.STRIPE_PRICE_PRO_YEARLY) return 'pro';
  if (priceId === process.env.STRIPE_PRICE_UNLIMITED || priceId === process.env.STRIPE_PRICE_UNLIMITED_YEARLY) return 'unlimited';
  return null;
}
