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

export function priceIdForPlan(plan: PaidPlan) {
  const priceId =
    plan === 'pro'
      ? process.env.STRIPE_PRICE_PRO
      : process.env.STRIPE_PRICE_UNLIMITED;

  if (!priceId) {
    throw new Error(`Missing Stripe price ID for ${plan}.`);
  }

  return priceId;
}

export function planForPriceId(priceId: string | null | undefined): PaidPlan | null {
  if (!priceId) return null;
  if (priceId === process.env.STRIPE_PRICE_PRO) return 'pro';
  if (priceId === process.env.STRIPE_PRICE_UNLIMITED) return 'unlimited';
  return null;
}
