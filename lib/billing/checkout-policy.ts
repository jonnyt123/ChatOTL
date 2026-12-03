/**
 * Until the NEW standalone ChatOTL database and its live Stripe webhook have
 * passed end-to-end verification, checkout must fail closed. This avoids charging customers on an
 * application that cannot yet grant their paid entitlements.
 */
export function checkoutEnabled(value: string | undefined) {
  return value === 'true';
}

export function stripePriceIds(env: NodeJS.ProcessEnv) {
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
    env.SUPABASE_SERVICE_ROLE_KEY?.trim() &&
    prices.every((price) => /^price_[a-zA-Z0-9]+$/.test(price ?? '')) &&
    new Set(prices).size === prices.length,
  );
}

export function parseCheckoutSelection(body: unknown) {
  if (!body || typeof body !== 'object') return null;
  const { plan, interval = 'month' } = body as Record<string, unknown>;
  if (plan !== 'pro' && plan !== 'unlimited') return null;
  if (interval !== 'month' && interval !== 'year') return null;
  return { plan, interval } as const;
}

type CheckoutPrice = {
  active: boolean;
  currency: string;
  type: string;
  billing_scheme: string;
  unit_amount: number | null;
  recurring: {
    interval: string;
    interval_count: number;
    usage_type: string;
  } | null;
};

export function stripePriceMatches(price: CheckoutPrice, amount: number, interval: 'month' | 'year') {
  return price.active &&
    price.currency === 'usd' &&
    price.type === 'recurring' &&
    price.billing_scheme === 'per_unit' &&
    price.unit_amount === amount &&
    price.recurring?.interval === interval &&
    price.recurring.interval_count === 1 &&
    price.recurring.usage_type === 'licensed';
}

/**
 * A customer should never be sent to a second subscription checkout while an
 * existing subscription still needs attention or management in Stripe.
 */
export function hasManagedSubscription(statuses: readonly string[]) {
  return statuses.some((status) =>
    [
      'active',
      'trialing',
      'past_due',
      'unpaid',
      'paused',
      'incomplete',
    ].includes(status),
  );
}
