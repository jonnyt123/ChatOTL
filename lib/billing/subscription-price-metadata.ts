export type RecurringPrice = {
  id?: string;
  recurring?: { interval?: string | null } | null;
};

export type AnnualPriceIds = readonly (string | undefined)[];

/**
 * Map Stripe's subscription item to metadata persisted with the entitlement.
 * The actual recurring interval takes precedence; yearly price IDs are a
 * compatibility fallback for trimmed/older Stripe webhook fixtures.
 */
export function subscriptionPriceMetadata(
  price: RecurringPrice | null | undefined,
  annualPriceIds: AnnualPriceIds = [],
) {
  const stripe_price_id = price?.id ?? null;
  const interval = price?.recurring?.interval;
  const billing_interval =
    interval === 'month' || interval === 'year'
      ? interval
      : stripe_price_id && annualPriceIds.includes(stripe_price_id)
        ? 'year'
        : stripe_price_id
          ? 'month'
          : null;
  return { stripe_price_id, billing_interval };
}
