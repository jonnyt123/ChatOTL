/**
 * Until the NEW standalone ChatOTL database and its live Stripe webhook have
 * passed end-to-end verification, checkout must fail closed. This avoids charging customers on an
 * application that cannot yet grant their paid entitlements.
 */
export function checkoutEnabled(value: string | undefined) {
  return value === 'true';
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
