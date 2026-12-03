import type { BillingInterval, PaidPlan } from '@/lib/stripe';

export type PendingCheckoutSession = {
  status?: string | null;
  mode?: string | null;
  url?: string | null;
  metadata?: Record<string, string> | null;
};

export type PendingCheckoutDecision =
  | { kind: 'none' }
  | { kind: 'reuse'; url: string }
  | { kind: 'conflict' };

/**
 * A customer must not have competing open subscription Checkouts.
 * Reuse a same-plan session instead of repeatedly creating a payment link.
 * Fail closed when there is an open session for a different plan or one whose
 * ownership/price metadata cannot be established.
 */
export function pendingCheckoutDecision(
  sessions: readonly PendingCheckoutSession[],
  userId: string,
  plan: PaidPlan,
  interval: BillingInterval,
  priceId: string,
): PendingCheckoutDecision {
  const open = sessions.filter((session) =>
    session.status === 'open' && session.mode === 'subscription',
  );
  if (open.length === 0) return { kind: 'none' };
  if (open.length !== 1) return { kind: 'conflict' };

  const session = open[0];
  if (
    session.url &&
    session.metadata?.userId === userId &&
    session.metadata?.plan === plan &&
    session.metadata?.interval === interval &&
    session.metadata?.priceId === priceId
  ) {
    return { kind: 'reuse', url: session.url };
  }
  return { kind: 'conflict' };
}

/** Concurrent selections for one customer and one observed session share a Stripe key. */
export function checkoutIdempotencyKey(customerId: string, latestSessionId?: string) {
  return `chatotl-checkout-v2-${customerId}-${latestSessionId ?? 'first'}`;
}
