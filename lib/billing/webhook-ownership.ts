/**
 * Stripe is shared with the legacy Lovable deployment. Only Stripe customers
 * already linked to an account in the NEW standalone database can receive
 * entitlements here. Subscription metadata alone is never authorization.
 */
export function resolveBoundSubscriptionUserId(
  boundUserId: string | null | undefined,
  metadataUserId: string | null | undefined,
): string | null {
  if (!boundUserId) return null;
  if (metadataUserId && metadataUserId !== boundUserId) {
    throw new Error('Stripe subscription metadata does not match the linked account.');
  }
  return boundUserId;
}

/** A late cancellation must not downgrade a newer subscription for that user. */
export function isSupersededCancellation(
  currentSubscriptionId: string | null | undefined,
  eventSubscriptionId: string,
  eventStatus: string,
): boolean {
  return eventStatus === 'canceled'
    && Boolean(currentSubscriptionId)
    && currentSubscriptionId !== eventSubscriptionId;
}
