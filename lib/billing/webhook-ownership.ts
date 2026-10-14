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

/**
 * Apply updates for the subscription already recorded for this user.
 *
 * A new Stripe subscription can replace a terminated one, but events from any
 * other subscription must not replace an active, trialing, past-due, paused or
 * otherwise managed subscription. This also rejects late active/updated events
 * from a superseded subscription, not just late cancellation events.
 */
export function shouldApplySubscriptionUpdate(
  currentSubscriptionId: string | null | undefined,
  currentStatus: string | null | undefined,
  incomingSubscriptionId: string,
  incomingStatus: string,
): boolean {
  if (!incomingSubscriptionId) return false;
  if (currentSubscriptionId === incomingSubscriptionId) return true;

  // Only nonterminal/newly created subscriptions can establish a new binding.
  // A cancellation for an unknown subscription must not overwrite the user's
  // Free plan or a previously canceled subscription.
  const subscribable = [
    'incomplete', 'trialing', 'active', 'past_due', 'unpaid', 'paused',
  ].includes(incomingStatus);
  if (!subscribable) return false;

  if (!currentSubscriptionId) return true;

  // Checkout blocks duplicate managed subscriptions; replacement is allowed
  // only once the previous subscription has reached a terminal state.
  return ['canceled', 'incomplete_expired', 'inactive'].includes(currentStatus ?? '');
}
