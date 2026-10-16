/**
 * A Stripe account has distinct live and test payment domains. Signature
 * verification is essential, and this additional check prevents a correctly
 * signed test event from mutating live entitlements if the wrong destination
 * signing secret is accidentally configured.
 */
export function modeFromStripeApiKey(key: string | undefined): boolean | null {
  if (typeof key !== 'string') return null;
  if (/^(?:sk|rk)_live_[A-Za-z0-9]+$/.test(key)) return true;
  if (/^(?:sk|rk)_test_[A-Za-z0-9]+$/.test(key)) return false;
  return null;
}

export function stripeEventMatchesApiMode(
  eventLivemode: unknown,
  apiKey: string | undefined,
): boolean {
  const keyMode = modeFromStripeApiKey(apiKey);
  return keyMode !== null && typeof eventLivemode === 'boolean' && eventLivemode === keyMode;
}
