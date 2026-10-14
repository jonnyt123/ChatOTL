type StripeReference = string | { id?: string | null } | null | undefined;

function idOf(value: StripeReference): string | null {
  if (typeof value === 'string' && value) return value;
  return typeof value === 'object' && value && typeof value.id === 'string' && value.id
    ? value.id
    : null;
}

/**
 * Stripe invoice subscription references changed shape across API versions:
 * older invoices expose invoice.subscription; newer invoices expose the
 * parent.subscription_details.subscription relationship.
 */
export function subscriptionIdFromInvoice(invoice: unknown): string | null {
  if (!invoice || typeof invoice !== 'object' || Array.isArray(invoice)) return null;
  const value = invoice as {
    subscription?: StripeReference;
    parent?: { subscription_details?: { subscription?: StripeReference } | null } | null;
  };
  return idOf(value.parent?.subscription_details?.subscription) ?? idOf(value.subscription);
}

export type LatestInvoicePayment = {
  paid?: boolean | null;
  status?: string | null;
} | null | undefined;

/**
 * Fail closed for active subscriptions whose most recent invoice has not
 * been verified paid. Stripe may report an active subscription before an
 * asynchronous collection is actually paid. A trial does not need an invoice.
 * The mirror uses 'incomplete' for an unverified active status, so the app's
 * existing active/trialing entitlements do not unlock prematurely.
 */
export function entitlementSafeSubscriptionStatus(
  stripeStatus: string,
  latestInvoice: LatestInvoicePayment,
): string {
  if (stripeStatus !== 'active') return stripeStatus;
  if (latestInvoice?.paid === true || latestInvoice?.status === 'paid') return 'active';
  return 'incomplete';
}

/** An unpaid Checkout session is not fulfillment authorization. */
export function checkoutCanSyncFromPaymentStatus(
  eventType: string,
  paymentStatus: string | null | undefined,
): boolean {
  if (eventType === 'checkout.session.completed') {
    return paymentStatus === 'paid' || paymentStatus === 'no_payment_required';
  }
  return eventType === 'checkout.session.async_payment_succeeded';
}
