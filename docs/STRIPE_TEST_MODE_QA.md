# ChatOTL — isolated Stripe billing QA and launch gate

**Updated:** 2026-10-15. **Production payments remain OFF.** Source of truth: `jonnyt123/ChatOTL` `main`, Vercel project `chat-otl`, new production Supabase project `hajxcajifomaeiojidah`.

## Safety invariant

The current **production and preview** Vercel environments share their `STRIPE_SECRET_KEY`, `STRIPE_WEBHOOK_SECRET`, Supabase URL, and service-role key. They are **NOT independent payment or data sandboxes**. Do not point Stripe **test-mode** webhooks at either one and do not set `STRIPE_CHECKOUT_ENABLED=true` in the existing project until signed end-to-end testing succeeds.

The application verifies Stripe's cryptographic webhook signature AND verifies `event.livemode` against the server API key environment (PR #21). A mixed-mode delivery fails closed.

## Stripe test account inventory (independently retrieved)

Connected test mode `acct_1U1SUtPRxqyqckO2`:
- Pro monthly `price_1UQ5HjPRxqyqckO2USZ9h3bK` — USD 9.99.
- Pro yearly `price_1UQ5HmPRxqyqckO24QhFkvIj` — USD 99.
- Unlimited monthly `price_1UQ5HoPRxqyqckO24W3yoep0` — USD 24.99.
- Unlimited yearly `price_1UQ5HqPRxqyqckO2JKljz6ZL` — USD 249.
- Test Customer Portal configuration `bpc_1UQQTlPRxqyqckO2MlmNTxLn`: invoice history, payment method updates, cancellation at period end and plan price switching.
- Disposable TEST Pro checkout `cs_test_b1VJJQr4gUnU5F4GnWIb0xtsHBIYHvaMePY04iDz2SJ7J3TGzDXI3Eilag` was successfully created for USD 9.99/month. It was OPEN and UNPAID when tested, not a successful purchase.
- Test clock `clock_1UR26qPRxqyqckO2iEVU5Cyi` and disposable trial subscription `sub_1UR27HPRxqyqckO2ovRRZdJO`: Stripe emitted `customer.subscription.created`, a **$0** `invoice.paid` event, and `customer.subscription.deleted` after a test-only cancellation. The subscription is now **canceled**; the clock-advance operation was unavailable through the connected Stripe connector.
- **Test-mode webhook destination was not present at the time of the audit.** No real signed delivery to ChatOTL's new webhook has been verified. This distinction is critical.

## Configure a genuinely isolated environment before the next paid test

1. Provision a dedicated Vercel project (e.g., `chat-otl-billing-qa`) from the GitHub repo. Do not attach `chatotl.com` or `www.chatotl.com` to it. A normal preview deployment under the existing project is **not enough** while secrets and database are shared.
2. Use a disposable **QA Supabase project**, restore the reviewed schema/migrations, and point **all** client, server and service-role Supabase variables at QA. Do not reuse the production project `hajxcajifomaeiojidah` for paid testing.
3. Set QA-only secrets in Vercel **Sensitive** environment variables (not source code, logs, chat or GitHub): `STRIPE_SECRET_KEY` with an appropriate restricted Stripe **test** key (`rk_test_...` where possible), `STRIPE_WEBHOOK_SECRET` from the **new QA-only test webhook endpoint**, `SUPABASE_SERVICE_ROLE_KEY`, and Supabase public keys. Set `NEXT_PUBLIC_SITE_URL` to the QA hostname. Set each of the four `STRIPE_PRICE_*` variables to the corresponding test price ID above. Keep `STRIPE_CHECKOUT_ENABLED=false` during setup.
4. Create a **test-mode only** Stripe webhook destination pointing precisely to `https://<QA_VERCEL_HOST>/api/billing/webhook`, with event types:
   - `checkout.session.completed`
   - `checkout.session.async_payment_succeeded`
   - `checkout.session.async_payment_failed`
   - `customer.subscription.created`
   - `customer.subscription.updated`
   - `customer.subscription.deleted`
   - `invoice.paid`
   - `invoice.payment_failed`
5. When URLs, credentials and webhook signature verification are isolated and confirmed, **enable `STRIPE_CHECKOUT_ENABLED=true` only in the separate QA project**. Redeploy QA to load the new environment variables. Leave the production and ordinary preview variables untouched.

## Required end-to-end test matrix

Perform with one or more disposable **QA Supabase** accounts, QA Stripe customers, and Stripe test cards (never live card numbers). Record timestamp, Stripe event ID/delivery status, invoice status, QA subscription row, quota, and UI entitlement after each transition.

| # | Scenario | Required evidence |
|---|---|---|
| 1 | Free → Pro monthly Checkout, approved test payment | Stripe Checkout `paid`, invoice paid, **signed test webhook delivered 2xx**, QA Supabase owner/price/plan/status correct |
| 2 | Pro → Unlimited via Customer Portal | Correct new price/plan/interval and proration; signed subscription/update or paid invoice reflected in QA app |
| 3 | Pro monthly → annual plan | Price interval and billing period end match; app entitlements persist |
| 4 | Renewal invoice paid | New period end and `invoice.paid` delivered, no extra subscription row |
| 5 | Renewal payment fails | `invoice.payment_failed` and Stripe subscription status reflected in QA, plan not incorrectly treated as paid |
| 6 | Cancel at period end → eventual cancellation | Access policy remains consistent during remaining paid period; final cancellation removes paid entitlements |
| 7 | Duplicate/reordered webhooks | No double charge, no different-user changes, old subscription updates can't overwrite newer subscription |
| 8 | Unsigned/incorrectly signed and cross-mode webhooks | Non-2xx, no QA DB mutation |
| 9 | Stripe test customer not registered in QA DB | Event ignored; never grants arbitrary metadata `userId` |
| 10 | Verify Production separately after QA | `GET /api/billing/checkout` reports `{"enabled":false}`, no live checkout, and none of the QA customer IDs exist in production Supabase |

Cleanup: immediately cancel remaining QA subscriptions and remove disposable test clocks/customer data that can be safely removed; retain non-sensitive event IDs and CI logs as evidence. The `test-clock` flow is most efficient for billing time travel; avoid accumulating active test subscriptions.

## Go/no-go

Do not enable paid production until all relevant tests above pass with a real test-mode webhook destination and signed delivery, the live destination is independently configured and enabled with its **own** live signing secret, production API keys/price IDs are confirmed live-mode only, billing tax registration obligations are reviewed, and the owner explicitly approves the go-live. Ensure Stripe customer ownership is bound in the new Supabase DB before Checkout, and recheck `STRIPE_CHECKOUT_ENABLED` separately for production vs preview.

**Tax note:** Review Canadian GST/HST and other tax registration obligations for the jurisdictions where subscriptions will be sold. Do **not** toggle Stripe `automatic_tax` without verifying active registrations; a checkbox alone is not evidence tax will be collected.

Progress and blockers: [GitHub launch issue #13](https://github.com/jonnyt123/ChatOTL/issues/13).
