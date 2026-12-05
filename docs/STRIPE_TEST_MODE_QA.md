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

## 2026-10-16 QA environment status

**Created:** a separate Vercel project `chat-otl-billing-qa`, project ID `prj_LnbELrwdv4MtiIpGs0AMZey7GF9N`. It currently has **no deployed application, Git link, custom domain, Stripe secret key, webhook secret, or Supabase credential**. It has `STRIPE_CHECKOUT_ENABLED=false`, `CHATOTL_BILLING_QA=true`, and the four verified dedicated **ChatOTL Stripe sandbox** price IDs. This is an isolated deployment shell, **not** a functional test application and not proof of paid billing.

The dedicated Stripe sandbox `acct_1U1F3bAjz4gjLdDi` contains:
- Pro monthly `price_1U1SWtAjz4gjLdDi5dxf0iPI` — USD 9.99.
- Pro yearly `price_1U1SWtAjz4gjLdDir1MTqAU7` — USD 99.
- Unlimited monthly `price_1U1SWuAjz4gjLdDizRBzi9Bv` — USD 24.99.
- Unlimited yearly `price_1U1SWuAjz4gjLdDizZNR1ooD` — USD 249.

Existing Lovable sandbox webhook destinations in that Stripe sandbox are still enabled and were **not** touched. Do not repoint, disable, or reuse their signing secrets.

**Blocked dependency:** the currently connected Supabase account returns only a GridFiller project and denies access to production ChatOTL project `hajxcajifomaeiojidah`. Restore the correct ChatOTL Supabase connection and establish a **distinct** QA Supabase project before deploying the real app. New Supabase projects may incur charges; quote and obtain explicit approval for any nonzero cost.

A read-only local gate is available:

```bash
npm run billing:qa-preflight
```

It requires the dedicated QA hostname, isolated Supabase URL, `rk_test_` or `sk_test_` Stripe credential, isolated endpoint signing secret, all four sandbox price IDs, and a disabled Checkout switch. It rejects production and legacy Supabase URLs, the public ChatOTL hostname, live Stripe keys and accidentally enabled Checkout; never logs credentials. **Passing is configuration verification only** and does not substitute for signed webhook delivery or payment-lifecycle testing.

## Configure a genuinely isolated environment before the next paid test

1. **Partially done:** the dedicated Vercel project `chat-otl-billing-qa` exists with checkout off and the four sandbox prices set. Once the isolated database credentials are available, connect the existing GitHub repo and deploy there, without attaching `chatotl.com` or `www.chatotl.com`. The normal preview under the live Vercel project is **not enough** while secrets and database are shared.
2. Use a disposable **QA Supabase project**, restore the reviewed schema/migrations, and point **all** client, server and service-role Supabase variables at QA. Do not reuse the production project `hajxcajifomaeiojidah` for paid testing.
3. Set QA-only secrets in Vercel **Sensitive** environment variables (not source code, logs, chat or GitHub): `STRIPE_SECRET_KEY` with an appropriate restricted Stripe **test** key (`rk_test_...` where possible), `STRIPE_WEBHOOK_SECRET` from the **new QA-only test webhook endpoint**, `SUPABASE_SECRET_KEY` (or legacy `SUPABASE_SERVICE_ROLE_KEY`), and Supabase public keys. Pin the dedicated QA project reference in `CHATOTL_BILLING_QA_SUPABASE_PROJECT_REF`; the preflight rejects any URL that does not match it. Set `NEXT_PUBLIC_SITE_URL` to the QA hostname. Set each of the four `STRIPE_PRICE_*` variables to the corresponding **dedicated sandbox** price ID in the 2026-10-16 section above. Keep `STRIPE_CHECKOUT_ENABLED=false` during setup.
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

## Signed webhook HTTP handshake test (once QA app is deployed)

After deploying the isolated QA app with a separate QA Supabase database, **QA-only** `rk_test_` Stripe API key, its **own** `whsec_` webhook signing secret, and all four verified sandbox prices, run:

```bash
npm run billing:qa-preflight
npm run billing:qa-webhook-smoke
```

`billing:qa-webhook-smoke` is locked to `https://chat-otl-billing-qa.vercel.app/api/billing/webhook`. It sends exactly four synthetic requests: (1) valid test-mode signed `invoice.paid` with **no customer or subscription reference**, expecting HTTP 200 and no DB writes; (2) unsigned payload, expecting HTTP 400; (3) signature-tampered payload, expecting 400; and (4) a valid HMAC signature over a `livemode=true` payload to a test-key deployment, expecting 400. It performs the same preflight as `billing:qa-preflight`, refuses production/legacy Supabase URLs or live keys, and never logs signing secrets or response bodies.

**Important:** The first 200 response is proof of HTTP signature verification and mode isolation only. It is NOT evidence of successful delivery from Stripe's webhook service, a paid Checkout, invoice settlement, Supabase entitlements, renewals or cancellations. Continue with the actual Stripe test-mode endpoint and the full lifecycle matrix below. Do not run this script until QA has its own isolated secrets and deployed app.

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

## December 5 release check

Production workspace activation is independent of billing. The live checkout gate remains false. The QA preflight now accepts the current server-secret key and requires an explicit, matching QA project reference, preventing an unrelated nonproduction database from passing the isolation check. No Stripe secrets, webhook delivery or QA database are assumed to exist.
