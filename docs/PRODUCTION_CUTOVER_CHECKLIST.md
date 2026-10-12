# ChatOTL public-domain cutover — verified status and go/no-go

Verified on **2026-10-12**. This checklist distinguishes the **new, deployed Vercel application** from the **legacy site still served by `chatotl.com`**.

## Completed

- PR #1 merged to GitHub `main` as `59e5728423f237f8c0933d192bd89791b1ab602d`. CI was green. Vercel's production deployment of that commit is READY.
- Chat responses stream tokens, with persisted final messages; billing webhook lifecycle safeguards, annual plan selection, mobile pricing cards, and mobile chat navigation were committed.
- Tailwind 4.3.3 and `@tailwindcss/postcss` replace Tailwind 3; `package-lock.json` has pinned dependencies. CI runs `npm ci`, TypeScript, tests, lint, build and `npm audit --omit=dev --audit-level=high`.
- An actual Vercel protected preview at 1440px/390px passed public UI checks; /pricing shows $9.99/month or $99/year Pro, $24.99/month or $249/year Unlimited, and Free.
- A **new live Stripe webhook** `we_1UPpqkPRxqyqckO2y5qdLbep` is configured but **disabled until the legacy database migration and cutover are verified** at `https://chat-otl.vercel.app/api/billing/webhook`, subscribing to checkout completion and subscription created/updated/deleted. The unique webhook signing secret was saved to Vercel's existing sensitive `STRIPE_WEBHOOK_SECRET` setting and the production deployment was rebuilt.
- The two older Lovable webhook endpoints remain enabled; don't disable them until the legacy app is decommissioned. Enable the new Vercel endpoint only after target Supabase users/entitlements are reconciled and webhook delivery is ready for real production events. One incomplete test endpoint `we_1UPppbPRxqyqckO2YxaCBw2l` was disabled.
- Supabase Auth health responds OK from the Vercel hostname and reports Google provider enabled. This **does not** verify authenticated login or historical user data.
- The connected Stripe account returned zero existing live subscriptions at inspection time; do not infer other accounts or historical subscriptions are absent.

## Read-only migration preflight (requires BOTH account connections)

The apps use different Supabase Auth/databases. **Do not simply repoint the Vercel app at the Lovable database.** The new migration chain has a different single-subscription schema and assumptions, so schema changes and user-ID mappings require validation first.

`npm run cutover:preflight` executes `scripts/cutover-preflight.mjs` using **four environment variables supplied by a private secret manager**, not committed to GitHub:

- `LEGACY_SUPABASE_URL` and `LEGACY_SUPABASE_SERVICE_ROLE_KEY` for project `labgltvrnqpemznwcfrk`.
- `STANDALONE_SUPABASE_URL` and `STANDALONE_SUPABASE_SERVICE_ROLE_KEY` for project `hajxcajifomaeiojidah`.

Only run from a secure, trusted environment. Never paste service-role keys in a chat, add them to client-side `NEXT_PUBLIC_*` settings, upload them as GitHub artifacts, or print them in logs.

This **read-only** tool confirms each expected project ref, queries aggregate row counts for critical tables, pages through Supabase Auth Admin's user listing, and compares the number of matching email/user ID pairs **in process memory**. It reports totals and errors only; it does not print names, emails, JWTs or keys, and **does not modify either database**. Missing tables, missing accounts, or mismatched IDs must be investigated. A clean result is necessary but **not sufficient** for release: backups, account/password/OAuth migration, schemas and RLS, conversations, storage, Stripe identity reconciliation, and live end-to-end billing tests are still required.

## Blocking checks before DNS cutover

1. **Account and data continuity — BLOCKING, DIFFERENT DATABASES CONFIRMED:** Public Lovable bundle on `chatotl.com` contains `labgltvrnqpemznwcfrk.supabase.co`, while the Vercel app's live `/api/auth/health` reports `hajxcajifomaeiojidah.supabase.co`. Thus, **the two apps do not share auth/database projects**. Before switching DNS, either carefully migrate legacy auth accounts, conversations, messages, documents, RAG, storage and Stripe identity mappings to the standalone Supabase project, or safely adapt the standalone app to the legacy backend after schema/RLS checks. The currently connected Supabase plugin projects are for **GridFiller** and an **electronic repair** business, not either ChatOTL database. The Lovable project's database is enabled, but read-only count queries via its connector returned 504 twice on 2026-10-12. Connect the correct Supabase account(s) and verify real records before any migration or cutover.
2. **Authentication:** Verify sign-in, signup confirmation, Google OAuth, password resets and Supabase allowed redirect URLs work on the final canonical hostname. The current Vercel deployment's `NEXT_PUBLIC_SITE_URL` is `https://chat-otl.vercel.app`; update it to the final canonical domain **as part of the coordinated cutover**, not in advance.
3. **Payments:** Perform an authorized test checkout and billing portal flow; verify Stripe's signed webhook deliveries, invoice changes, cancellation, downgrade and entitlements in the actual target Supabase database. Delivery is configured but an end-to-end live transaction was not performed in this audit. Vercel runtime error/trace API was not accessible to the connected account (403).
4. **DNS:** `chatotl.com` and `www.chatotl.com` are verified in the Vercel project, but both currently resolve to legacy `185.158.133.1` and Vercel reports them misconfigured. Nameservers are GoDaddy `ns05.domaincontrol.com` and `ns06.domaincontrol.com`. Vercel cannot mutate externally hosted GoDaddy DNS records. At cutover time and **after preceding checks**, update the apex A record (`@`) to the exact Vercel-recommended IP (currently `76.76.21.21`). For `www`, remove conflicting A records and create the exact Vercel-recommended CNAME (currently `cname.vercel-dns.com`). Preserve MX, TXT, CAA, and other email/verification records. The project currently redirects apex `chatotl.com` to canonical `www.chatotl.com` using HTTP 308.
5. After DNS update, verify propagation, valid TLS, redirect behavior, auth callback, prices, streaming, files, subscriptions, SEO/robots and mobile. Retain old-service rollback procedure until at least one complete payment lifecycle is confirmed.

## Remaining advisories

- Production dependency audit (`npm audit --omit=dev --audit-level=high`) passes without vulnerabilities.
- Full development-tooling audit still finds five high-severity dependency-chain alerts via ESLint-config-next -> fast-glob -> micromatch -> `braces <=3.0.3` (GHSA-vfj7-8cjw-p6xm). On 2026-10-12 GitHub lists **no patched version**. This is in development tooling, not the production dependency audit. Do not force an unrelated unsafe downgrade. Review again when an upstream patch exists.

## Rollback

- If the new Vercel build fails, promote or roll back to the previously verified production deployment in Vercel.
- If GoDaddy DNS is later changed and migration-related issues appear, restoring previous DNS values (after verifying the old service is intact) is a possible rollback; DNS propagation is not instant.
- Never delete legacy Stripe endpoints or historical user data merely because the Vercel deployment built successfully.
