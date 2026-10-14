# ChatOTL fresh-start production launch — status and go/no-go

> **2026-10-14 current state (supersedes the historical pre-cutover steps below):** DNS migration **COMPLETE**. Both domains are configured on Vercel; https://chatotl.com redirects 308 to https://www.chatotl.com, which serves the standalone Next.js app. Vercel production `NEXT_PUBLIC_SITE_URL=https://www.chatotl.com` and Supabase Auth Site URL and redirect allowlist match. HTTP 200 verified for homepage, pricing, robots, sitemap and Auth health. GitHub PRs #9–#12 passed CI and merged. A disposable account passed email signup, **fresh-link confirmation**, AI streaming reply `VERIFIED`, conversation persistence after refresh and Free usage `1 / 10`. The earlier one-time confirmation token failed, but a fresh single-use link succeeded; failed-link UX improved in PR #12. Signed-out file API returned 401. **Billing remains deliberately disabled** (`STRIPE_CHECKOUT_ENABLED=false`). Password recovery completion, Google OAuth completion, authenticated file upload/grounding/deletion and full test-mode Stripe lifecycle are **NOT VERIFIED**. Supabase leaked-password protection remains disabled. Browser Use credits are exhausted, blocking remaining browser QA. See [active issue #13](https://github.com/jonnyt123/ChatOTL/issues/13) for launch gates. **Do not repeat the GoDaddy DNS steps below or enable payments based on historical pre-cutover instructions.** The old Supabase database is preserved; no data migration is required.

---


Updated **2026-10-13**. The owner has explicitly confirmed that **legacy customer data does not need to be migrated**. This supersedes the migration requirement in previous revisions of the runbook.

## Decision: launch the independent Vercel version as a fresh application

- Canonical source: [jonnyt123/ChatOTL](https://github.com/jonnyt123/ChatOTL), branch `main`.
- New deployment: [chat-otl.vercel.app](https://chat-otl.vercel.app), Vercel project `chat-otl`.
- New Supabase project: `hajxcajifomaeiojidah`. **Use this project only** for the new app. Do not point the Next.js app at the legacy project.
- Legacy Supabase project: `labgltvrnqpemznwcfrk`. Existing accounts, chat history, storage, and preferences will **not** carry over. Returning users must create a new account. Do not delete the old project or export its records unnecessarily.
- Previous `npm run cutover:preflight` remains an **optional diagnostic** if the decision changes; it is **not required** for this fresh launch.
- An old account-data migration is **no longer a launch blocker**. New-project functionality, auth, subscription accounting, and domain ownership remain launch blockers.

## Verified by connected services

- GitHub PR #1 merged, adding tested API/client fixes and dependency updates.
- GitHub PR #2 merged at `4230f14ee765d969d840572076b911c840ed958d`: paid checkout defaults **disabled** and duplicate subscriptions are guarded against; chat quota validation improved.
- GitHub PR #3 merged at `7a42b970481add74eb8f984d33404ec81d80b3c5`: optional read-only cross-database preflight and regression tests.
- Latest merged production branch passed GitHub CI; latest Vercel deployment was **READY** on 2026-10-13.
- `https://chat-otl.vercel.app/api/auth/health` returned `ok:true`, with the new Supabase Auth callback and Google provider enabled. This checks configuration/reachability, **not actual login**.
- `GET /api/billing/checkout` returned `{"enabled":false}`. Vercel has `STRIPE_CHECKOUT_ENABLED=false` in **production and preview**. Do not enable checkout until billing is verified.
- Stripe account `acct_1U1SUtPRxqyqckO2` returned **zero live subscriptions** when checked on 2026-10-13. This does not prove other Stripe accounts or historical transactions have none.
- The prepared Vercel Stripe live webhook `we_1UPpqkPRxqyqckO2y5qdLbep` is **disabled**, with its matching signing secret stored in Vercel. The incomplete test endpoint `we_1UPppbPRxqyqckO2YxaCBw2l` is also disabled. Both old Lovable endpoints are **enabled** for now.
- Both `chatotl.com` and `www.chatotl.com` are verified in the Vercel project. However, Vercel reports DNS **misconfigured**; the public apex A record still points to the old site IP `185.158.133.1`. Authoritative nameservers are GoDaddy `ns05.domaincontrol.com` and `ns06.domaincontrol.com`.

## Launch checks still required

### 1. Verify the NEW Supabase project

**The new ChatOTL project is accessible through the Supabase connector** using an explicit project lookup (`hajxcajifomaeiojidah`), even though it is not returned by the account-wide project listing. On 2026-10-13, the project reported `ACTIVE_HEALTHY` in `ca-central-1` (Canada). A database inspection verified 30 historical migrations plus the security migration applied on 2026-10-13, all public application tables had RLS enabled, one Auth user trigger exists, and the `chatotl-files` and `generated-images` buckets were private. The key subscription unique indexes were present. At inspection, the fresh project held one auth account, one conversation, one message and one subscription; this is a count only, **not an end-to-end login or billing test**.

**Security correction applied:** migration `20261013054239_restrict_quota_rpc_to_authenticated` revoked `EXECUTE` on `public.consume_message_quota()` from `PUBLIC` and `anon`, while preserving the `authenticated` and `service_role` grants. Verified anonymous execution `false`; authenticated `true`. The anonymous SECURITY DEFINER advisor warning cleared. A remaining `authenticated_security_definer_function_executable` advisor warning is expected because the app intentionally calls this quota-check function under a signed-in user's JWT; the function checks `auth.uid()` and updates only that user's usage row. Review this design if moving the quota routine to a private schema.

**Remaining dashboard action:** Supabase Auth's **leaked-password protection is disabled**. Enable it in the new project via [Authentication password security](https://supabase.com/docs/guides/auth/password-security#password-strength-and-leaked-password-protection). The Supabase plugin does not expose an Auth password-settings mutation. Performance advisors also report missing covering indexes on some foreign keys; prioritize these based on observed query load rather than adding every index blindly.

- **Verified:** existing migrations, application tables, RLS enablement, quota RPC grants, private buckets and Auth user trigger. Confirm actual sign-in and write behavior with an authenticated test account.
- **Advisors reviewed:** anonymous privileged RPC access fixed; authenticated quota function intentionally remains callable; leaked-password protection still needs enabling. Review index recommendations and verify no service-role key is exposed to the browser.
- Verify email/password signup, confirmation, login, password reset, and Google OAuth using a disposable **test account in the new project** (not a legacy customer account).
- Verify one real authenticated chat completion, persisted chat history, quota, file upload/retrieval, and image-generation error handling.
- Verify the final site's allowed Auth redirect URLs in the new Supabase project's dashboard before directing real visitors to the domain.

### 2. Verify subscription and billing flow

- Confirm production Price IDs match Stripe's intended product/interval and the new Supabase subscriptions schema.
- Use Stripe test-mode (not a live credit-card charge) to test checkout, signed webhook delivery, user entitlement, portal, cancellation and renewal. Test-mode webhook uses a **different signing secret**; never overwrite the live Vercel secret for production testing.
- After validating the deployed endpoint, enable the prepared **live** Stripe webhook in Stripe. Keep the intentionally incomplete duplicate webhook disabled.
- Only set `STRIPE_CHECKOUT_ENABLED=true` and redeploy after the **new project** correctly records live signed subscription events. Do not enable checkout while the Stripe webhook is disabled.
- Before retiring old Lovable webhook endpoints, verify there are no old-site purchases or subscriptions requiring their delivery. Do not cancel or abandon real paid obligations.

### 3. Switch domain at GoDaddy (not managed by Vercel DNS)

Current Vercel project routing: `chatotl.com` redirects HTTP **308** to `www.chatotl.com`. Therefore **`https://www.chatotl.com` is the current Vercel canonical host**; preserve that behavior unless the Vercel project domain redirect is intentionally reconfigured.

In GoDaddy DNS, once the new Supabase Auth settings and app have been verified:

1. Change the apex `@` **A** record from `185.158.133.1` to Vercel's current recommended value, **`76.76.21.21`** (recheck Vercel immediately before making the change).
2. Change `www` to a **CNAME** pointing to **`cname.vercel-dns.com`** (recheck the Vercel recommendation); remove conflicting `www` A or CNAME records.
3. **Preserve** unrelated MX, TXT, SPF, DKIM, DMARC, CAA, and verification records. Never replace the whole zone.
4. Set `NEXT_PUBLIC_SITE_URL=https://www.chatotl.com` in Vercel production, then **redeploy**, after DNS/certificates are ready. The existing value is `https://chat-otl.vercel.app`; do **not** change it before the new domain actually serves the Vercel app.
5. Set the new Supabase project's Auth **Site URL** to `https://www.chatotl.com` and allow `https://www.chatotl.com/auth/callback`, plus an intentional fallback on `https://chat-otl.vercel.app/auth/callback`. Configure Google provider redirect to **Supabase** `https://hajxcajifomaeiojidah.supabase.co/auth/v1/callback` (not the app callback).
6. Verify apex → www redirect, valid TLS, login, callbacks, reset email links, authenticated chat, checkout, mobile UI, SEO and sitemap on the **public domain**.

Vercel's connector **cannot update authoritative GoDaddy DNS** while the name servers belong to GoDaddy. The domain will stay on the previous website until the GoDaddy records change.

## Unresolved verification and rollback

- Preview mobile browser QA previously encountered Vercel authentication and a browser tunnel failure; do **not** claim post-release authenticated mobile UI is fully tested.
- `npm audit --omit=dev --audit-level=high` has passed; five known unpatched development-tooling advisories were previously seen in the full audit.
- Keep `https://chat-otl.vercel.app` working for verification. Keep the legacy site and database intact until the new public-domain release is confirmed. Retain rollback guidance for GoDaddy DNS and Vercel deployment promotion.
- If cutover has a blocker, **do not delete the legacy service, weaken RLS, bypass email confirmation, accept unverified payments, or represent the launch as complete**.

## What no longer needs doing

No old-user export, password migration, legacy conversation import, legacy storage copy, or cross-database identity matching is necessary for this owner-approved fresh launch.
