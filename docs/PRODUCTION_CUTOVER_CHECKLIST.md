# ChatOTL production cutover checklist

Updated 2026-10-12. Do **not** treat completion of CI alone as authorization to switch public traffic.

## Confirmed external state

- `chat-otl.vercel.app` serves the standalone Next.js app from `jonnyt123/ChatOTL`.
- `chatotl.com` serves a different, older application, including its separate yearly pricing UI.
- Vercel has verified `chatotl.com` and `www.chatotl.com` for the `chat-otl` project, but the domain diagnostics report both as **misconfigured**. On 2026-10-12, each resolved to `185.158.133.1` rather than the Vercel-recommended records.
- DNS is hosted externally at `ns05.domaincontrol.com` / `ns06.domaincontrol.com`. Do not change the DNS until all new-app readiness and billing checks below pass.
- The Stripe live account has two enabled Lovable webhook endpoints and **no ChatOTL Next.js webhook endpoint** as of this review. They may still be required for the older app and must not be removed prematurely.
- Stripe live prices exist for monthly Pro ($9.99), yearly Pro ($99), monthly Unlimited ($24.99) and yearly Unlimited ($249). The two yearly price IDs were added to Vercel's production and preview environment configuration on 2026-10-12.
- Connected Supabase accounts did not positively identify a ChatOTL database. Verify the exact Vercel Supabase project and migration state before cutover; never assume the connected GridFiller or electronic-repair project is the ChatOTL backend.

## Required pre-production checks

1. Review/merge the code only after GitHub CI is green and an authenticated preview smoke test passes.
2. Verify the linked Supabase project URL and database migrations. Check RLS for users, conversations, messages, documents, storage and subscriptions; confirm `consume_message_quota` honors only `active` or `trialing` paid plans.
3. In Stripe, create an **additional** live webhook endpoint for `https://chatotl.com/api/billing/webhook` (or a controlled staging target), initially without disabling legacy endpoints. Subscribe to `checkout.session.completed`, `customer.subscription.created`, `customer.subscription.updated`, and `customer.subscription.deleted`. Use the unique signing secret from the **new** endpoint as `STRIPE_WEBHOOK_SECRET` in the new Vercel deployment. Do not paste webhook secrets into Git or logs.
4. Deploy/redeploy the new Vercel build with the reviewed environment configuration and confirm that signed test events reach its handler. A Stripe CLI fixture is insufficient alone for live-mode routing; use a controlled test-mode flow and inspect real Stripe delivery logs before accepting a cutover.
5. Verify checkout and billing portal with an authorized test account, including monthly/yearly plan selection, upgrade, renewal, payment failure, cancellation at period end, and the Free fallback. Confirm the old Lovable app is not writing conflicting subscription state.
6. Confirm authentication, Google sign-in, password reset and redirect allowlists work against the intended public domain; verify `NEXT_PUBLIC_SITE_URL`, image generation, attachments, RAG and live DeepSeek streaming.
7. Verify domain ownership and the intended cutover. Vercel recommended `76.76.21.21` for the apex A record and `cname.vercel-dns.com` for an appropriate www CNAME. Review provider-specific DNS instructions, redirects and preexisting records before editing GoDaddy DNS.
8. Obtain explicit production cutover authorization, update DNS, verify TLS/redirect behavior and mobile/desktop flows, watch error/billing logs, and keep a rollback plan.
9. Retire legacy Stripe webhooks only after confirming they have no remaining traffic or subscriptions dependent on them.

## Known release risks

- Until the domain cutover, `chatotl.com` and `chat-otl.vercel.app` show materially different interfaces; test both.
- The standalone repository previously lacked yearly-plan support. PR changes implement yearly checkout selection and mobile-friendly plan comparison.
- The repository previously had no real-time AI response streaming; PR changes implement NDJSON token streaming and progressive rendering.
- CI uses `npm install` with numerous `latest` dependencies and no committed lockfile. Pin and lock reviewed versions and address reported dependency advisories before a high-assurance production release.
