# ChatOTL Production Setup

> **2026-10-14 update:** GoDaddy DNS and Vercel custom domains are switched and verified; `www.chatotl.com` serves the standalone application. Controlled email signup, fresh-link confirmation, AI chat persistence, and Free quota passed. Stripe checkout remains disabled until isolated signed-webhook lifecycle verification, and authenticated file upload/deletion, Google OAuth and password recovery still require full end-to-end tests. Browser Use testing subsequently exhausted project credits. See [launch issue #13](https://github.com/jonnyt123/ChatOTL/issues/13) for current remaining gates. The checked-in `supabase/config.toml` project ID now matches the new standalone project, but never run an unreviewed database migration against production.

This document covers the external configuration required by the standalone ChatOTL repository after the code is deployed.

## 1. New Supabase project (fresh launch; no old-customer migration)

This is a **fresh launch**. The owner confirmed on 2026-10-13 that legacy accounts, conversations and files do not need to be migrated. Do **not** use the old Supabase project. Existing legacy users will need new accounts. Preserve old data without copying or deleting it.

The standalone Supabase project is:

`hajxcajifomaeiojidah`

Production URL:

`https://hajxcajifomaeiojidah.supabase.co`

For a brand-new database, apply the checked-in migrations in timestamp order. The current fresh deployment has already applied the full historical schema, the standalone storage bootstrap, the fresh standalone compatibility migration, and the final feature-port migration.

The standalone-specific tail of the migration history is:

- `supabase/migrations/20260827000000_standalone_storage_buckets.sql`
- `supabase/migrations/20260827150000_fresh_standalone_compat.sql`
- `supabase/migrations/20260827200000_feature_port.sql`

The compatibility migration reconciles the richer legacy subscription, Context Fusion, and image-generation tables with the current standalone Next.js routes. The feature-port migration adds standalone file/RAG tables, monthly message quota enforcement, private Storage policies, and the current provenance/image fields while reusing existing conversations/messages.

Do not enable production traffic against another Supabase project. The new standalone database must have the checked-in schema and RLS policies verified before launch.

Current Vercel routing redirects `chatotl.com` to `www.chatotl.com` (308); use the **www** hostname consistently for Supabase Auth and production site URLs unless that redirect is deliberately reversed.

## 2. Production environment variables

Set the values documented in `.env.example` on the production deployment:

- `NEXT_PUBLIC_SITE_URL=https://www.chatotl.com`
- `NEXT_PUBLIC_SUPABASE_URL=https://hajxcajifomaeiojidah.supabase.co`
- `NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY`
- `SUPABASE_SECRET_KEY` (or `SUPABASE_SERVICE_ROLE_KEY` for a legacy key)
- `DEEPSEEK_API_KEY`
- `AI_BASE_URL=https://api.deepseek.com`
- `AI_MODEL=deepseek-chat`
- `STRIPE_SECRET_KEY`
- `STRIPE_WEBHOOK_SECRET`
- `STRIPE_PRICE_PRO`
- `STRIPE_PRICE_UNLIMITED`
- `BFL_API_KEY`
- `BFL_IMAGE_MODEL=flux-2-pro`

Keep Supabase server keys, Stripe secrets, DeepSeek keys, and BFL keys in server-only variables without a `NEXT_PUBLIC_` prefix.

## 3. Supabase Auth URL configuration

In the Supabase project dashboard, open **Authentication → URL Configuration**.

Set the **Site URL** to:

`https://www.chatotl.com`

Add these **Redirect URLs**:

- `https://www.chatotl.com/auth/callback`
- `https://www.chatotl.com/auth/callback?next=**`
- `https://chat-otl.vercel.app/auth/callback` and `https://chat-otl.vercel.app/auth/callback?next=**` as stable preview/fallback entries
- `https://chatotl.com/auth/callback` as a temporary apex fallback if required
- `http://localhost:3000/auth/callback` for local development only

ChatOTL sends the browser to `/auth/callback`, where the application exchanges the PKCE authorization code for a Supabase session.

## 4. Google OAuth configuration

In **Supabase → Authentication → Providers → Google**:

1. Enable Google.
2. Enter the Google OAuth Client ID.
3. Enter the Google OAuth Client Secret.

In the matching Google Cloud OAuth Web Client, set the **Authorized redirect URI** to the new Supabase Auth callback URL:

`https://hajxcajifomaeiojidah.supabase.co/auth/v1/callback`

This is deliberately different from ChatOTL's application callback URL.

- Google redirects back to Supabase at `/auth/v1/callback`.
- Supabase then redirects the PKCE flow to the allowed ChatOTL `redirectTo` URL: `https://www.chatotl.com/auth/callback`.
- ChatOTL exchanges the code and establishes the application session.

Do not put `https://www.chatotl.com/auth/callback` in Google's Authorized redirect URI field in place of the Supabase callback.

## 5. Verify production auth

After deploying with the real public Supabase variables, visit:

`https://www.chatotl.com/api/auth/health`

Expected shape:

```json
{
  "ok": true,
  "siteUrl": "https://www.chatotl.com",
  "appCallbackUrl": "https://www.chatotl.com/auth/callback",
  "supabaseOAuthCallbackUrl": "https://hajxcajifomaeiojidah.supabase.co/auth/v1/callback",
  "googleProviderEnabled": true
}
```

Then test all four auth paths in an incognito browser:

1. Email/password sign-up and email confirmation.
2. Email/password sign-in.
3. Google sign-in.
4. Forgot password → reset password → sign in with the new password.

Also verify that a signed-out request to `/chat` redirects to `/auth?next=/chat` and a signed-out POST to `/api/chat` returns HTTP 401.

## 6. Stripe

**Billing hold:** `STRIPE_CHECKOUT_ENABLED=false` on Vercel and the new live Stripe webhook is currently disabled. Do not enable checkout until a signed webhook can grant the paid entitlement in the NEW Supabase project. See `docs/PRODUCTION_CUTOVER_CHECKLIST.md` for the verified endpoint IDs and sequence.


Create two recurring monthly Stripe Prices and place their IDs in:

- `STRIPE_PRICE_PRO`
- `STRIPE_PRICE_UNLIMITED`

Configure the Stripe webhook destination as:

`https://www.chatotl.com/api/billing/webhook`

Subscribe the endpoint to:

- `checkout.session.completed`
- `customer.subscription.created`
- `customer.subscription.updated`
- `customer.subscription.deleted`

Copy the endpoint signing secret into `STRIPE_WEBHOOK_SECRET`.

The webhook, not the browser, is authoritative for subscription state. Paid status is stored in `public.subscriptions` through the Supabase service role.

## 7. Files/RAG

The migration creates the private `chatotl-files` bucket. Uploaded files are stored under a user-ID-prefixed path and RLS restricts access to the owning user.

As of 2026-10-14, the live standalone bucket enforces `file_size_limit = 15728640` (15 MiB) at the Storage layer (migration `20261014041847_enforce_chatotl_private_file_max_15mib.sql`), so direct API clients cannot bypass the UI's 15 MiB limit. The bucket remains private; user-folder Storage RLS is unchanged.

Supported ingestion formats currently include PDF, plain text, Markdown, CSV, JSON, YAML, HTML/XML, SQL, and common source-code files. PDFs are extracted server-side with `unpdf`.

Retrieval uses PostgreSQL full-text search over generated `tsvector` values. Chat answers receive only retrieved chunks, and the prompt asks the model to preserve `[file:... chunk:...]` source tags when material is used.

## 8. Context Fusion

Context Fusion accepts 2–5 conversations owned by the signed-in account. The fusion request:

1. Loads source conversations through RLS.
2. Tags each source message with a short source ID and title.
3. Uses DeepSeek to deduplicate context and explicitly preserve conflicts/uncertainty.
4. Creates a new conversation with the fused context packet in its system prompt.
5. Stores provenance in `context_fusions` and `context_fusion_sources`.

## 9. Image generation

Set `BFL_API_KEY` to a Black Forest Labs API key. The default production model is `flux-2-pro`.

Image generation is restricted server-side to active/trialing Pro and Unlimited subscriptions. The route submits the request to BFL, polls the returned result URL, downloads the completed image before the provider URL expires, and persists it to the private `generated-images` Supabase bucket.

The browser receives a time-limited Supabase signed URL rather than the temporary provider URL.

## 10. Required production smoke test

After migration and secrets are configured:

1. Sign in with email/password.
2. Sign out and sign in with Google.
3. Create a normal chat and reload it.
4. Upload a PDF, attach it, ask a fact from the PDF, and verify a file chunk tag appears when the answer relies on it.
5. Combine two existing chats using Context Fusion and verify the new fused conversation opens.
6. On Free, exhaust the configured message allowance and verify the server returns the upgrade state.
7. Purchase Pro in Stripe Checkout; wait for the webhook; verify Settings shows Pro.
8. Generate an image and reload the conversation; verify the image still appears from private Supabase Storage.
9. Open Stripe Billing Portal from Settings.
10. Run the repository CI workflow and require typecheck, lint, and production build to pass before release.

## Web Search and feature availability

Set `WEB_SEARCH_ENABLED=true` and add a sensitive Production variable
named `TAVILY_API_KEY` or `BRAVE_SEARCH_API_KEY` in Vercel, then redeploy.
Tavily's free plan requires no payment method and includes 1,000 API credits
per month. Each basic search uses one credit. The allowance is shared across
the app, and Tavily stops searches when the free credits run out. Brave is
used if both keys are configured.
[Tavily pricing](https://www.tavily.com/pricing) · [Tavily API keys](https://app.tavily.com/)

On an enabled search, the server sends up to 400 characters of the current
message to the configured search provider after the normal chat allowance
check. Regular chat never makes a search request. The AI provider receives
the excerpts as untrusted context, and source links are saved in the existing
message metadata.

Before advertising Web Search in a live release, confirm that a signed-in
user can enable it, open the source links, and reopen the saved conversation.
Check that a provider outage gives a helpful error and that regular chat still
works. Image Generation requires `IMAGE_GENERATION_ENABLED=true`, a BFL key,
and the Supabase service role. Enable it in an isolated test environment first
and verify paid image creation and saved output. Keep production Stripe checkout
paused until the live entitlement and billing lifecycle are verified.
