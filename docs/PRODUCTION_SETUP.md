# ChatOTL Production Setup

This document covers the external configuration required by the standalone ChatOTL repository after the code is deployed.

## 1. Supabase migration

Apply the migration in:

`supabase/migrations/20260827200000_feature_port.sql`

It adds the files/RAG, Context Fusion provenance, subscriptions/usage, image-generation metadata, private Storage buckets, RLS policies, and the server-enforced `consume_message_quota()` RPC. It is additive and reuses the existing `conversations` and `messages` tables.

Do not enable the new production UI until this migration has been applied to the production Supabase project.

## 2. Production environment variables

Set the values documented in `.env.example` on the production deployment:

- `NEXT_PUBLIC_SITE_URL=https://chatotl.com`
- `NEXT_PUBLIC_SUPABASE_URL=https://labgltvrnqpemznwcfrk.supabase.co`
- `NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY`
- `SUPABASE_SERVICE_ROLE_KEY`
- `DEEPSEEK_API_KEY`
- `AI_BASE_URL=https://api.deepseek.com`
- `AI_MODEL=deepseek-chat`
- `STRIPE_SECRET_KEY`
- `STRIPE_WEBHOOK_SECRET`
- `STRIPE_PRICE_PRO`
- `STRIPE_PRICE_UNLIMITED`
- `BFL_API_KEY`
- `BFL_IMAGE_MODEL=flux-2-pro`

`SUPABASE_SERVICE_ROLE_KEY`, Stripe secrets, DeepSeek keys, and BFL keys are server-only secrets and must never use a `NEXT_PUBLIC_` prefix.

## 3. Supabase Auth URL configuration

In the Supabase project dashboard, open **Authentication → URL Configuration**.

Set the **Site URL** to:

`https://chatotl.com`

Add these **Redirect URLs**:

- `https://chatotl.com/auth/callback`
- `http://localhost:3000/auth/callback` for local development only

ChatOTL sends the browser to `/auth/callback`, where the application exchanges the PKCE authorization code for a Supabase session.

## 4. Google OAuth configuration

In **Supabase → Authentication → Providers → Google**:

1. Enable Google.
2. Enter the Google OAuth Client ID.
3. Enter the Google OAuth Client Secret.

In the matching Google Cloud OAuth Web Client, set the **Authorized redirect URI** to the Supabase Auth callback URL:

`https://labgltvrnqpemznwcfrk.supabase.co/auth/v1/callback`

This is deliberately different from ChatOTL's application callback URL.

- Google redirects back to Supabase at `/auth/v1/callback`.
- Supabase then redirects the PKCE flow to the allowed ChatOTL `redirectTo` URL: `https://chatotl.com/auth/callback`.
- ChatOTL exchanges the code and establishes the application session.

Do not put `https://chatotl.com/auth/callback` in Google's Authorized redirect URI field in place of the Supabase callback.

## 5. Verify production auth

After deploying with the real public Supabase variables, visit:

`https://chatotl.com/api/auth/health`

Expected shape:

```json
{
  "ok": true,
  "siteUrl": "https://chatotl.com",
  "appCallbackUrl": "https://chatotl.com/auth/callback",
  "supabaseOAuthCallbackUrl": "https://labgltvrnqpemznwcfrk.supabase.co/auth/v1/callback",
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

Create two recurring monthly Stripe Prices and place their IDs in:

- `STRIPE_PRICE_PRO`
- `STRIPE_PRICE_UNLIMITED`

Configure the Stripe webhook destination as:

`https://chatotl.com/api/billing/webhook`

Subscribe the endpoint to:

- `checkout.session.completed`
- `customer.subscription.created`
- `customer.subscription.updated`
- `customer.subscription.deleted`

Copy the endpoint signing secret into `STRIPE_WEBHOOK_SECRET`.

The webhook, not the browser, is authoritative for subscription state. Paid status is stored in `public.subscriptions` through the Supabase service role.

## 7. Files/RAG

The migration creates the private `chatotl-files` bucket. Uploaded files are stored under a user-ID-prefixed path and RLS restricts access to the owning user.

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
