/**
 * Read-only preflight for ChatOTL's ISOLATED billing QA project.
 *
 * No network calls or credential values are logged. The preflight is a
 * prerequisite for enabling test checkout, NOT evidence of paid lifecycle
 * or webhook delivery.
 *
 * Run: npm run billing:qa-preflight
 */
import { fileURLToPath } from 'node:url';
import { getSupabaseAdminKey } from '../lib/supabase/admin-key.mjs';

const REQUIRED_TEST_PRICES = Object.freeze({
  STRIPE_PRICE_PRO: 'price_1U1SWtAjz4gjLdDi5dxf0iPI',
  STRIPE_PRICE_PRO_YEARLY: 'price_1U1SWtAjz4gjLdDir1MTqAU7',
  STRIPE_PRICE_UNLIMITED: 'price_1U1SWuAjz4gjLdDizRBzi9Bv',
  STRIPE_PRICE_UNLIMITED_YEARLY: 'price_1U1SWuAjz4gjLdDizZNR1ooD',
});

const PROD_AND_LEGACY_PROJECTS = new Set([
  'hajxcajifomaeiojidah',
  'labgltvrnqpemznwcfrk',
]);

const QA_HOST = 'chat-otl-billing-qa.vercel.app';

function required(env, name, errors) {
  if (typeof env[name] !== 'string' || env[name].trim() === '') {
    errors.push(`Missing ${name}.`);
    return null;
  }
  return env[name];
}

function supabaseProjectRef(url) {
  try {
    const parsed = new URL(url);
    if (parsed.protocol !== 'https:' || parsed.username || parsed.password ||
      parsed.pathname !== '/' || parsed.search || parsed.hash || parsed.port) return null;
    return parsed.hostname.match(/^([a-z0-9]+)\.supabase\.co$/)?.[1] ?? null;
  } catch {
    return null;
  }
}

export function verifyStripeQaEnvironment(env) {
  const errors = [];

  if (env.CHATOTL_BILLING_QA !== 'true') {
    errors.push('CHATOTL_BILLING_QA must be true in the isolated QA project.');
  }
  if (env.STRIPE_CHECKOUT_ENABLED !== 'false') {
    errors.push('Keep STRIPE_CHECKOUT_ENABLED=false until signed lifecycle testing is ready to begin.');
  }

  const siteUrl = required(env, 'NEXT_PUBLIC_SITE_URL', errors);
  if (siteUrl) {
    try {
      const parsed = new URL(siteUrl);
      if (parsed.protocol !== 'https:' || parsed.hostname !== QA_HOST ||
        parsed.pathname !== '/' || parsed.search || parsed.hash || parsed.port ||
        parsed.username || parsed.password) {
        errors.push('NEXT_PUBLIC_SITE_URL must be the dedicated ChatOTL billing QA hostname.');
      }
    } catch {
      errors.push('NEXT_PUBLIC_SITE_URL is not a valid HTTPS URL.');
    }
  }

  const supabaseUrl = required(env, 'NEXT_PUBLIC_SUPABASE_URL', errors);
  const ref = supabaseUrl ? supabaseProjectRef(supabaseUrl) : null;
  if (supabaseUrl && !ref) {
    errors.push('NEXT_PUBLIC_SUPABASE_URL must be a standard HTTPS Supabase project URL.');
  }
  if (ref && PROD_AND_LEGACY_PROJECTS.has(ref)) {
    errors.push('QA must not use the production or legacy ChatOTL Supabase project.');
  }

  required(env, 'NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY', errors);
  const pinnedQaRef = required(env, 'CHATOTL_BILLING_QA_SUPABASE_PROJECT_REF', errors);
  if (pinnedQaRef && (!/^[a-z0-9]+$/.test(pinnedQaRef) || PROD_AND_LEGACY_PROJECTS.has(pinnedQaRef) || pinnedQaRef !== ref)) {
    errors.push('QA Supabase URL must match the explicitly pinned, isolated QA project reference.');
  }
  if (!getSupabaseAdminKey(env)) {
    errors.push('Missing QA Supabase server key (SUPABASE_SECRET_KEY or SUPABASE_SERVICE_ROLE_KEY).');
  }

  const stripeKey = required(env, 'STRIPE_SECRET_KEY', errors);
  if (stripeKey && !/^(sk|rk)_test_[A-Za-z0-9]+$/.test(stripeKey)) {
    errors.push('STRIPE_SECRET_KEY must be a TEST-mode secret or restricted key.');
  }

  const signingSecret = required(env, 'STRIPE_WEBHOOK_SECRET', errors);
  if (signingSecret && !/^whsec_[A-Za-z0-9]{12,}$/.test(signingSecret)) {
    errors.push('STRIPE_WEBHOOK_SECRET must be a valid-looking test endpoint signing secret.');
  }

  for (const [key, expected] of Object.entries(REQUIRED_TEST_PRICES)) {
    if (env[key] !== expected) {
      errors.push(`${key} must match the verified dedicated Stripe sandbox price catalog.`);
    }
  }

  return {
    ok: errors.length === 0,
    errors,
    checks: {
      isolatedSiteHost: siteUrl ? QA_HOST : null,
      supabaseProjectRef: ref && ref === pinnedQaRef && !PROD_AND_LEGACY_PROJECTS.has(ref) ? ref : null,
      stripeKeyEnvironment: stripeKey && /^(sk|rk)_test_[A-Za-z0-9]+$/.test(stripeKey) ? 'test' : null,
      priceCatalog: 'ChatOTL sandbox acct_1U1F3bAjz4gjLdDi',
      checkoutEnabled: false,
      signedWebhookDeliveryVerified: false,
      productionGoLiveAuthorized: false,
    },
  };
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  const result = verifyStripeQaEnvironment(process.env);
  process.stdout.write(`${JSON.stringify(result, null, 2)}\n`);
  if (!result.ok) process.exitCode = 1;
}
