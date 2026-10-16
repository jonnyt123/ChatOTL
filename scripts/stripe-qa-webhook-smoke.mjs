/**
 * Read-only-style, strictly scoped webhook HTTP smoke test for the ISOLATED
 * ChatOTL QA deployment. Sends four synthetic invoice events:
 * - one correctly signed test-mode invoice without a subscription reference;
 * - the same payload with no signature;
 * - a tampered payload retaining the prior signature;
 * - a correctly signed LIVE-mode event to a TEST API-key deployment.
 *
 * No customer, subscription, payment, invoice or Supabase row is created.
 * The valid event deliberately has no subscription identifier so the app
 * acknowledges it without attempting any Stripe or database write.
 *
 * Run: npm run billing:qa-webhook-smoke
 * Requires the same environment variables as billing:qa-preflight and
 * CHATOTL_BILLING_QA=true with STRIPE_CHECKOUT_ENABLED=false.
 */
import Stripe from 'stripe';
import { fileURLToPath } from 'node:url';
import { verifyStripeQaEnvironment } from './stripe-qa-preflight.mjs';

export const QA_WEBHOOK_URL = 'https://chat-otl-billing-qa.vercel.app/api/billing/webhook';
const REQUEST_TIMEOUT_MS = 12_000;

/** Construct a subscription-free invoice event: no entitlement mutation. */
export function syntheticInvoiceEvent(livemode = false) {
  if (typeof livemode !== 'boolean') throw new Error('Expected a boolean Stripe event mode.');
  return JSON.stringify({
    id: 'evt_chatotl_qa_signed_webhook_smoke_no_subscription',
    object: 'event',
    api_version: '2026-09-30.preview',
    type: 'invoice.paid',
    livemode,
    data: {
      object: {
        id: 'in_chatotl_qa_smoke_no_subscription',
        object: 'invoice',
        paid: true,
        status: 'paid',
        parent: null,
      },
    },
  });
}

export function verifyQaSmokeTarget(environment) {
  const preflight = verifyStripeQaEnvironment(environment);
  if (!preflight.ok) {
    return { ok: false, errors: preflight.errors };
  }

  // Do not allow the caller to specify an arbitrary webhook endpoint.
  // The QA preflight also pins NEXT_PUBLIC_SITE_URL to the exact QA host.
  if (new URL(QA_WEBHOOK_URL).origin !== new URL(environment.NEXT_PUBLIC_SITE_URL).origin) {
    return { ok: false, errors: ['The isolated QA site does not match the fixed QA webhook target.'] };
  }
  return { ok: true, errors: [] };
}

async function sendProbe(payload, signature) {
  const headers = { 'content-type': 'application/json' };
  if (signature !== null) headers['stripe-signature'] = signature;
  const response = await fetch(QA_WEBHOOK_URL, {
    method: 'POST',
    headers,
    body: payload,
    redirect: 'manual',
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });
  // Never echo response bodies or request headers: they may contain credentials.
  return response.status;
}

export async function runWebhookSmoke(environment = process.env) {
  const gate = verifyQaSmokeTarget(environment);
  if (!gate.ok) return { ok: false, errors: gate.errors, probes: [] };

  // Stripe SDK signing is local-only; the test key here is not sent to Stripe.
  const signer = new Stripe('sk_test_SyntheticLocalSigningOnly123');
  const signingSecret = environment.STRIPE_WEBHOOK_SECRET;
  const validPayload = syntheticInvoiceEvent(false);
  const signed = signer.webhooks.generateTestHeaderString({
    payload: validPayload,
    secret: signingSecret,
  });
  const wrongModePayload = syntheticInvoiceEvent(true);
  const wrongModeSigned = signer.webhooks.generateTestHeaderString({
    payload: wrongModePayload,
    secret: signingSecret,
  });

  // Sequential to avoid hitting rate limits, with one safe event acknowledged.
  const probes = [];
  const scenarios = [
    { name: 'valid_test_signature_no_subscription', body: validPayload, signature: signed, expected: 200 },
    { name: 'unsigned', body: validPayload, signature: null, expected: 400 },
    { name: 'tampered_payload', body: validPayload.replace('"paid":true', '"paid":false'), signature: signed, expected: 400 },
    { name: 'signed_live_event_on_test_key', body: wrongModePayload, signature: wrongModeSigned, expected: 400 },
  ];

  for (const scenario of scenarios) {
    try {
      const status = await sendProbe(scenario.body, scenario.signature);
      probes.push({
        name: scenario.name,
        status,
        expected: scenario.expected,
        passed: status === scenario.expected,
      });
    } catch {
      // Don't expose network errors/headers/URLs bearing sensitive details.
      probes.push({ name: scenario.name, status: null, expected: scenario.expected, passed: false });
    }
  }
  return { ok: probes.every((probe) => probe.passed), errors: [], probes };
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  const outcome = await runWebhookSmoke(process.env);
  process.stdout.write(`${JSON.stringify(outcome, null, 2)}\n`);
  if (!outcome.ok) process.exitCode = 1;
}
