/**
 * Read-only cutover preflight for the separate legacy and standalone ChatOTL
 * Supabase projects. Never writes, exports records, or prints user identifiers.
 *
 * Run with four environment variables from a secret manager:
 * LEGACY_SUPABASE_URL, LEGACY_SUPABASE_SERVICE_ROLE_KEY,
 * STANDALONE_SUPABASE_URL, STANDALONE_SUPABASE_SERVICE_ROLE_KEY.
 *
 * A passing preflight is NOT authorization to migrate accounts or change DNS.
 */
import { createClient } from '@supabase/supabase-js';

const EXPECTED = Object.freeze({
  legacy: 'labgltvrnqpemznwcfrk',
  standalone: 'hajxcajifomaeiojidah',
});

const TABLES = [
  'profiles',
  'user_settings',
  'conversations',
  'messages',
  'subscriptions',
  'documents',
  'document_chunks',
  'conversation_documents',
  'context_fusions',
  'context_fusion_sources',
  'image_generations',
  'usage_monthly',
];

const AUTH_PAGE_SIZE = 1000;
const AUTH_PAGE_MAXIMUM = 1000;

function configuredClient(kind, urlKey, secretKey) {
  const url = process.env[urlKey];
  const key = process.env[secretKey];
  if (!url || !key) {
    throw new Error(`Missing ${urlKey} or ${secretKey}. Use a private secret manager; do not commit or print credentials.`);
  }

  let projectRef;
  try {
    const parsed = new URL(url);
    projectRef = parsed.protocol === 'https:' && parsed.pathname === '/'
      ? parsed.hostname.match(/^([a-z0-9]+)\.supabase\.co$/)?.[1]
      : undefined;
  } catch {
    projectRef = undefined;
  }

  if (projectRef !== EXPECTED[kind]) {
    throw new Error(`${urlKey} does not match the expected ${kind} ChatOTL project. Aborting rather than inspecting a different customer database.`);
  }

  return createClient(url, key, {
    auth: { autoRefreshToken: false, persistSession: false, detectSessionInUrl: false },
  });
}

async function countRows(client, table) {
  const { count, error } = await client.from(table).select('*', { count: 'exact', head: true });
  if (error) return { available: false, count: null, errorCode: error.code ?? 'unknown' };
  return { available: true, count: count ?? null };
}

async function readAuthIndex(client) {
  const emails = new Map();
  const ids = new Set();
  let missingEmails = 0;

  for (let page = 1; page <= AUTH_PAGE_MAXIMUM; page += 1) {
    const { data, error } = await client.auth.admin.listUsers({ page, perPage: AUTH_PAGE_SIZE });
    if (error) throw new Error(`Auth admin read failed (status: ${error.status ?? 'unknown'}). Confirm read-capable credentials and project access.`);

    const users = data?.users;
    if (!Array.isArray(users)) throw new Error('Auth admin did not return a users array.');
    for (const user of users) {
      if (user.id) ids.add(user.id);
      if (user.email?.trim()) {
        emails.set(user.email.trim().toLowerCase(), user.id);
      } else {
        missingEmails += 1;
      }
    }

    if (users.length < AUTH_PAGE_SIZE) return { emails, ids, missingEmails };
  }
  throw new Error('Auth user pagination exceeded the preflight safety limit; review manually.');
}

function summarizeAuth(source, target) {
  let sharedEmails = 0;
  let sharedIds = 0;
  let differentIdsForSameEmail = 0;
  for (const [email, id] of source.emails) {
    if (target.emails.has(email)) {
      sharedEmails += 1;
      if (target.emails.get(email) !== id) differentIdsForSameEmail += 1;
    }
  }
  for (const id of source.ids) if (target.ids.has(id)) sharedIds += 1;
  return {
    legacyTotalUsers: source.ids.size,
    standaloneTotalUsers: target.ids.size,
    matchingEmails: sharedEmails,
    matchingUserIds: sharedIds,
    matchingEmailsWithDifferentUserIds: differentIdsForSameEmail,
    legacyOnlyEmails: source.emails.size - sharedEmails,
    standaloneOnlyEmails: target.emails.size - sharedEmails,
    legacyUsersWithoutEmail: source.missingEmails,
    standaloneUsersWithoutEmail: target.missingEmails,
  };
}

async function main() {
  const legacy = configuredClient('legacy', 'LEGACY_SUPABASE_URL', 'LEGACY_SUPABASE_SERVICE_ROLE_KEY');
  const standalone = configuredClient('standalone', 'STANDALONE_SUPABASE_URL', 'STANDALONE_SUPABASE_SERVICE_ROLE_KEY');

  // Gather only aggregate counts. Raw IDs/emails stay in process memory.
  const [legacyAuth, standaloneAuth, legacyCounts, standaloneCounts] = await Promise.all([
    readAuthIndex(legacy),
    readAuthIndex(standalone),
    Promise.all(TABLES.map((name) => countRows(legacy, name))),
    Promise.all(TABLES.map((name) => countRows(standalone, name))),
  ]);

  const tables = Object.fromEntries(TABLES.map((name, index) => [
    name,
    { legacy: legacyCounts[index], standalone: standaloneCounts[index] },
  ]));

  const unavailableTables = TABLES.filter((name, index) =>
    !legacyCounts[index].available || !standaloneCounts[index].available);

  const report = {
    checkedAt: new Date().toISOString(),
    verifiedProjectRefs: EXPECTED,
    auth: summarizeAuth(legacyAuth, standaloneAuth),
    tables,
    unavailableTables,
    migrationExecuted: false,
    customerDataExported: false,
    cutoverAuthorized: false,
    requiredNextSteps: [
      'Take and independently verify complete database and storage backups.',
      'Review migration mapping, password/OAuth continuity, RLS and user ID preservation.',
      'Migrate and reconcile users, messages, files, subscriptions and billing state.',
      'Verify signed Stripe webhooks and end-to-end paid entitlements.',
      'Verify callback URLs, reset links and sessions on the intended canonical host.',
      'Only then approve GoDaddy DNS cutover and enable standalone checkout.',
    ],
  };

  process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
  if (unavailableTables.length || report.auth.legacyOnlyEmails || report.auth.matchingEmailsWithDifferentUserIds) {
    process.exitCode = 2;
  }
}

main().catch((error) => {
  // Only print our own sanitized error messages; never log credentials or raw
  // Supabase response bodies, which might contain user records.
  process.stderr.write(`Preflight failed: ${error instanceof Error ? error.message : 'unknown error'}\n`);
  process.exitCode = 1;
});
