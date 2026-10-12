import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import test from 'node:test';

function runPreflight(overrides = {}) {
  const env = { ...process.env };
  for (const key of [
    'LEGACY_SUPABASE_URL',
    'LEGACY_SUPABASE_SERVICE_ROLE_KEY',
    'STANDALONE_SUPABASE_URL',
    'STANDALONE_SUPABASE_SERVICE_ROLE_KEY',
  ]) delete env[key];

  return spawnSync(process.execPath, ['scripts/cutover-preflight.mjs'], {
    cwd: process.cwd(),
    encoding: 'utf8',
    env: { ...env, ...overrides },
    timeout: 15_000,
  });
}

test('cutover preflight fails closed with no service credentials', () => {
  const result = runPreflight();
  assert.equal(result.status, 1);
  assert.match(result.stderr, /Missing LEGACY_SUPABASE_URL/);
  assert.equal(result.stdout, '');
});

test('cutover preflight refuses unexpected source project before network access', () => {
  const secret = 'DO-NOT-PRINT-THIS-TEST-KEY';
  const result = runPreflight({
    LEGACY_SUPABASE_URL: 'https://unrelated.supabase.co',
    LEGACY_SUPABASE_SERVICE_ROLE_KEY: secret,
    STANDALONE_SUPABASE_URL: 'https://hajxcajifomaeiojidah.supabase.co',
    STANDALONE_SUPABASE_SERVICE_ROLE_KEY: secret,
  });
  assert.equal(result.status, 1);
  assert.match(result.stderr, /expected legacy ChatOTL project/);
  assert.doesNotMatch(result.stderr + result.stdout, /DO-NOT-PRINT-THIS-TEST-KEY/);
  assert.equal(result.stdout, '');
});
