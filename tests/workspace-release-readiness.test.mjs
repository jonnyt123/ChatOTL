import assert from 'node:assert/strict';
import test from 'node:test';
import { getWorkspaceRuntimeReadiness } from '../lib/workspaces/runtime-readiness.mjs';
import { checkProductionWorkspace } from '../scripts/check-production-workspace.mjs';

const env = {
  PROJECT_WORKSPACES_ENABLED: 'true', PROJECT_RUNNER_ENABLED: 'true', PROJECT_WORKFLOW_ENABLED: 'true',
  DEEPSEEK_WORKSPACE_API_KEY: 'fixture-provider-secret', SUPABASE_SECRET_KEY: 'fixture-admin-secret',
};

test('modern and legacy keys produce identical capability booleans, with no secrets in diagnostics', () => {
  const readiness = getWorkspaceRuntimeReadiness(env);
  assert.ok(Object.values(readiness).every(value => value === true));
  assert.deepEqual(getWorkspaceRuntimeReadiness({
    ...env, SUPABASE_SECRET_KEY: ' ', SUPABASE_SERVICE_ROLE_KEY: 'fixture-legacy-secret',
  }), readiness);
  assert.doesNotMatch(JSON.stringify(readiness), /fixture|secret/i);
  assert.ok(Object.values(getWorkspaceRuntimeReadiness({})).every(value => value === false));
});

test('each missing flag or credential fails closed without disabling unrelated capabilities', () => {
  for (const key of ['PROJECT_WORKSPACES_ENABLED', 'PROJECT_RUNNER_ENABLED', 'PROJECT_WORKFLOW_ENABLED',
    'DEEPSEEK_WORKSPACE_API_KEY', 'SUPABASE_SECRET_KEY']) {
    const result = getWorkspaceRuntimeReadiness({ ...env, [key]: ' ' });
    assert.equal(result.backgroundRuns, false, key);
    assert.equal(result.collaborativeRuns, key === 'PROJECT_WORKFLOW_ENABLED', key);
    assert.equal(result.workspaces, !['PROJECT_WORKSPACES_ENABLED', 'SUPABASE_SECRET_KEY'].includes(key), key);
  }
});

test('production smoke pins origin, rejects redirects and reports capabilities without response bodies', async () => {
  const calls = [];
  const mock = async (url, options) => {
    calls.push({ url, options });
    if (url.endsWith('/api/plugins')) return Response.json({ workspaces: true, collaborativeRuns: true, backgroundRuns: true });
    if (url.endsWith('/api/workspaces')) return Response.json({ error: 'fixture-sensitive-body' }, { status: 401 });
    return Response.json({ enabled: false });
  };
  const passed = await checkProductionWorkspace(mock);
  assert.equal(passed.ok, true);
  assert.equal(calls.length, 3);
  assert.ok(calls.every(({ url, options }) => new URL(url).origin === 'https://www.chatotl.com' &&
    options.method === 'GET' && options.redirect === 'error' && options.cache === 'no-store'));
  assert.doesNotMatch(JSON.stringify(passed), /fixture-sensitive-body/);
  const failed = await checkProductionWorkspace(async url => {
    if (url.endsWith('/api/plugins')) return Response.json({ workspaces: true, collaborativeRuns: true, backgroundRuns: false });
    if (url.endsWith('/api/workspaces')) return Response.json({}, { status: 200 });
    return Response.json({ enabled: true });
  });
  assert.equal(failed.ok, false);
  assert.ok(failed.results.every(result => !result.passed));
});
