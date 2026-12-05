import assert from 'node:assert/strict';
import test from 'node:test';
import { canRequestRunStep, canRunWorkspaceJobs } from '../lib/workspaces/run-state.ts';

const now = Date.parse('2026-12-04T12:00:00Z');
const past = new Date(now - 1000).toISOString();
const future = new Date(now + 1000).toISOString();
const queued = { state: 'queued', attempts: 1, max_steps: 3, retry_at: null, lease_until: null };

test('a manual step respects the run state, retry delay and active lease', () => {
  assert.equal(canRequestRunStep(queued, now), true);
  assert.equal(canRequestRunStep({ ...queued, retry_at: past }, now), true);
  assert.equal(canRequestRunStep({ ...queued, retry_at: future }, now), false);
  assert.equal(canRequestRunStep({ ...queued, state: 'running', lease_until: past }, now), true);
  assert.equal(canRequestRunStep({ ...queued, state: 'running', lease_until: future }, now), false);
  assert.equal(canRequestRunStep({ ...queued, state: 'paused' }, now), false);
  assert.equal(canRequestRunStep({ ...queued, state: 'limit', attempts: 3 }, now), false);
});

test('an exhausted run with an expired lease can be closed without a scheduled tick', () => {
  const exhausted = { ...queued, attempts: 3 };
  assert.equal(canRequestRunStep(exhausted, now), true);
  assert.equal(canRequestRunStep({ ...exhausted, state: 'running', lease_until: past }, now), true);
  assert.equal(canRequestRunStep({ ...exhausted, state: 'running', lease_until: future }, now), false);
});

test('manual runs require rollout flags and server credentials', () => {
  const env = {
    PROJECT_WORKSPACES_ENABLED: 'true',
    PROJECT_RUNNER_ENABLED: 'true',
    DEEPSEEK_WORKSPACE_API_KEY: 'fixture-deepseek',
    SUPABASE_SERVICE_ROLE_KEY: 'fixture-supabase',
  };

  assert.equal(canRunWorkspaceJobs(env), true);
  assert.equal(canRunWorkspaceJobs({ ...env, PROJECT_RUNNER_ENABLED: 'false' }), false);
  assert.equal(canRunWorkspaceJobs({ ...env, SUPABASE_SERVICE_ROLE_KEY: '' }), false);
  assert.equal(canRunWorkspaceJobs({ ...env, DEEPSEEK_WORKSPACE_API_KEY: ' ' }), false);
});
