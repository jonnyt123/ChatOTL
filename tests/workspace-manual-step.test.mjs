import assert from 'node:assert/strict';
import test from 'node:test';
import { canRequestRunStep, canRunWorkspaceJobs, canScheduleWorkspaceWorkflow, nextTeamPlanningPhase, nextWorkspaceTurnAt, readTeamPlanningNote } from '../lib/workspaces/run-state.ts';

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
  assert.equal(canRunWorkspaceJobs({ ...env, SUPABASE_SERVICE_ROLE_KEY: '', SUPABASE_SECRET_KEY: 'fixture-secret' }), true);
  assert.equal(canRunWorkspaceJobs({ ...env, SUPABASE_SERVICE_ROLE_KEY: '', SUPABASE_SECRET_KEY: ' ' }), false);
  assert.equal(canRunWorkspaceJobs({ ...env, DEEPSEEK_WORKSPACE_API_KEY: ' ' }), false);
});

test('durable work follows the saved retry and lease times and exits when paused', () => {
  const now = Date.parse('2026-12-05T10:00:00Z');
  const later = new Date(now + 60_000).toISOString();
  assert.equal(nextWorkspaceTurnAt({ state: 'queued', retry_at: later, lease_until: null }, now), now + 60_000);
  assert.equal(nextWorkspaceTurnAt({ state: 'running', retry_at: null, lease_until: later }, now), now + 60_000);
  assert.equal(nextWorkspaceTurnAt({ state: 'queued', retry_at: null, lease_until: null }, now), now);
  assert.equal(nextWorkspaceTurnAt({ state: 'paused', retry_at: later, lease_until: null }, now), null);
  assert.equal(nextWorkspaceTurnAt({ state: 'review', retry_at: null, lease_until: null }, now), null);
  assert.equal(canScheduleWorkspaceWorkflow({
    PROJECT_WORKFLOW_ENABLED: 'true', PROJECT_WORKSPACES_ENABLED: 'true', PROJECT_RUNNER_ENABLED: 'false',
  }), false);
});

test('two-AI planning advances from interpretation to an agreed plan before a draft', () => {
  assert.equal(nextTeamPlanningPhase(null, false), 'interpret');
  assert.equal(nextTeamPlanningPhase('interpret', false), 'suggest');
  assert.equal(nextTeamPlanningPhase('suggest', false), 'propose');
  assert.equal(nextTeamPlanningPhase('propose', false), 'agree');
  assert.equal(nextTeamPlanningPhase('agree', false), null);
  assert.equal(nextTeamPlanningPhase(null, true), null);
});

test('the final plan needs usable checks and blocked notes contain no next steps', () => {
  const draft = { status: 'ready', summary: 'Save the guide.', points: ['Write the guide.'], checks: [] };
  assert.throws(() => readTeamPlanningNote(JSON.stringify(draft), 'agree'));
  const agreed = { ...draft, checks: [' The file opens. '] };
  assert.deepEqual(readTeamPlanningNote(JSON.stringify(agreed), 'agree').checks, ['The file opens.']);
  assert.throws(() => readTeamPlanningNote(JSON.stringify({ ...draft, status: 'blocked' }), 'interpret'));
});
