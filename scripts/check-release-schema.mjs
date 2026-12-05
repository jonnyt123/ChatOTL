import assert from 'node:assert/strict';
import { getWorkspaceRuntimeReadiness } from '../lib/workspaces/runtime-readiness.mjs';

assert.ok(['preview', 'production'].includes(process.env.VERCEL_ENV), 'Run this check in a Vercel deployment.');
const base = new URL(process.env.NEXT_PUBLIC_SUPABASE_URL);
assert.equal(base.origin, 'https://hajxcajifomaeiojidah.supabase.co', 'Expected ChatOTL’s configured Supabase project.');
const key = process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY ?? process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY;
assert.ok(key, 'The deployment is missing its Supabase publishable key.');

const headers = new Headers({ apikey: key });
if (key.startsWith('eyJ')) headers.set('Authorization', 'Bearer ' + key);

async function checkColumn(table, column) {
  const endpoint = new URL('/rest/v1/' + table, base);
  endpoint.searchParams.set('select', column);
  endpoint.searchParams.set('limit', '0');
  const result = await fetch(endpoint, { headers, signal: AbortSignal.timeout(8_000), redirect: 'error' });
  const error = result.ok ? null : await result.json().catch(() => null);
  if (result.ok) await result.body?.cancel();
  return {
    available: result.ok || error?.code === '42501',
    access: result.ok ? 'available' : error?.code === '42501' ? 'restricted' : 'unavailable',
    status: result.status,
  };
}

const checks = {
  chat: ['messages', 'id'],
  writingPreferences: ['user_settings', 'system_instructions'],
  ideaButtonPreference: ['user_settings', 'chat_idea_buttons'],
  workspaces: ['project_workspaces', 'run_files_default'],
  workspaceRuns: ['project_workspace_runs', 'brief'],
  workflows: ['project_workspace_runs', 'workflow_run_id,workflow_dispatch_at,planning'],
};
const results = Object.fromEntries(await Promise.all(Object.entries(checks).map(async ([label, [table, column]]) =>
  [label, await checkColumn(table, column)],
)));
const readiness = getWorkspaceRuntimeReadiness(process.env);
const gates = {
  workspaceEnabled: process.env.PROJECT_WORKSPACES_ENABLED === 'true',
  runnerEnabled: process.env.PROJECT_RUNNER_ENABLED === 'true',
  workflowEnabled: process.env.PROJECT_WORKFLOW_ENABLED === 'true',
  webSearchConfigured: Boolean(process.env.BRAVE_SEARCH_API_KEY?.trim()),
};
console.log('ChatOTL release schema ' + JSON.stringify({ database: base.hostname, results, gates, readiness }));
assert.ok(results.chat.available && results.writingPreferences.available, 'Chat and writing preferences must be available.');
if (gates.workspaceEnabled || gates.runnerEnabled) {
  assert.ok(results.workspaces.available && results.workspaceRuns.available, 'Apply the workspace migrations before enabling workspaces.');
}

if (gates.workspaceEnabled) assert.ok(readiness.workspaces, 'Workspace flag requires a server key.');
if (gates.runnerEnabled) assert.ok(readiness.collaborativeRuns, 'Runner flag requires workspace and provider configuration.');
if (gates.workflowEnabled) {
  assert.ok(readiness.backgroundRuns, 'Workflow flag requires a configured workspace runner.');
  assert.ok(results.workflows.available, 'Apply the background workflow migration before enabling it.');
}
