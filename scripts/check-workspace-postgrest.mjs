import assert from 'node:assert/strict';
import { createHmac } from 'node:crypto';
import { registerHooks } from 'node:module';
import { createClient } from '@supabase/supabase-js';

const origin = 'http://127.0.0.1:3102';
const requiredFiles = ['README.md', 'src/checklist.md'];
const ownerId = '33333333-3333-4333-8333-333333333333';
const otherId = '22222222-2222-4222-8222-222222222222';
const secret = process.env.CHATOTL_POSTGREST_JWT_SECRET;
assert.ok(secret?.startsWith('chatotl-disposable-'), 'Use the disposable PostgREST fixture.');

function client(role, sub) {
  const encode = (value) => Buffer.from(JSON.stringify(value)).toString('base64url');
  const claims = encode({ role, sub, exp: Math.floor(Date.now() / 1000) + 300 });
  const unsigned = encode({ alg: 'HS256', typ: 'JWT' }) + '.' + claims;
  const key = unsigned + '.' + createHmac('sha256', secret).update(unsigned).digest('base64url');
  return createClient(origin, key, {
    auth: { persistSession: false, autoRefreshToken: false },
    global: {
      fetch(input, init) {
        const url = new URL(input);
        assert.equal(url.origin, origin);
        assert.ok(url.pathname.startsWith('/rest/v1/'));
        // Standalone PostgREST serves the same routes without Supabase's gateway prefix.
        url.pathname = url.pathname.slice('/rest/v1'.length);
        return nativeFetch(url, init);
      },
    },
  });
}

async function dataFrom(request) {
  const { data, error } = await request;
  assert.equal(error, null, error?.message);
  return data;
}

const nativeFetch = globalThis.fetch;
const providerRequests = [];
globalThis.fetch = async (url, init) => {
  assert.equal(url, 'https://api.deepseek.com/v1/chat/completions');
  assert.equal(init.headers.Authorization, 'Bearer fixture-deepseek');
  const body = JSON.parse(init.body);
  assert.equal(body.model, 'deepseek-flash');
  const task = JSON.parse(body.messages.at(-1).content);
  assert.deepEqual(task.brief.requiredFiles, requiredFiles);
  providerRequests.push(task);
  return Response.json({ choices: [{ finish_reason: 'stop', message: { content: JSON.stringify({
    summary: 'Saved the fixture draft',
    artifact: task.previous ? 'Draft with a checklist' : 'First draft',
    nextStep: '',
    readyForReview: true,
    files: task.previous ? [{ path: 'src/checklist.md', content: '# Checklist' }] : [{ path: 'README.md', content: '# Fixture' }],
  }) } }] });
};

const root = new URL('../', import.meta.url);
const aliases = registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.startsWith('@/')) return nextResolve(new URL(specifier.slice(2) + '.ts', root).href, context);
    return nextResolve(specifier, context);
  },
});

try {
  const { runWorkspaceStep } = await import('../lib/workspaces/run-worker.ts');
  const { RUN_COLUMNS } = await import('../lib/workspaces/run-state.ts');
  const { PROJECT_COLUMNS } = await import('../lib/workspaces/project.ts');
  const service = client('service_role');
  const owner = client('authenticated', ownerId);
  const other = client('authenticated', otherId);

  const workspace = await dataFrom(service.rpc('create_project_workspace_with_files', {
    p_user_id: ownerId, p_title: 'PostgREST workspace', p_goal: 'Write documentation',
    p_completion_criteria: 'Include a checklist', p_web_search_enabled: false, p_required_files: requiredFiles,
  }).select(PROJECT_COLUMNS).single());
  assert.deepEqual(workspace.required_files, requiredFiles);
  assert.deepEqual(await dataFrom(other.from('project_workspaces').select('id').eq('id', workspace.id)), []);

  const queueArgs = {
    p_workspace_id: workspace.id, p_user_id: ownerId, p_use_search: false, p_use_files: false,
    p_parent_run_id: null, p_feedback: '',
  };
  const run = await dataFrom(service.rpc('queue_project_workspace_run', queueArgs).select(RUN_COLUMNS).single());
  const denied = await owner.rpc('claim_project_workspace_run_scoped', { p_run_id: run.id, p_user_id: ownerId });
  assert.equal(denied.error?.code, '42501');
  const readRun = (id) => dataFrom(owner.from('project_workspace_runs').select(RUN_COLUMNS).eq('id', id).single());

  assert.equal(await runWorkspaceStep(service, 'fixture-deepseek', { id: run.id, userId: otherId }), 'unavailable');
  assert.equal(providerRequests.length, 0);
  const target = { id: run.id, userId: ownerId };
  assert.equal(await runWorkspaceStep(service, 'fixture-deepseek', target), 'saved');
  const first = await readRun(run.id);
  assert.equal(first.state, 'queued');
  assert.equal(first.steps[0].readyForReview, false);
  const requiredChecks = [{ path: 'README.md', status: 'present' }, { path: 'src/checklist.md', status: 'missing' }];
  assert.deepEqual(first.steps[0].requiredFileChecks, requiredChecks);

  assert.equal(await runWorkspaceStep(service, 'fixture-deepseek', target), 'saved');
  const current = await readRun(run.id);
  assert.equal(current.state, 'review');
  assert.deepEqual(providerRequests[1].previous.requiredFileChecks, requiredChecks);
  assert.deepEqual(await dataFrom(other.from('project_workspace_runs').select('id').eq('id', run.id)), []);

  const branch = await dataFrom(service.rpc('queue_project_workspace_run_from_step', {
    ...queueArgs, p_parent_run_id: run.id, p_parent_step: 1, p_feedback: 'Resume the first draft',
  }).select(RUN_COLUMNS).single());
  assert.equal(branch.parent_step, 1);
  assert.equal(await runWorkspaceStep(service, 'fixture-deepseek', { id: branch.id, userId: ownerId }), 'saved');
  assert.equal(providerRequests[2].previous.artifact, 'First draft');
  assert.deepEqual((await readRun(run.id)).steps, current.steps);
  console.log('PostgREST workspace contract passed: signed row isolation, scoped claims, file review checks, saved-step branching.');
} finally {
  globalThis.fetch = nativeFetch;
  aliases.deregister();
}
