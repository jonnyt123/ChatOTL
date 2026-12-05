import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { registerHooks } from 'node:module';
import { once } from 'node:events';
import { randomUUID } from 'node:crypto';

// Preview-only live provider smoke. No production database writes or payment calls.
const workspaceKey = process.env.DEEPSEEK_WORKSPACE_API_KEY?.trim();
if (process.env.VERCEL_ENV !== 'preview' || !workspaceKey) {
  throw new Error('The isolated two-AI smoke requires the workspace key on Vercel Preview.');
}
const serviceRole = 'fixture-workspace-service-role';
const job = {
  id: randomUUID(), workspace_id: randomUUID(), user_id: randomUUID(), plan: 'pro',
  state: 'queued', attempts: 0, max_steps: 6, steps: [], use_web_search: false,
  brief: {
    title: 'Synthetic two-AI smoke check',
    goal: 'Create a very short community seed swap guide with a single root README.md file.',
    criteria: 'README.md must contain the heading # Seed swap, a checklist with at least three concrete tasks, and a review note. No additional files. Keep the guide under 150 words.',
    requiredFiles: ['README.md'], collaborative: true,
  },
};
const jobs = [job];

async function readBody(request) {
  let body = '';
  for await (const part of request) body += part;
  return JSON.parse(body);
}

const fixture = createServer(async (request, response) => {
  const json = (value, status = 200) =>
    response.writeHead(status, { 'Content-Type': 'application/json' }).end(JSON.stringify(value));
  try {
    if (request.headers.authorization !== 'Bearer ' + serviceRole) {
      json({ message: 'Unexpected fixture authorization' }, 401); return;
    }
    const url = new URL(request.url, 'http://127.0.0.1');
    const single = request.headers.accept?.includes('vnd.pgrst.object');
    if (url.pathname === '/rest/v1/rpc/claim_project_workspace_run_scoped' && request.method === 'POST') {
      const { p_run_id, p_user_id } = await readBody(request);
      const run = jobs.find(({ id, user_id, state }) => id === p_run_id && user_id === p_user_id && state === 'queued');
      if (run) Object.assign(run, { state: 'running', attempts: run.attempts + 1, lease_id: randomUUID() });
      json(single ? (run ?? null) : (run ? [run] : [])); return;
    }
    if (url.pathname === '/rest/v1/project_workspace_runs' && request.method === 'PATCH') {
      const run = jobs.find((job) => url.searchParams.get('id') === 'eq.' + job.id &&
        url.searchParams.get('lease_id') === 'eq.' + job.lease_id &&
        url.searchParams.get('state') === 'eq.running' && job.state === 'running');
      if (!run) { json(single ? null : []); return; }
      Object.assign(run, await readBody(request));
      json(single ? { id: run.id } : [{ id: run.id }]); return;
    }
    json({ message: 'Unexpected fixture request' }, 404);
  } catch {
    json({ message: 'Workspace fixture failure' }, 500);
  }
});

fixture.listen(0, '127.0.0.1');
await once(fixture, 'listening');
const root = new URL('../', import.meta.url);
const aliases = registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.startsWith('@/')) return nextResolve(new URL(specifier.slice(2) + '.ts', root).href, context);
    return nextResolve(specifier, context);
  },
});
try {
  // Use the preview’s provider credentials and a loopback database for synthetic runs.
  process.env.NEXT_PUBLIC_SUPABASE_URL = 'http://127.0.0.1:' + fixture.address().port;
  process.env.SUPABASE_SERVICE_ROLE_KEY = serviceRole;
  process.env.AI_BASE_URL = 'https://api.deepseek.com';

  const { createAdminClient } = await import('../lib/supabase/admin.ts');
  const { runWorkspaceStep } = await import('../lib/workspaces/run-worker.ts');
  const admin = createAdminClient();
  let builders = 0;
  let reviewers = 0;
  for (let turn = 0; turn < job.max_steps && job.state === 'queued'; turn++) {
    const reviewing = job.steps.at(-1)?.agentReview?.status === 'pending';
    const result = await runWorkspaceStep(admin, workspaceKey, { id: job.id, userId: job.user_id });
    assert.equal(result, 'saved');
    assert.equal(job.retry_at, null, 'Provider retry interrupted the live smoke.');
    assert.notEqual(job.state, 'failed', 'Provider did not produce a valid saved turn.');
    const latest = job.steps.at(-1);
    assert.ok(latest?.artifact?.trim(), 'A durable draft must be saved.');
    if (reviewing) {
      reviewers++;
      assert.ok(['ready', 'changes_requested'].includes(latest.agentReview?.status));
      assert.ok(latest.agentReview.summary?.trim());
      console.log('Live two-AI smoke: Reviewer turn saved (' + latest.agentReview.status + ').');
    } else {
      builders++;
      assert.equal(latest.agentReview?.status, 'pending');
      console.log('Live two-AI smoke: Builder turn saved.');
    }
  }
  assert.ok(builders >= 1 && reviewers >= 1, 'Both independent live model roles must finish.');
  assert.ok(['review', 'limit'].includes(job.state), 'Expected a bounded terminal state.');
  const final = job.steps.at(-1);
  assert.ok(final.files?.find(({path}) => path === 'README.md')?.content?.trim());
  assert.deepEqual(final.requiredFileChecks, [{path:'README.md',status:'present'}]);
  console.log('LIVE_TWO_AI_SMOKE_PASS builders=' + builders + ' reviewers=' + reviewers + ' state=' + job.state + ' attempts=' + job.attempts + ' productionDatabaseWrites=0');
} finally {
  aliases.deregister();
  fixture.closeAllConnections();
  await new Promise((resolve) => fixture.close(resolve));
}
