import { createServer } from 'node:http';
import { registerHooks } from 'node:module';
import { once } from 'node:events';
import { randomUUID } from 'node:crypto';

if (process.env.VERCEL_ENV !== 'preview' || !process.env.DEEPSEEK_WORKSPACE_API_KEY?.trim()) {
  throw new Error('The isolated workspace smoke check requires the dedicated key on Vercel Preview.');
}

const cronSecret = randomUUID();
const serviceRole = 'fixture-workspace-service-role';
const plans = ['pro', 'unlimited'];
const jobs = plans.map((plan) => ({
  id: randomUUID(), workspace_id: randomUUID(), user_id: randomUUID(), plan,
  state: 'queued', attempts: 0, max_steps: 1, steps: [], use_web_search: false,
  brief: {
    title: 'Synthetic workspace smoke check',
    goal: 'Create exactly one text project file named README.md with the content # Workspace smoke test',
    criteria: 'Return README.md at the root with the specified heading. Do not include other files.',
  },
}));

const fixture = createServer(async (request, response) => {
  const json = (value, status = 200) =>
    response.writeHead(status, { 'Content-Type': 'application/json' }).end(JSON.stringify(value));
  try {
    if (request.headers.authorization !== 'Bearer ' + serviceRole) {
      json({ message: 'Unexpected fixture authorization' }, 401); return;
    }
    const url = new URL(request.url, 'http://127.0.0.1');
    const single = request.headers.accept?.includes('vnd.pgrst.object');
    if (url.pathname === '/rest/v1/rpc/claim_project_workspace_run' && request.method === 'POST') {
      const run = jobs.find(({ state }) => state === 'queued');
      if (run) Object.assign(run, { state: 'running', attempts: 1, lease_id: randomUUID() });
      json(single ? (run ?? null) : (run ? [run] : [])); return;
    }
    if (url.pathname === '/rest/v1/project_workspace_runs' && request.method === 'PATCH') {
      const run = jobs.find((job) => url.searchParams.get('id') === 'eq.' + job.id &&
        url.searchParams.get('lease_id') === 'eq.' + job.lease_id &&
        url.searchParams.get('state') === 'eq.running' && job.state === 'running');
      if (!run) { json(single ? null : []); return; }
      let body = '';
      for await (const part of request) body += part;
      Object.assign(run, JSON.parse(body));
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
    if (specifier === 'next/server') return nextResolve('next/server.js', context);
    return nextResolve(specifier, context);
  },
});
try {
  // These process-local overrides keep the real Supabase project out of the test.
  process.env.NEXT_PUBLIC_SUPABASE_URL = 'http://127.0.0.1:' + fixture.address().port;
  process.env.SUPABASE_SERVICE_ROLE_KEY = serviceRole;
  process.env.PROJECT_WORKSPACES_ENABLED = 'true';
  process.env.PROJECT_RUNNER_ENABLED = 'true';
  process.env.CRON_SECRET = cronSecret;
  const { GET } = await import('../app/api/workspace-runner/route.ts');
  for (const job of jobs) {
    const response = await GET(new Request('http://127.0.0.1/api/workspace-runner', {
      headers: { Authorization: 'Bearer ' + cronSecret },
    }));
    const result = await response.json();
    const file = job.steps.at(-1)?.files?.find(({ path }) => path === 'README.md');
    if (!response.ok || !result.processed || !['review', 'limit'].includes(job.state) ||
        !file?.content.includes('# Workspace smoke test')) {
      console.error('Isolated workspace runner smoke check', job.plan, 'FAILED', response.status, job.state);
      process.exitCode = 1;
    } else {
      console.log('Isolated workspace runner smoke check', job.plan, 'PASS');
    }
  }
} finally {
  aliases.deregister();
  fixture.closeAllConnections();
  await new Promise((resolve) => fixture.close(resolve));
}
