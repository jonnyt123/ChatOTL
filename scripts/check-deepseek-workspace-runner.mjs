import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { registerHooks } from 'node:module';
import { once } from 'node:events';
import { randomUUID } from 'node:crypto';

const workspaceKey = process.env.DEEPSEEK_WORKSPACE_API_KEY?.trim();
if (process.env.VERCEL_ENV !== 'preview' || !workspaceKey || !process.env.DEEPSEEK_API_KEY?.trim()) {
  throw new Error('The isolated DeepSeek smoke check requires Chat and Workspace keys on Vercel Preview.');
}

const serviceRole = 'fixture-workspace-service-role';
const jobs = ['pro', 'unlimited'].map((plan) => ({
  id: randomUUID(), workspace_id: randomUUID(), user_id: randomUUID(), plan,
  state: 'queued', attempts: 0, max_steps: 2, steps: [], use_web_search: false,
  brief: {
    title: 'Synthetic workspace smoke check',
    goal: 'Develop a community garden guide for residents. Create a single text file named README.md with the heading # Workspace smoke test.',
    criteria: 'Return README.md at the root with that heading. Keep the guide under 150 words and do not include other files.',
    requiredFiles: ['README.md'],
  },
}));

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

  const { createDirectionPrompt, ideaDirectionsPrompt, splitIdeaDirections } = await import('../lib/chat/idea-directions.ts');
  const { getDefaultProvider } = await import('../lib/ai/providers.ts');
  const { createAdminClient } = await import('../lib/supabase/admin.ts');
  const { runWorkspaceStep } = await import('../lib/workspaces/run-worker.ts');

  const provider = getDefaultProvider();
  const idea = { role: 'user', content: 'Brainstorm a community garden app for residents who share one small garden. Keep the reply brief.' };
  const { marker, prompt } = ideaDirectionsPrompt(randomUUID());
  const splitter = splitIdeaDirections(marker);
  let content = '';
  for await (const token of provider.streamChatCompletion({
    model: 'deepseek-chat', messages: [{ role: 'system', content: prompt }, idea],
  })) {
    content += splitter.push(token);
  }
  const { tail, directions } = splitter.finish();
  content += tail;
  assert.ok(content.trim() && !content.includes(marker), 'The chat reply should contain readable text.');
  assert.equal(directions.length, 3, 'The live chat model should return three valid directions.');
  console.log('DeepSeek preview smoke: chat stream returned three valid directions.');

  let followUp = '';
  for await (const token of provider.streamChatCompletion({
    model: 'deepseek-chat',
    messages: [idea, { role: 'assistant', content },
      { role: 'user', content: createDirectionPrompt(directions[1]) + ' Keep the draft under 150 words.' }],
  })) {
    followUp += token;
  }
  assert.ok(followUp.trim(), 'The live chat model should create a draft from the selected direction.');
  console.log('DeepSeek preview smoke: selected chat direction produced a draft.');

  const admin = createAdminClient();
  async function runAndVerify(job) {
    const label = job.feedback ? 'selected workspace direction' : job.plan + ' workspace directions';
    for (let attempt = 0; attempt < job.max_steps && job.state === 'queued'; attempt++) {
      const result = await runWorkspaceStep(admin, workspaceKey, { id: job.id, userId: job.user_id });
      assert.equal(result, 'saved', 'The live workspace worker should save the ' + label + ' result.');
    }
    assert.ok(['review', 'limit'].includes(job.state), 'Unexpected run state for ' + label + '.');
    const step = job.steps.at(-1);
    const readme = step?.files?.find(({ path }) => path === 'README.md');
    assert.ok(readme?.content.trim(), 'The live model should save a non-empty README for ' + label + '.');
    assert.deepEqual(step.requiredFileChecks, [{ path: 'README.md', status: 'present' }]);
    assert.equal(step.directions?.length, 3, 'The live model should return three valid directions for ' + label + '.');
    if (job.checkpoint) assert.notEqual(step.artifact, job.checkpoint.artifact, 'The selected direction should develop the saved draft.');
    console.log('DeepSeek preview smoke: ' + label + ' passed after ' + job.attempts + ' attempt(s).');
    return step;
  }

  const first = await runAndVerify(jobs[0]);
  await runAndVerify(jobs[1]);
  const branch = {
    ...jobs[0], id: randomUUID(), state: 'queued', attempts: 0, steps: [],
    checkpoint: structuredClone(first), feedback: createDirectionPrompt(first.directions[1]),
  };
  jobs.push(branch);
  await runAndVerify(branch);
} finally {
  aliases.deregister();
  fixture.closeAllConnections();
  await new Promise((resolve) => fixture.close(resolve));
}
