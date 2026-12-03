import { timingSafeEqual } from 'node:crypto';
import { NextResponse } from 'next/server';
import { getPluginAvailability } from '@/lib/chat/plugin-availability';
import { searchWeb, webSearchContext } from '@/lib/chat/web-sources';
import { createAdminClient } from '@/lib/supabase/admin';
import { runDeepSeekProjectStep, type ProjectBrief } from '@/lib/workspaces/deepseek-runner';
import { canRunWorkspaceJobs, nextRunState, type ProjectRun, type RunStep } from '@/lib/workspaces/run-state';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';
export const maxDuration = 60;

type ClaimedRun = ProjectRun & { brief: ProjectBrief; use_web_search: boolean; lease_id: string; checkpoint: RunStep | null };

function authorized(request: Request, secret: string) {
  const incoming = Buffer.from(request.headers.get('authorization') ?? '');
  const expected = Buffer.from('Bearer ' + secret);
  return incoming.length === expected.length && timingSafeEqual(incoming, expected);
}

export async function GET(request: Request) {
  const secret = process.env.CRON_SECRET;
  const key = process.env.DEEPSEEK_WORKSPACE_API_KEY?.trim();
  if (!canRunWorkspaceJobs(process.env) || !secret || !key) {
    return NextResponse.json({ error: 'Workspace runner unavailable.' }, { status: 404 });
  }
  if (!authorized(request, secret)) return NextResponse.json({ error: 'Unauthorized.' }, { status: 401 });

  const admin = createAdminClient();
  const { data, error } = await admin.rpc('claim_project_workspace_run').maybeSingle();
  if (error) return NextResponse.json({ error: 'Could not claim a workspace run.' }, { status: 500 });
  if (!data) return NextResponse.json({ processed: false });
  const run = data as ClaimedRun;
  const signal = AbortSignal.timeout(42_000);
  let update: Record<string, unknown>;
  try {
    const priorSources = run.steps.at(-1)?.sources ?? run.checkpoint?.sources ?? [];
    const webKey = process.env.BRAVE_SEARCH_API_KEY?.trim();
    const results = run.use_web_search && !run.steps.length && getPluginAvailability().webSearch && webKey
      ? await searchWeb(run.brief.goal, webKey, signal)
      : [];
    const sources = results.length ? results.map(({ title, url }) => ({ title, url })) : priorSources.slice(0, 5);
    const reference = results.length ? webSearchContext(results) : undefined;
    const step = await runDeepSeekProjectStep({ ...run, reference }, key, signal);
    update = {
      steps: [...run.steps, { ...step, sources }],
      state: nextRunState(run, step),
      last_error: null,
    };
  } catch {
    update = { state: 'failed', last_error: 'The provider could not complete this step. Saved progress is still available.' };
  }

  const { data: written, error: writeError } = await admin.from('project_workspace_runs')
    .update({ ...update, lease_id: null, lease_until: null, updated_at: new Date().toISOString() })
    .eq('id', run.id).eq('lease_id', run.lease_id).eq('state', 'running').select('id').maybeSingle();
  if (writeError) return NextResponse.json({ error: 'Could not save the workspace step.' }, { status: 500 });
  return NextResponse.json({ processed: Boolean(written) });
}
