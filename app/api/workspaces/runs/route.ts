import { NextResponse } from 'next/server';
import { getPluginAvailability } from '@/lib/chat/plugin-availability';
import { createAdminClient } from '@/lib/supabase/admin';
import { createClient } from '@/lib/supabase/server';
import { isProjectId } from '@/lib/workspaces/project';
import { canRequestRunStep, canRetryFailedWorkspaceRun, isWorkspaceSearchFailure, canRunWorkspaceJobs, canScheduleWorkspaceWorkflow, nextTeamPlanningPhase, RUN_COLUMNS, workspaceRunActive, type ProjectRun, type TeamPlanningPhase, type TwoAiProjectProgress } from '@/lib/workspaces/run-state';
import { runWorkspaceStep } from '@/lib/workspaces/run-worker';
import { startWorkspaceWorkflow } from '@/lib/workspaces/start-background-workflow';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';
export const maxDuration = 60;

function respond(body: unknown, status = 200) {
  return NextResponse.json(body, { status, headers: { 'Cache-Control': 'private, no-store' } });
}

async function access() {
  if (!getPluginAvailability().workspaces) return { error: respond({ error: 'Workspaces unavailable.' }, 404) } as const;
  const supabase = await createClient();
  const { data: { user }, error } = await supabase.auth.getUser();
  if (error || !user) return { error: respond({ error: 'Sign in to view workspace runs.' }, 401) } as const;
  return { supabase, user } as const;
}

type OverviewRun = Pick<ProjectRun, 'workspace_id' | 'state' | 'retry_at' | 'collaborative'> & {
  review_status: string | null;
  last_planning_phase: TeamPlanningPhase | null;
};

async function readTwoAiProjects(supabase: Awaited<ReturnType<typeof createClient>>, userId: string) {
  // PostgREST supports negative JSON indexes, which the SDK's type parser does not infer.
  const { data, error } = await supabase.from('project_workspace_runs')
    .select('workspace_id,state,retry_at,collaborative:brief->collaborative,review_status:steps->-1->agentReview->>status,last_planning_phase:planning->-1->>phase')
    .eq('user_id', userId).order('created_at', { ascending: false }).limit(36)
    .overrideTypes<OverviewRun[], { merge: false }>();
  if (error) throw error;

  const currentByProject = new Map<string, OverviewRun>();
  for (const run of data ?? []) {
    if (!currentByProject.has(run.workspace_id)) currentByProject.set(run.workspace_id, run);
  }
  const current = [...currentByProject.values()].filter(({ collaborative }) => collaborative === true);
  if (!current.length) return respond({ projects: [] });

  const { data: workspaces, error: workspaceError } = await supabase.from('project_workspaces')
    .select('id,title').eq('user_id', userId).in('id', current.map(({ workspace_id }) => workspace_id));
  if (workspaceError) throw workspaceError;
  const titles = new Map((workspaces ?? []).map(({ id, title }) => [id, title]));

  const projects: TwoAiProjectProgress[] = [];
  for (const run of current) {
    const title = titles.get(run.workspace_id);
    if (typeof title !== 'string') continue;
    const phase = workspaceRunActive(run.state) ? nextTeamPlanningPhase(run.last_planning_phase, Boolean(run.review_status)) : null;
    projects.push({
      workspaceId: run.workspace_id, title, state: run.state, retry_at: run.retry_at,
      reviewPending: run.review_status === 'pending',
      ...(phase ? { planningPhase: phase } : {}),
    });
  }
  projects.sort((first, second) => Number(workspaceRunActive(second.state)) - Number(workspaceRunActive(first.state)));
  return respond({ projects: projects.slice(0, 4) });
}

export async function GET(request: Request) {
  try {
    const scope = await access();
    if (scope.error) return scope.error;
    const params = new URL(request.url).searchParams;
    if (params.get('overview') === 'true') return await readTwoAiProjects(scope.supabase, scope.user.id);
    const workspace = params.get('workspace');
    if (!isProjectId(workspace)) return respond({ error: 'Invalid workspace.' }, 400);
    const runnable = canRunWorkspaceJobs(process.env);
    const [{ data, error }, attachments] = await Promise.all([
      scope.supabase.from('project_workspace_runs').select(RUN_COLUMNS)
        .eq('workspace_id', workspace).eq('user_id', scope.user.id)
        .order('created_at', { ascending: false }).limit(12),
      runnable ? createAdminClient().rpc('project_workspace_run_file_ids', {
        p_workspace_id: workspace, p_user_id: scope.user.id,
      }) : null,
    ]);
    if (error || attachments?.error) throw error ?? attachments?.error;
    const runs = (data ?? []) as ProjectRun[];
    return respond({
      runs, runnable,
      backgroundAvailable: canScheduleWorkspaceWorkflow(process.env),
      canAdvance: runnable && canRequestRunStep(runs[0]),
      hasProjectFiles: Array.isArray(attachments?.data) && attachments.data.length > 0,
    });
  } catch {
    return respond({ error: 'Could not load workspace runs.' }, 500);
  }
}

export async function POST(request: Request) {
  try {
    const scope = await access();
    if (scope.error) return scope.error;
    if (!canRunWorkspaceJobs(process.env)) return respond({ error: 'The workspace runner is unavailable.' }, 503);
    const payload = await request.json().catch(() => null) as {
      workspace?: unknown; useWebSearch?: unknown; useProjectFiles?: unknown; collaborative?: unknown;
      parentRunId?: unknown; parentStep?: unknown; feedback?: unknown;
    } | null;
    const parentRunId = payload?.parentRunId;
    const parentStep = payload?.parentStep;
    const feedback = payload?.feedback ?? '';
    if (!isProjectId(payload?.workspace) || typeof payload?.useWebSearch !== 'boolean' ||
        (payload.useProjectFiles !== undefined && typeof payload.useProjectFiles !== 'boolean') ||
        (payload.collaborative !== undefined && typeof payload.collaborative !== 'boolean') ||
        (parentRunId !== undefined && !isProjectId(parentRunId)) ||
        (parentStep !== undefined && (!parentRunId || typeof parentStep !== 'number' ||
          !Number.isInteger(parentStep) || parentStep < 1 || parentStep > 2_147_483_647)) ||
        typeof feedback !== 'string' || feedback.length > 2000 || (!parentRunId && feedback.trim())) {
      return respond({ error: 'Invalid workspace run.' }, 400);
    }
    if (payload.useWebSearch && !getPluginAvailability().webSearch) {
      return respond({ error: 'Web Search is unavailable.' }, 503);
    }
    const admin = createAdminClient();
    const queueArgs = {
      p_workspace_id: payload.workspace, p_user_id: scope.user.id, p_use_search: payload.useWebSearch,
      p_use_files: payload.useProjectFiles === true, p_parent_run_id: parentRunId ?? null, p_feedback: feedback.trim(),
    };
    const queue = payload.collaborative === true
      ? admin.rpc('queue_collaborative_workspace_run', { ...queueArgs, p_parent_step: parentStep ?? null })
      : parentStep === undefined
        ? admin.rpc('queue_project_workspace_run', queueArgs)
        : admin.rpc('queue_project_workspace_run_from_step', { ...queueArgs, p_parent_step: parentStep });
    const { data, error } = await queue.select(RUN_COLUMNS).single();
    if (error?.code === 'P0002') {
      return respond({ error: parentRunId ? 'Saved workspace draft not found.' : 'Workspace not found.' }, 404);
    }
    if (error?.code === '42501') return respond({ error: 'A Pro or Unlimited plan is required.' }, 403);
    if (error?.code === '23505') return respond({ error: 'This workspace already has an open run.' }, 409);
    if (error?.code === '22023') {
      return respond({ error: error.message === 'No usable project files.'
        ? 'Attach a readable file to the project chat before using project files.'
        : 'Enable Web Search for this workspace first.' }, 400);
    }
    if (error?.code === 'P0001') return respond({ code: 'WORKSPACE_DAILY_LIMIT', error: 'Workspace run limit reached for the rolling 24-hour period. Retry an eligible failed run without starting a new one.' }, 429);
    if (error) throw error;
    const run = data as ProjectRun;
    if (run.collaborative) run.workflow_run_id = await startWorkspaceWorkflow(run.id, scope.user.id).catch(() => null);
    return respond({ run }, 201);
  } catch {
    return respond({ error: 'Could not start the workspace run.' }, 500);
  }
}

export async function PATCH(request: Request) {
  try {
    const scope = await access();
    if (scope.error) return scope.error;
    const payload = await request.json().catch(() => null) as { id?: unknown; action?: unknown; withoutWebSearch?: unknown } | null;
    if (!isProjectId(payload?.id) || (payload.action !== 'pause' && payload.action !== 'resume' && payload.action !== 'end' && payload.action !== 'advance' && payload.action !== 'background' && payload.action !== 'retry')) {
      return respond({ error: 'Invalid workspace run action.' }, 400);
    }
    if (payload.withoutWebSearch !== undefined && (payload.action !== 'retry' || typeof payload.withoutWebSearch !== 'boolean')) return respond({ error: 'Invalid retry options.' }, 400);
    if (payload.action === 'retry') {
      if (!canRunWorkspaceJobs(process.env)) return respond({ error: 'The workspace runner is unavailable.' }, 503);
      const { data: owned, error: readError } = await scope.supabase.from('project_workspace_runs').select(RUN_COLUMNS)
        .eq('id', payload.id).eq('user_id', scope.user.id).maybeSingle();
      if (readError) throw readError;
      if (!owned) return respond({ error: 'Run not found.' }, 404);
      const before = owned as ProjectRun;
      if (!canRetryFailedWorkspaceRun(before)) return respond({ error: 'This run cannot be retried with its remaining attempts.' }, 409);
      if (payload.withoutWebSearch === true && !isWorkspaceSearchFailure(before.last_error)) return respond({ error: 'Only a failed Web Search run can use this retry option.' }, 409);
      const { data: entitlement, error: entitlementError } = await scope.supabase.from('subscriptions').select('plan,status')
        .eq('user_id', scope.user.id).maybeSingle();
      if (entitlementError) throw entitlementError;
      if (!entitlement || !['active', 'trialing'].includes(entitlement.status) ||
          (entitlement.plan !== before.plan && !(before.plan === 'pro' && entitlement.plan === 'unlimited'))) {
        return respond({ error: 'An eligible paid plan is required to retry this run.' }, 403);
      }
      // Reopen the same row. CAS prevents duplicate recovery, and the existing
      // unique open-run index prevents concurrent runs for one workspace.
      const { data, error } = await createAdminClient().from('project_workspace_runs').update({
        state: 'queued', last_error: null, retry_at: null, lease_id: null, lease_until: null,
        ...(payload.withoutWebSearch === true ? { use_web_search: false } : {}),
        workflow_run_id: null, workflow_dispatch_at: null, updated_at: new Date().toISOString(),
      }).eq('id', before.id).eq('user_id', scope.user.id).eq('state', 'failed')
        .eq('attempts', before.attempts).eq('max_steps', before.max_steps).eq('last_error', before.last_error!)
        .select(RUN_COLUMNS).maybeSingle();
      if (error?.code === '23505') return respond({ error: 'This workspace already has an open run.' }, 409);
      if (error) throw error;
      if (!data) return respond({ error: 'This run changed. Refresh and try again.' }, 409);
      const run = data as ProjectRun;
      if (run.collaborative) run.workflow_run_id = await startWorkspaceWorkflow(run.id, scope.user.id).catch(() => null);
      return respond({ run });
    }
    if (payload.action === 'background') {
      if (!canScheduleWorkspaceWorkflow(process.env)) return respond({ error: 'Background runs are unavailable.' }, 503);
      const readOwnedRun = async () => {
        const { data, error } = await scope.supabase.from('project_workspace_runs').select(RUN_COLUMNS)
          .eq('id', payload.id).eq('user_id', scope.user.id).maybeSingle();
        if (error) throw error;
        return data as ProjectRun | null;
      };
      const before = await readOwnedRun();
      if (!before) return respond({ error: 'Run not found.' }, 404);
      if (!before.collaborative || !workspaceRunActive(before.state)) {
        return respond({ error: 'This run cannot start in the background.' }, 409);
      }
      let workflowId: string | null;
      try {
        workflowId = await startWorkspaceWorkflow(before.id, scope.user.id, before.workflow_run_id);
      } catch {
        return respond({ error: 'Could not check background work. Try again shortly.' }, 503);
      }
      const run = await readOwnedRun();
      if (!run) return respond({ error: 'Run not found.' }, 404);
      if (!workspaceRunActive(run.state)) return respond({ run });
      if (!run.workflow_run_id || (!workflowId && before.workflow_run_id === run.workflow_run_id)) {
        return respond({ error: 'Background work could not be confirmed yet. Try again shortly.' }, 409);
      }
      return respond({
        run,
        background: run.workflow_run_id === before.workflow_run_id ? 'running'
          : before.workflow_run_id ? 'restarted' : 'started',
      });
    }
    if (payload.action === 'advance') {
      const key = process.env.DEEPSEEK_WORKSPACE_API_KEY?.trim();
      if (!canRunWorkspaceJobs(process.env) || !key) return respond({ error: 'The workspace runner is unavailable.' }, 503);
      const outcome = await runWorkspaceStep(createAdminClient(), key, { id: payload.id, userId: scope.user.id });
      if (outcome !== 'unavailable') return respond({ processed: outcome === 'saved' });

      const { data, error } = await scope.supabase.from('project_workspace_runs').select('state')
        .eq('id', payload.id).eq('user_id', scope.user.id).maybeSingle();
      if (error) throw error;
      // The database can close a spent run or pause it after an entitlement change.
      if (data?.state === 'limit' || data?.state === 'paused') return respond({ processed: false });
      return respond({ error: 'This run is not ready for another step.' }, 409);
    }

    const transitions = {
      pause: { from: ['queued', 'running'], to: 'paused' },
      resume: { from: ['paused'], to: 'queued' },
      end: { from: ['queued', 'running', 'paused'], to: 'ended' },
    };
    if (payload.action === 'resume' && !canRunWorkspaceJobs(process.env)) {
      return respond({ error: 'The workspace runner is unavailable.' }, 503);
    }
    const transition = transitions[payload.action];
    const { data, error } = await createAdminClient().from('project_workspace_runs').update({
      state: transition.to, lease_id: null, lease_until: null, updated_at: new Date().toISOString(),
      workflow_run_id: null, workflow_dispatch_at: null,
      ...(payload.action === 'end' ? { retry_at: null, last_error: null } : {}),
    }).eq('id', payload.id).eq('user_id', scope.user.id)
      .in('state', transition.from).select(RUN_COLUMNS).maybeSingle();
    if (error) throw error;
    if (!data) return respond({ error: 'No matching run can take that action.' }, 409);
    const run = data as ProjectRun;
    if (payload.action === 'resume' && run.collaborative) {
      run.workflow_run_id = await startWorkspaceWorkflow(run.id, scope.user.id).catch(() => null);
    }
    return respond({ run });
  } catch {
    return respond({ error: 'Could not update the workspace run.' }, 500);
  }
}
