import { NextResponse } from 'next/server';
import { getPluginAvailability } from '@/lib/chat/plugin-availability';
import { createAdminClient } from '@/lib/supabase/admin';
import { createClient } from '@/lib/supabase/server';
import { isProjectId } from '@/lib/workspaces/project';
import { canRequestRunStep, canRunWorkspaceJobs, RUN_COLUMNS, type ProjectRun } from '@/lib/workspaces/run-state';
import { runWorkspaceStep } from '@/lib/workspaces/run-worker';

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

export async function GET(request: Request) {
  try {
    const scope = await access();
    if (scope.error) return scope.error;
    const workspace = new URL(request.url).searchParams.get('workspace');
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
    if (error?.code === 'P0001') return respond({ error: 'Daily workspace run limit reached.' }, 429);
    if (error) throw error;
    return respond({ run: data }, 201);
  } catch {
    return respond({ error: 'Could not start the workspace run.' }, 500);
  }
}

export async function PATCH(request: Request) {
  try {
    const scope = await access();
    if (scope.error) return scope.error;
    const payload = await request.json().catch(() => null) as { id?: unknown; action?: unknown } | null;
    if (!isProjectId(payload?.id) || (payload.action !== 'pause' && payload.action !== 'resume' && payload.action !== 'end' && payload.action !== 'advance')) {
      return respond({ error: 'Invalid workspace run action.' }, 400);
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
      ...(payload.action === 'end' ? { retry_at: null, last_error: null } : {}),
    }).eq('id', payload.id).eq('user_id', scope.user.id)
      .in('state', transition.from).select(RUN_COLUMNS).maybeSingle();
    if (error) throw error;
    if (!data) return respond({ error: 'No matching run can take that action.' }, 409);
    return respond({ run: data });
  } catch {
    return respond({ error: 'Could not update the workspace run.' }, 500);
  }
}
