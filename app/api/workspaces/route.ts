import { NextResponse } from 'next/server';
import { getPluginAvailability } from '@/lib/chat/plugin-availability';
import { createAdminClient } from '@/lib/supabase/admin';
import { createClient } from '@/lib/supabase/server';
import { checkRequiredProjectFiles, MAX_PROJECT_FILES, readRequiredProjectFiles } from '@/lib/workspaces/project-files';
import { canUsePaidWorkspace, isProjectId, PROJECT_COLUMNS, workspaceDraft } from '@/lib/workspaces/project';
import { canRunWorkspaceJobs, canScheduleWorkspaceWorkflow, CLOSED_WORKSPACE_RUN_STATES, type RunStep } from '@/lib/workspaces/run-state';
import { startWorkspaceWorkflow } from '@/lib/workspaces/start-background-workflow';

export const dynamic = 'force-dynamic';

function respond(body: unknown, status = 200) {
  return NextResponse.json(body, { status, headers: { 'Cache-Control': 'private, no-store' } });
}

async function authorize() {
  const availability = getPluginAvailability();
  if (!availability.workspaces) return { error: respond({ error: 'Workspaces are unavailable.' }, 404) } as const;

  const supabase = await createClient();
  const { data: { user }, error } = await supabase.auth.getUser();
  if (error || !user) return { error: respond({ error: 'Sign in to open your workspaces.' }, 401) } as const;
  return { supabase, user, availability } as const;
}

async function paidAccess(supabase: Awaited<ReturnType<typeof createClient>>, userId: string) {
  const { data, error } = await supabase.from('subscriptions').select('plan,status').eq('user_id', userId).maybeSingle();
  if (error) throw error;
  return canUsePaidWorkspace(data);
}

export async function GET(request: Request) {
  try {
    const access = await authorize();
    if (access.error) return access.error;
    const { supabase, user, availability } = access;
    const params = new URL(request.url).searchParams;
    const conversation = params.get('conversation');
    const project = params.get('project');
    const owned = () => supabase.from('project_workspaces').select(PROJECT_COLUMNS).eq('user_id', user.id);

    if (conversation !== null) {
      if (!isProjectId(conversation)) return respond({ error: 'Invalid project chat.' }, 400);
      const { data, error } = await owned().eq('conversation_id', conversation).maybeSingle();
      if (error) throw error;
      return respond({ workspace: data, webSearchAvailable: availability.webSearch });
    }
    if (project !== null && !isProjectId(project)) return respond({ error: 'Invalid project.' }, 400);
    const [list, canCreate, requested] = await Promise.all([
      owned().order('updated_at', { ascending: false }).limit(50),
      paidAccess(supabase, user.id),
      project ? owned().eq('id', project).maybeSingle() : null,
    ]);
    if (list.error || requested?.error) throw list.error ?? requested?.error;
    const workspaces = list.data ?? [];
    if (requested?.data && !workspaces.some(({ id }) => id === project)) workspaces.push(requested.data);
    return respond({ workspaces, canCreate, twoAiAvailable: canRunWorkspaceJobs(process.env), webSearchAvailable: availability.webSearch });
  } catch {
    return respond({ error: 'Could not load your workspaces.' }, 500);
  }
}

async function approveDraft(
  supabase: Awaited<ReturnType<typeof createClient>>,
  userId: string,
  payload: { id?: unknown; runId?: unknown; step?: unknown },
) {
  const { id, runId, step } = payload;
  if (!isProjectId(id) || !isProjectId(runId) || typeof step !== 'number' || !Number.isSafeInteger(step) || step < 1) {
    return respond({ error: 'Choose a saved workspace draft.' }, 400);
  }
  if (!await paidAccess(supabase, userId)) return respond({ error: 'A Pro or Unlimited plan is required to approve drafts.' }, 403);

  const [project, run] = await Promise.all([
    supabase.from('project_workspaces').select('updated_at,required_files').eq('id', id).eq('user_id', userId).maybeSingle(),
    supabase.from('project_workspace_runs').select('steps').eq('id', runId).eq('workspace_id', id).eq('user_id', userId)
      .in('state', CLOSED_WORKSPACE_RUN_STATES).maybeSingle(),
  ]);
  if (project.error || run.error) throw project.error ?? run.error;
  const draft = (run.data?.steps as RunStep[] | undefined)?.[step - 1];
  if (!project.data || !draft) return respond({ error: 'Saved workspace draft not found.' }, 404);

  const unmet = checkRequiredProjectFiles(project.data.required_files, draft.files ?? [])
    .find(({ status }) => status !== 'present');
  if (unmet) return respond({ error: `Required file ${unmet.path} is ${unmet.status}.` }, 409);

  const updated = await createAdminClient().from('project_workspaces')
    .update({ approved_run_id: runId, approved_step: step, status: 'complete', updated_at: new Date().toISOString() })
    .eq('id', id).eq('user_id', userId).eq('updated_at', project.data.updated_at)
    .select(PROJECT_COLUMNS).maybeSingle();
  if (updated.error) throw updated.error;
  if (!updated.data) return respond({ error: 'The workspace changed while you were reviewing it. Reload and try again.' }, 409);
  return respond({ workspace: updated.data });
}

async function launchFromChat(userId: string, payload: { launchId?: unknown; goal?: unknown }) {
  if (!canRunWorkspaceJobs(process.env)) return respond({ error: 'Two-AI runs are unavailable.' }, 503);
  const goal = typeof payload.goal === 'string' ? payload.goal.trim() : '';
  if (!isProjectId(payload.launchId) || !goal || goal.length > 4000) {
    return respond({ error: 'Enter a project brief of up to 4,000 characters.' }, 400);
  }
  const oneLine = goal.replace(/\s+/g, ' ');
  const admin = createAdminClient();
  const { data, error } = await admin.rpc('launch_collaborative_workspace', {
    p_user_id: userId,
    p_launch_id: payload.launchId,
    p_title: oneLine.length > 52 ? oneLine.slice(0, 49) + '…' : oneLine,
    p_goal: goal,
    p_criteria: 'Complete the project described in the prompt. Use reasonable assumptions, save a usable deliverable, and review it against the prompt and the agreed plan. List checks the user still needs to make.',
  }).select(PROJECT_COLUMNS).single();
  if (error?.code === '42501') {
    return respond({ error: 'Two-AI runs are available with Pro and Unlimited.', upgradeRequired: true }, 402);
  }
  if (error?.code === 'P0001') return respond({ code: 'WORKSPACE_DAILY_LIMIT', error: 'Workspace run limit reached for the rolling 24-hour period. Retry an eligible failed run without starting a new one.' }, 429);
  if (error?.code === '22023') return respond({ error: 'This launch already has a different brief.' }, 409);
  if (error || !data) throw error ?? new Error('The run was not queued.');
  if (canScheduleWorkspaceWorkflow(process.env)) {
    const { data: run } = await admin.from('project_workspace_runs').select('id')
      .eq('workspace_id', data.id).eq('user_id', userId).in('state', ['queued', 'running']).maybeSingle();
    if (run) await startWorkspaceWorkflow(run.id, userId).catch(() => null);
  }
  return respond({ workspace: data }, 201);
}

async function save(request: Request, create: boolean) {
  try {
    const access = await authorize();
    if (access.error) return access.error;
    const { supabase, user, availability } = access;
    const payload: unknown = await request.json().catch(() => null);
    const action = (payload as { action?: unknown } | null)?.action;
    if (create && action === 'build_with_team') {
      return await launchFromChat(user.id, payload as Parameters<typeof launchFromChat>[1]);
    }
    if (!create && action === 'approve') return await approveDraft(supabase, user.id, payload as Parameters<typeof approveDraft>[2]);
    const draft = workspaceDraft(payload);
    const id = (payload as { id?: unknown } | null)?.id;
    if (!draft || (!create && !isProjectId(id))) {
      return respond({ error: 'Enter a title, goal, and completion criteria within the field limits.' }, 400);
    }
    if (!await paidAccess(supabase, user.id)) return respond({ error: 'A Pro or Unlimited plan is required to edit workspaces.' }, 403);
    const {
      required_files: rawRequiredFiles, run_web_search_default: runSearch, run_files_default: runFiles,
    } = payload as { required_files?: unknown; run_web_search_default?: unknown; run_files_default?: unknown };
    if ((runSearch !== undefined && typeof runSearch !== 'boolean') ||
        (runFiles !== undefined && typeof runFiles !== 'boolean')) {
      return respond({ error: 'Invalid workspace plugin preferences.' }, 400);
    }
    let requiredFiles: string[] | undefined;
    if (rawRequiredFiles !== undefined) {
      try {
        requiredFiles = readRequiredProjectFiles(rawRequiredFiles);
      } catch {
        return respond({ error: `Use up to ${MAX_PROJECT_FILES} unique relative file paths, such as README.md or src/index.ts.` }, 400);
      }
    }

    // An already-saved preference can survive a temporary provider outage.
    if (draft.web_search_enabled && !availability.webSearch) {
      const { data, error } = create ? { data: null, error: null } : await supabase.from('project_workspaces')
        .select('web_search_enabled').eq('id', id as string).eq('user_id', user.id).maybeSingle();
      if (error) throw error;
      if (!data?.web_search_enabled) return respond({ error: 'Web Search is currently unavailable.' }, 503);
    }

    const admin = createAdminClient();
    if (create) {
      const { data, error } = await admin.rpc('create_project_workspace_with_run_defaults', {
        p_user_id: user.id,
        p_title: draft.title,
        p_goal: draft.goal,
        p_completion_criteria: draft.completion_criteria,
        p_web_search_enabled: draft.web_search_enabled,
        p_required_files: requiredFiles ?? [],
        p_run_web_search_default: draft.web_search_enabled && runSearch === true,
        p_run_files_default: runFiles === true,
      }).single();
      if (error?.code === '42501') return respond({ error: 'A paid plan is required to create a workspace.' }, 403);
      if (error) throw error;
      return respond({ workspace: data }, 201);
    }

    const { data, error } = await admin.from('project_workspaces')
      .update({
        ...draft,
        ...(requiredFiles ? { required_files: requiredFiles } : {}),
        ...(!draft.web_search_enabled ? { run_web_search_default: false } :
          runSearch === undefined ? {} : { run_web_search_default: runSearch }),
        ...(runFiles === undefined ? {} : { run_files_default: runFiles }),
        updated_at: new Date().toISOString(),
      }).eq('id', id as string).eq('user_id', user.id)
      .select(PROJECT_COLUMNS).maybeSingle();
    if (error) throw error;
    if (!data) return respond({ error: 'Workspace not found.' }, 404);
    return respond({ workspace: data });
  } catch {
    return respond({ error: 'Could not save this workspace.' }, 500);
  }
}

export function POST(request: Request) { return save(request, true); }
export function PATCH(request: Request) { return save(request, false); }
