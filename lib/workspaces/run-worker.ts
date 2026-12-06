import { getWebSearchConfig, searchWeb, webSearchContext, WebSearchQuotaError } from '@/lib/chat/web-sources';
import type { createAdminClient } from '@/lib/supabase/admin';
import { runDeepSeekProjectReview, runDeepSeekProjectStep, runDeepSeekTeamPlanning, type ProjectBrief } from '@/lib/workspaces/deepseek-runner';
import { nextRunState, nextTeamPlanningPhase, runFailureUpdate, workspaceFailureDiagnostic, WorkspaceSearchError, TEAM_PLANNING_PHASES, type ProjectRun, type RunStep } from '@/lib/workspaces/run-state';

type ClaimedRun = ProjectRun & { brief: ProjectBrief; use_web_search: boolean; lease_id: string; checkpoint: RunStep | null; source_document_ids?: string[] };

type StepOutcome = 'unavailable' | 'superseded' | 'saved';

// Leave time for the database write before the two-minute claim expires.
export const BACKGROUND_TURN_TIMEOUT_MS = 90_000;

export async function runWorkspaceStep(
  admin: ReturnType<typeof createAdminClient>,
  key: string,
  target?: { id: string; userId: string },
  turnTimeoutMs = 42_000,
): Promise<StepOutcome> {
  const claim = target
    ? admin.rpc('claim_project_workspace_run_scoped', { p_run_id: target.id, p_user_id: target.userId })
    : admin.rpc('claim_project_workspace_run');
  const { data, error } = await claim.maybeSingle();
  if (error) throw new Error('Could not claim a workspace run.');
  if (!data) return 'unavailable';

  const run = data as ClaimedRun;
  const signal = AbortSignal.timeout(turnTimeoutMs);
  let update: Record<string, unknown>;
  try {
    const collaborative = run.brief.collaborative === true;
    const planning = run.planning ?? [];
    const phase = collaborative ? nextTeamPlanningPhase(planning.at(-1)?.phase, run.steps.length > 0) : null;
    if (phase) {
      const note = await runDeepSeekTeamPlanning({ ...run, phase, planning }, key, signal);
      const blocked = note.status === 'blocked';
      const buildBudget = run.plan === 'unlimited' ? 10 : 6;
      update = {
        planning: [...planning, note],
        max_steps: Math.max(run.max_steps, buildBudget + TEAM_PLANNING_PHASES.length),
        state: blocked ? 'failed' : 'queued',
        last_error: blocked ? 'The team could not plan this project. See the planning conversation.' : null,
        retry_at: null,
      };
    } else {
      update = await developDraft(admin, key, run, collaborative, signal);
    }
  } catch (error) {
    const failure = runFailureUpdate(run, error);
    update = failure;
    console.warn('Workspace turn outcome', JSON.stringify({ state: failure.state, ...workspaceFailureDiagnostic(failure.last_error), attempts: run.attempts, maxSteps: run.max_steps }));
  }

  const { data: written, error: writeError } = await admin.from('project_workspace_runs')
    .update({ ...update, lease_id: null, lease_until: null, updated_at: new Date().toISOString() })
    .eq('id', run.id).eq('lease_id', run.lease_id).eq('state', 'running').select('id').maybeSingle();
  if (writeError) throw new Error('Could not save the workspace step.');
  return written ? 'saved' : 'superseded';
}

async function developDraft(
  admin: ReturnType<typeof createAdminClient>, key: string, run: ClaimedRun, collaborative: boolean, signal: AbortSignal,
) {
  const latest = run.steps.at(-1);
  const teamPlan = run.planning?.find(({ phase, status }) => phase === 'agree' && status === 'ready');
  let step: RunStep;
  let steps: RunStep[];
  if (collaborative && latest?.agentReview?.status === 'pending') {
    const review = await runDeepSeekProjectReview({ plan: run.plan, brief: run.brief, draft: latest, teamPlan, last_error: run.last_error }, key, signal);
    step = {
      ...latest,
      agentReview: review,
      readyForReview: review.status === 'ready',
      nextStep: review.changes[0] ?? '',
    };
    steps = [...run.steps.slice(0, -1), step];
  } else {
    const priorSources = run.steps.at(-1)?.sources ?? run.checkpoint?.sources ?? [];
    const shouldSearch = run.use_web_search && !run.steps.length;
    const searchConfig = shouldSearch ? getWebSearchConfig(process.env) : null;
    if (shouldSearch && !searchConfig) throw new WorkspaceSearchError('unavailable');
    const results = searchConfig ? await searchWeb(run.brief.goal, searchConfig, signal).catch((error: unknown) => {
      // A search failure must not masquerade as a DeepSeek failure, or silently
      // remove explicitly requested research. Preserve the run for owner recovery.
      throw new WorkspaceSearchError(error instanceof WebSearchQuotaError ? 'quota' : 'request');
    }) : [];
    const sources = results.length ? results.map(({ title, url }) => ({ title, url })) : priorSources.slice(0, 5);
    const reference = results.length ? webSearchContext(results) : undefined;
    const files = run.source_document_ids?.length
      ? await admin.rpc('load_project_workspace_file_excerpts', { p_run_id: run.id, p_lease_id: run.lease_id }).abortSignal(signal)
      : null;
    if (files?.error) throw files.error;
    const fileExcerpts = (files?.data ?? []) as { document_name: string; chunk_index: number; excerpt: string }[];
    const fileSources = [...new Set(fileExcerpts.map(({ document_name }) => document_name))];
    const draft = await runDeepSeekProjectStep({ ...run, reference, fileExcerpts, teamPlan }, key, signal);
    step = {
      ...draft,
      sources,
      ...(fileSources.length ? { fileSources } : {}),
      ...(collaborative ? { readyForReview: false, agentReview: { status: 'pending' } } : {}),
    };
    steps = [...run.steps, step];
  }
  const stoppedByReview = step.agentReview?.status === 'blocked';
  return {
    steps,
    state: stoppedByReview ? 'failed' : nextRunState(run, step),
    last_error: stoppedByReview ? 'The reviewer stopped this run. See the saved review for details.' : null,
    retry_at: null,
  };
}
