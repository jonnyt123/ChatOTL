import { getRun, start } from 'workflow/api';
import { WorkflowRunNotFoundError } from 'workflow/errors';
import { createAdminClient } from '@/lib/supabase/admin';
import { continueWorkspaceWorkflow } from '@/lib/workspaces/background-workflow';
import { canScheduleWorkspaceWorkflow } from '@/lib/workspaces/run-state';

export async function startWorkspaceWorkflow(
  id: string, userId: string, previousWorkflowId?: string | null,
): Promise<string | null> {
  if (!canScheduleWorkspaceWorkflow(process.env)) return null;
  const status = previousWorkflowId ? await getRun(previousWorkflowId).status.catch((error: unknown) => {
    if (WorkflowRunNotFoundError.is(error)) return 'missing' as const;
    throw error;
  }) : null;
  if (status === 'pending' || status === 'running') return previousWorkflowId ?? null;
  const admin = createAdminClient();
  const now = Date.now();
  const dispatchAt = new Date(now).toISOString();
  const expired = new Date(now - 90_000).toISOString();
  const reserve = () => admin.from('project_workspace_runs')
    .update({ workflow_dispatch_at: dispatchAt, workflow_run_id: null })
    .eq('id', id).eq('user_id', userId).in('state', ['queued', 'running'])
    .filter('brief->>collaborative', 'eq', 'true');

  let reservation;
  if (previousWorkflowId) {
    // Replace the same receipt we checked. Give a newly accepted run time to appear in the backend.
    const previous = reserve().eq('workflow_run_id', previousWorkflowId);
    if (status === 'missing') previous.lt('workflow_dispatch_at', expired);
    reservation = await previous.select('id').maybeSingle();
  } else {
    const fresh = () => reserve().is('workflow_run_id', null);
    const unclaimed = await fresh().is('workflow_dispatch_at', null).select('id').maybeSingle();
    // Keep the timestamp filter on the UPDATE so it checks the old value.
    reservation = unclaimed.data || unclaimed.error
      ? unclaimed
      : await fresh().lt('workflow_dispatch_at', expired).select('id').maybeSingle();
  }
  const { data: reserved, error } = reservation;
  if (error) {
    console.error('Workspace workflow reservation failed.', error.code);
    throw new Error('Could not reserve a background workflow.');
  }
  if (!reserved) return null;

  let workflowId: string;
  try {
    const run = await start(continueWorkspaceWorkflow, [{ id, userId, dispatchAt }]);
    workflowId = run.runId;
  } catch (error) {
    console.error('Workspace workflow start failed.', error instanceof Error ? error.name : undefined);
    await admin.from('project_workspace_runs').update({ workflow_dispatch_at: null })
      .eq('id', id).eq('user_id', userId).eq('workflow_dispatch_at', dispatchAt);
    throw new Error('Could not start the background workflow.');
  }

  const { error: saveError } = await admin.from('project_workspace_runs').update({ workflow_run_id: workflowId })
    .eq('id', id).eq('user_id', userId).eq('workflow_dispatch_at', dispatchAt);
  if (saveError) {
    console.error('Workspace workflow confirmation failed.', saveError.code);
    throw new Error('Could not confirm the background workflow.');
  }
  return workflowId;
}
