import { start } from 'workflow/api';
import { createAdminClient } from '@/lib/supabase/admin';
import { continueWorkspaceWorkflow } from '@/lib/workspaces/background-workflow';
import { canScheduleWorkspaceWorkflow } from '@/lib/workspaces/run-state';

export async function startWorkspaceWorkflow(id: string, userId: string): Promise<string | null> {
  if (!canScheduleWorkspaceWorkflow(process.env)) return null;
  const admin = createAdminClient();
  const now = Date.now();
  const dispatchAt = new Date(now).toISOString();
  const expired = new Date(now - 90_000).toISOString();
  const reserve = () => admin.from('project_workspace_runs').update({ workflow_dispatch_at: dispatchAt })
    .eq('id', id).eq('user_id', userId).in('state', ['queued', 'running'])
    .filter('brief->>collaborative', 'eq', 'true').is('workflow_run_id', null);
  const unclaimed = await reserve().is('workflow_dispatch_at', null).select('id').maybeSingle();
  // Keep the timestamp filter on the UPDATE so it checks the old value.
  const { data: reserved, error } = unclaimed.data || unclaimed.error
    ? unclaimed
    : await reserve().lt('workflow_dispatch_at', expired).select('id').maybeSingle();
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
