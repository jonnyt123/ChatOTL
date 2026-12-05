import { sleep } from 'workflow';
import { createAdminClient } from '@/lib/supabase/admin';
import { canScheduleWorkspaceWorkflow, nextWorkspaceTurnAt } from '@/lib/workspaces/run-state';
import { BACKGROUND_TURN_TIMEOUT_MS, runWorkspaceStep } from '@/lib/workspaces/run-worker';

type Target = { id: string; userId: string; dispatchAt: string };

export async function continueWorkspaceWorkflow(target: Target) {
  'use workflow';

  try {
    // An Unlimited run uses at most fourteen model turns. Extra wakes allow for retries and leases.
    for (let wake = 0; wake < 32; wake++) {
      const next = await takeWorkspaceTurn(target);
      if (next === null) return;
      await sleep(new Date(next));
    }
  } finally {
    await releaseWorkspaceWorkflow(target);
  }
}

async function releaseWorkspaceWorkflow(target: Target) {
  'use step';

  const { error } = await createAdminClient().from('project_workspace_runs')
    .update({ workflow_run_id: null, workflow_dispatch_at: null })
    .eq('id', target.id).eq('user_id', target.userId).eq('workflow_dispatch_at', target.dispatchAt)
    .in('state', ['queued', 'running']);
  if (error) throw new Error('Could not release the background workflow.');
}

async function takeWorkspaceTurn(target: Target): Promise<number | null> {
  'use step';

  const key = process.env.DEEPSEEK_WORKSPACE_API_KEY?.trim();
  if (!key || !canScheduleWorkspaceWorkflow(process.env)) return null;
  const admin = createAdminClient();
  const read = async () => {
    const { data, error } = await admin.from('project_workspace_runs')
      .select('state,retry_at,lease_until').eq('id', target.id).eq('user_id', target.userId)
      .eq('workflow_dispatch_at', target.dispatchAt).maybeSingle();
    if (error) throw new Error('Could not read the workspace workflow state.');
    return data;
  };

  const before = await read();
  const now = Date.now();
  const due = nextWorkspaceTurnAt(before, now);
  if (due === null || due > now) return due;
  await runWorkspaceStep(admin, key, target, BACKGROUND_TURN_TIMEOUT_MS);
  return nextWorkspaceTurnAt(await read(), Date.now() + 1000);
}
