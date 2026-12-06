import { isUpgradeRequired } from '@/lib/chat/error-policy';
import { emitDebugEvent } from '@/lib/debug/events';
import { isProjectId, type ProjectWorkspace } from '@/lib/workspaces/project';

export class WorkspaceLaunchError extends Error {
  constructor(message: string, public readonly upgradeRequired: boolean) {
    super(message);
  }
}

export async function launchTwoAiWorkspace(goal: string, launchId: string): Promise<ProjectWorkspace> {
  const response = await fetch('/api/workspaces', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action: 'build_with_team', launchId, goal }),
  });
  const result = await response.json().catch(() => null) as {
    workspace?: ProjectWorkspace;
    error?: string;
    upgradeRequired?: boolean;
    code?: string;
  } | null;
  const workspace = result?.workspace;
  if (!response.ok || !workspace || !isProjectId(workspace.id)) {
    if (response.status === 429 && result?.code === 'WORKSPACE_DAILY_LIMIT') emitDebugEvent('WORKSPACE_DAILY_LIMIT', { status: 429 });
    throw new WorkspaceLaunchError(result?.error || 'Could not start this project.', isUpgradeRequired(response.status, result));
  }
  return workspace;
}
