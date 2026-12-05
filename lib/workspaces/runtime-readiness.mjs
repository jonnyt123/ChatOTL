import { getSupabaseAdminKey } from '../supabase/admin-key.mjs';

// Return booleans only. Never include credential values, prefixes or lengths.
export function getWorkspaceRuntimeReadiness(env) {
  const workspaceFlag = env.PROJECT_WORKSPACES_ENABLED === 'true';
  const runnerFlag = env.PROJECT_RUNNER_ENABLED === 'true';
  const workflowFlag = env.PROJECT_WORKFLOW_ENABLED === 'true';
  const adminConfigured = Boolean(getSupabaseAdminKey(env));
  const providerConfigured = Boolean(env.DEEPSEEK_WORKSPACE_API_KEY?.trim());
  const workspaces = workspaceFlag && adminConfigured;
  const collaborativeRuns = workspaces && runnerFlag && providerConfigured;
  return {
    workspaceFlag, runnerFlag, workflowFlag, adminConfigured, providerConfigured,
    workspaces, collaborativeRuns, backgroundRuns: collaborativeRuns && workflowFlag,
  };
}
