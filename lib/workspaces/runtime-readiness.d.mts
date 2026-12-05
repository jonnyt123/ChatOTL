export type WorkspaceRuntimeReadiness = {
  workspaceFlag: boolean;
  runnerFlag: boolean;
  workflowFlag: boolean;
  adminConfigured: boolean;
  providerConfigured: boolean;
  workspaces: boolean;
  collaborativeRuns: boolean;
  backgroundRuns: boolean;
};

export function getWorkspaceRuntimeReadiness(env: NodeJS.ProcessEnv): WorkspaceRuntimeReadiness;
