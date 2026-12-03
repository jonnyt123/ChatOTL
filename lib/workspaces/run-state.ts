import type { ProjectFile } from '@/lib/workspaces/project-files';

export const RUN_COLUMNS = 'id,workspace_id,plan,state,attempts,max_steps,steps,last_error,created_at,parent_run_id,feedback';

export const WORKSPACE_MODELS = {
  pro: { model: 'deepseek-flash', effort: 'low', maxTokens: 5000 },
  unlimited: { model: 'deepseek-v4-pro', effort: 'high', maxTokens: 9000 },
} as const;

export type RunStep = {
  summary: string;
  artifact: string;
  nextStep: string;
  readyForReview: boolean;
  sources: { title: string; url: string }[];
  files?: ProjectFile[];
};

export type ProjectRun = {
  id: string;
  workspace_id: string;
  plan: keyof typeof WORKSPACE_MODELS;
  state: 'queued' | 'running' | 'paused' | 'review' | 'limit' | 'failed';
  attempts: number;
  max_steps: number;
  steps: RunStep[];
  last_error: string | null;
  created_at: string;
  parent_run_id: string | null;
  feedback: string;
};

export function canRunWorkspaceJobs(env: NodeJS.ProcessEnv) {
  return env.PROJECT_WORKSPACES_ENABLED === 'true' &&
    env.PROJECT_RUNNER_ENABLED === 'true' &&
    Boolean(env.DEEPSEEK_WORKSPACE_API_KEY?.trim() && env.SUPABASE_SERVICE_ROLE_KEY?.trim()) &&
    (env.CRON_SECRET?.length ?? 0) >= 16;
}

export function readRunStep(content: string) {
  const value = JSON.parse(content) as Record<string, unknown> | null;
  if (!value || Array.isArray(value) ||
      typeof value.summary !== 'string' || !value.summary.trim() || value.summary.length > 1000 ||
      typeof value.artifact !== 'string' || !value.artifact.trim() || value.artifact.length > 20_000 ||
      typeof value.nextStep !== 'string' || value.nextStep.length > 1000 ||
      typeof value.readyForReview !== 'boolean' || (!value.readyForReview && !value.nextStep.trim())) {
    throw new Error('DeepSeek returned an invalid project step.');
  }
  return {
    step: { summary: value.summary, artifact: value.artifact, nextStep: value.nextStep, readyForReview: value.readyForReview },
    changedFiles: value.files,
    removedPaths: value.removeFiles,
  };
}

export function nextRunState(run: Pick<ProjectRun, 'attempts' | 'max_steps'>, step: Pick<RunStep, 'readyForReview'>): ProjectRun['state'] {
  if (step.readyForReview) return 'review';
  return run.attempts >= run.max_steps ? 'limit' : 'queued';
}
