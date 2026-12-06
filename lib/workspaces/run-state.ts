import type { IdeaDirection } from '@/lib/chat/idea-directions';
import type { ProjectFile, RequiredFileCheck } from '@/lib/workspaces/project-files';
import { getWorkspaceRuntimeReadiness } from './runtime-readiness.mjs';

export const RUN_COLUMNS = 'id,workspace_id,plan,state,attempts,max_steps,steps,last_error,created_at,parent_run_id,parent_step,feedback,retry_at,lease_until,workflow_run_id,planning,collaborative:brief->collaborative';

export const CLOSED_WORKSPACE_RUN_STATES = ['review', 'limit', 'failed', 'ended'] as const;

export const WORKSPACE_MODELS = {
  pro: { model: 'deepseek-flash', effort: 'low', maxTokens: 5000 },
  unlimited: { model: 'deepseek-v4-pro', effort: 'high', maxTokens: 9000 },
} as const;

export type AgentReview =
  | { status: 'pending' }
  | { status: 'ready' | 'changes_requested' | 'blocked'; summary: string; changes: string[] };

export type CompletedAgentReview = Exclude<AgentReview, { status: 'pending' }>;

export type RunStep = {
  summary: string;
  artifact: string;
  nextStep: string;
  readyForReview: boolean;
  sources: { title: string; url: string }[];
  files?: ProjectFile[];
  requiredFileChecks?: RequiredFileCheck[];
  fileSources?: string[];
  directions?: IdeaDirection[];
  agentReview?: AgentReview;
  manualRevision?: true;
};

export const TEAM_PLANNING_PHASES = ['interpret', 'suggest', 'propose', 'agree'] as const;
export type TeamPlanningPhase = typeof TEAM_PLANNING_PHASES[number];
export type TeamPlanningNote = {
  phase: TeamPlanningPhase;
  status: 'ready' | 'blocked';
  summary: string;
  points: string[];
  checks: string[];
};

export const TEAM_PLANNING_LABELS: Record<TeamPlanningPhase, { note: string; activity: string }> = {
  interpret: { note: 'Builder’s interpretation', activity: 'Builder is interpreting the idea' },
  suggest: { note: 'Reviewer’s suggestion', activity: 'Reviewer is suggesting an approach' },
  propose: { note: 'Builder’s proposed plan', activity: 'Builder is proposing a plan' },
  agree: { note: 'Agreed plan', activity: 'Reviewer is finalizing the plan' },
};

export function nextTeamPlanningPhase(last: TeamPlanningPhase | null | undefined, hasDraft: boolean) {
  if (hasDraft) return null;
  return TEAM_PLANNING_PHASES[last ? TEAM_PLANNING_PHASES.indexOf(last) + 1 : 0] ?? null;
}

export function readTeamPlanningNote(content: string, phase: TeamPlanningPhase): TeamPlanningNote {
  const result = JSON.parse(content) as Record<string, unknown> | null;
  const validList = (value: unknown): value is string[] =>
    Array.isArray(value) && value.length <= 5 &&
    value.every((item) => typeof item === 'string' && Boolean(item.trim()) && item.length <= 400);

  if (!result || (result.status !== 'ready' && result.status !== 'blocked') ||
      typeof result.summary !== 'string' || !result.summary.trim() || result.summary.length > 1000 ||
      !validList(result.points) || !validList(result.checks) ||
      (result.status === 'blocked' && (result.points.length || result.checks.length)) ||
      (result.status === 'ready' && (!result.points.length || (phase === 'agree' && !result.checks.length)))) {
    throw new Error('DeepSeek returned an invalid project planning note.');
  }
  return {
    phase,
    status: result.status,
    summary: result.summary.trim(),
    points: result.points.map((point) => point.trim()),
    checks: result.checks.map((check) => check.trim()),
  };
}

export type ProjectRun = {
  id: string;
  workspace_id: string;
  plan: keyof typeof WORKSPACE_MODELS;
  state: 'queued' | 'running' | 'paused' | 'review' | 'limit' | 'failed' | 'ended';
  attempts: number;
  max_steps: number;
  steps: RunStep[];
  last_error: string | null;
  created_at: string;
  parent_run_id: string | null;
  parent_step: number | null;
  feedback: string;
  collaborative?: boolean | null;
  workflow_run_id?: string | null;
  planning?: TeamPlanningNote[] | null;
  retry_at: string | null;
  lease_until: string | null;
};

export type TwoAiProjectProgress = Pick<ProjectRun, 'state' | 'retry_at'> & {
  workspaceId: string;
  title: string;
  reviewPending: boolean;
  planningPhase?: TeamPlanningPhase;
};

export const WORKSPACE_RUN_LABELS: Record<ProjectRun['state'], string> = {
  queued: 'Waiting for the runner',
  running: 'Working',
  paused: 'Paused',
  review: 'Ready for your review',
  limit: 'Step budget reached',
  failed: 'Stopped after an error',
  ended: 'Ended',
};

export function workspaceRunActive(state: ProjectRun['state'] | undefined) {
  return state === 'queued' || state === 'running';
}

export function workspaceRunLabel(run: Pick<ProjectRun, 'state' | 'retry_at'>) {
  return run.state === 'queued' && run.retry_at ? 'Waiting to retry' : WORKSPACE_RUN_LABELS[run.state];
}

export function workspaceRunTurn(state: ProjectRun['state'], reviewPending: boolean, phase?: TeamPlanningPhase | null) {
  if (!workspaceRunActive(state)) return null;
  return phase ? TEAM_PLANNING_LABELS[phase].activity : reviewPending ? 'Reviewer turn' : 'Builder turn';
}

export function canRunWorkspaceJobs(env: NodeJS.ProcessEnv) {
  return getWorkspaceRuntimeReadiness(env).collaborativeRuns;
}

export function canScheduleWorkspaceWorkflow(env: NodeJS.ProcessEnv) {
  return getWorkspaceRuntimeReadiness(env).backgroundRuns;
}

export function nextWorkspaceTurnAt(
  run: Pick<ProjectRun, 'state' | 'retry_at' | 'lease_until'> | null,
  now: number,
) {
  if (!run || !workspaceRunActive(run.state)) return null;
  const value = run.state === 'running' ? run.lease_until : run.retry_at;
  const due = value ? Date.parse(value) : now;
  return Number.isFinite(due) ? Math.max(now, due) : now;
}

export function canRequestRunStep(run: Pick<ProjectRun, 'state' | 'attempts' | 'max_steps' | 'retry_at' | 'lease_until'> | undefined, now = Date.now()) {
  if (!run) return false;
  if (run.state === 'queued') return run.attempts >= run.max_steps || !run.retry_at || Date.parse(run.retry_at) <= now;
  return run.state === 'running' && !!run.lease_until && Date.parse(run.lease_until) <= now;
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
    ...(value.directions === undefined ? {} : { directions: value.directions }),
  };
}

export function readAgentReview(content: string): CompletedAgentReview {
  const result = JSON.parse(content) as Record<string, unknown> | null;
  if (!result || (result.status !== 'ready' && result.status !== 'changes_requested' && result.status !== 'blocked') ||
      typeof result.summary !== 'string' || !result.summary.trim() || result.summary.length > 1000 ||
      !Array.isArray(result.changes) || result.changes.length > 5 ||
      !result.changes.every((change): change is string => typeof change === 'string' && Boolean(change.trim()) && change.length <= 500) ||
      (result.status === 'changes_requested' ? result.changes.length === 0 : result.changes.length !== 0)) {
    throw new Error('DeepSeek returned an invalid draft review.');
  }
  return { status: result.status, summary: result.summary.trim(), changes: result.changes.map((change) => change.trim()) };
}

export function nextRunState(run: Pick<ProjectRun, 'attempts' | 'max_steps'>, step: Pick<RunStep, 'readyForReview'>): ProjectRun['state'] {
  if (step.readyForReview) return 'review';
  return run.attempts >= run.max_steps ? 'limit' : 'queued';
}

export const LEGACY_WORKSPACE_FAILURE = 'The provider could not complete this step. Saved progress is still available.';

export const WORKSPACE_SEARCH_FAILURES = {
  unavailable: 'Web Search is unavailable. Retry this run when search is available, or continue without Web Search.',
  quota: 'Web Search has reached its usage limit. Retry this run later, or continue without Web Search.',
  request: 'Web Search could not complete the request. Retry this run, or continue without Web Search.',
} as const;
export class WorkspaceSearchError extends Error {
  constructor(kind: keyof typeof WORKSPACE_SEARCH_FAILURES) { super(WORKSPACE_SEARCH_FAILURES[kind]); }
}

export function isWorkspaceSearchFailure(message: string | null | undefined): boolean {
  return Object.values(WORKSPACE_SEARCH_FAILURES).some(value => value === message);
}

export class WorkspaceProviderError extends Error {
  readonly kind: 'http' | 'declined' | 'finish';
  readonly status?: number;
  constructor(kind: WorkspaceProviderError['kind'], status?: number) {
    super(kind === 'http' ? 'DeepSeek rejected the workspace request.' : kind === 'declined' ? 'The provider declined this workspace turn.' : 'DeepSeek did not finish the workspace turn.');
    this.kind = kind;
    this.status = status;
  }
}

// Legacy failures had no classification. An explicit owner retry may reuse
// only their existing budget; known policy refusals/blocked plans are never reopened.
export function canRetryFailedWorkspaceRun(run: Pick<ProjectRun, 'state' | 'attempts' | 'max_steps' | 'last_error' | 'planning' | 'steps'> | undefined) {
  return !!run && run.state === 'failed' && run.attempts < run.max_steps &&
    (run.last_error === LEGACY_WORKSPACE_FAILURE || isWorkspaceSearchFailure(run.last_error)) &&
    !run.planning?.some(note => note.status === 'blocked') &&
    run.steps.at(-1)?.agentReview?.status !== 'blocked';
}

const WORKSPACE_RETRY_REASONS = {
  truncated: { message: 'DeepSeek reached the response limit before finishing. Saved progress is still available.', code: 'WORKSPACE_PROVIDER_TRUNCATED' },
  empty: { message: 'DeepSeek returned an empty response. Saved progress is still available.', code: 'WORKSPACE_PROVIDER_EMPTY' },
  invalid: { message: 'DeepSeek returned an invalid response structure. Saved progress is still available.', code: 'WORKSPACE_PROVIDER_INVALID_RESPONSE' },
  files: { message: 'The generated file changes failed archive validation. Saved progress is still available.', code: 'WORKSPACE_PROVIDER_INVALID_FILES' },
  interrupted: { message: 'DeepSeek interrupted the workspace turn. Saved progress is still available.', code: 'WORKSPACE_PROVIDER_INTERRUPTED' },
  timeout: { message: 'The DeepSeek workspace request timed out. Saved progress is still available.', code: 'WORKSPACE_PROVIDER_TIMEOUT' },
  network: { message: 'The DeepSeek workspace connection failed. Saved progress is still available.', code: 'WORKSPACE_PROVIDER_NETWORK' },
} as const;
type WorkspaceRetryReason = keyof typeof WORKSPACE_RETRY_REASONS | 'temporary' | 'http';

function workspaceRetryMessage(error: unknown): string | null {
  if (error instanceof DOMException && error.name === 'TimeoutError') return WORKSPACE_RETRY_REASONS.timeout.message;
  if (!(error instanceof RetryableWorkspaceError)) return null;
  if (error.reason === 'temporary') return null;
  if (error.reason === 'http') {
    return typeof error.status === 'number' && Number.isInteger(error.status) && error.status >= 400 && error.status <= 599
      ? 'DeepSeek temporarily rejected the workspace request (HTTP ' + error.status + '). Saved progress is still available.'
      : null;
  }
  return WORKSPACE_RETRY_REASONS[error.reason].message;
}

/** Only allowlisted persisted reasons, never raw upstream output, enter the next prompt. */
export function workspaceRetryGuidance(message: string | null | undefined): string[] {
  if (message === WORKSPACE_RETRY_REASONS.truncated.message) {
    return ['The previous response exceeded its output budget. Return a much shorter valid JSON object. For a Builder turn, complete one small file at a time and defer additional files.'];
  }
  if (message === WORKSPACE_RETRY_REASONS.invalid.message || message === WORKSPACE_RETRY_REASONS.empty.message) {
    return ['The previous response was incomplete or invalid. Return only the specified non-empty JSON object; verify all required fields and value types.'];
  }
  if (message === WORKSPACE_RETRY_REASONS.files.message) {
    return ['The previous file changes failed validation. Use one small complete text file, a valid relative path and the archive capacity. Avoid case collisions, file/directory conflicts and simultaneous removal and replacement of the same path.'];
  }
  return [];
}

export function workspaceFailureDiagnostic(message: string | null | undefined): {
  code: 'WORKSPACE_FAILED' | 'WORKSPACE_PROVIDER_HTTP' | 'WORKSPACE_PROVIDER_DECLINED' | 'WORKSPACE_PROVIDER_FINISH' | 'WORKSPACE_SEARCH_UNAVAILABLE' | 'WORKSPACE_SEARCH_QUOTA' | 'WORKSPACE_SEARCH_FAILED' | 'WORKSPACE_PROVIDER_TRANSIENT_HTTP' | 'WORKSPACE_PROVIDER_RATE_LIMIT' | typeof WORKSPACE_RETRY_REASONS[keyof typeof WORKSPACE_RETRY_REASONS]['code'];
  status?: number;
} {
  for (const reason of Object.values(WORKSPACE_RETRY_REASONS)) {
    if (message === reason.message) return { code: reason.code };
  }
  const transient = message?.match(/^DeepSeek temporarily rejected the workspace request \(HTTP ([45][0-9]{2})\)\./);
  if (transient) return { code: transient[1] === '429' ? 'WORKSPACE_PROVIDER_RATE_LIMIT' : 'WORKSPACE_PROVIDER_TRANSIENT_HTTP', status: Number(transient[1]) };
  if (message === WORKSPACE_SEARCH_FAILURES.unavailable) return { code: 'WORKSPACE_SEARCH_UNAVAILABLE' };
  if (message === WORKSPACE_SEARCH_FAILURES.quota) return { code: 'WORKSPACE_SEARCH_QUOTA' };
  if (message === WORKSPACE_SEARCH_FAILURES.request) return { code: 'WORKSPACE_SEARCH_FAILED' };
  const match = message?.match(/^DeepSeek rejected the workspace request \(HTTP ([45][0-9]{2})\)\./);
  if (match) return { code: 'WORKSPACE_PROVIDER_HTTP', status: Number(match[1]) };
  if (message === 'The provider declined this workspace turn.') return { code: 'WORKSPACE_PROVIDER_DECLINED' };
  if (message === 'DeepSeek did not finish the workspace turn.') return { code: 'WORKSPACE_PROVIDER_FINISH' };
  return { code: 'WORKSPACE_FAILED' };
}

export class RetryableWorkspaceError extends Error {
  readonly retryAfterMs: number;
  readonly reason: WorkspaceRetryReason;
  readonly status?: number;

  constructor(retryAfterMs = 0, reason: WorkspaceRetryReason = 'temporary', status?: number) {
    super('The workspace provider is temporarily unavailable.');
    this.retryAfterMs = retryAfterMs;
    this.reason = reason;
    this.status = status;
  }
}

// A filtered/refused response is terminal. Only transient provider output
// failures may use the existing bounded attempt budget and backoff.
export function readWorkspaceCompletionContent(data: unknown): string {
  if (!data || typeof data !== 'object') throw new RetryableWorkspaceError(0, 'invalid');
  const choices = (data as { choices?: unknown }).choices;
  if (!Array.isArray(choices) || !choices[0] || typeof choices[0] !== 'object') {
    throw new RetryableWorkspaceError(0, 'invalid');
  }
  const choice = choices[0] as { finish_reason?: unknown; message?: { content?: unknown; refusal?: unknown } };
  if (choice.finish_reason === 'content_filter' || choice.message?.refusal) {
    throw new WorkspaceProviderError('declined');
  }
  if (choice.finish_reason === 'length') throw new RetryableWorkspaceError(0, 'truncated');
  if (choice.finish_reason === 'insufficient_system_resource' || choice.finish_reason === 'aborted') throw new RetryableWorkspaceError(0, 'interrupted');
  if (choice.finish_reason === 'stop' && (typeof choice.message?.content !== 'string' || !choice.message.content.trim())) {
    throw new RetryableWorkspaceError(0, 'empty');
  }
  if (choice.finish_reason !== 'stop' || typeof choice.message?.content !== 'string') {
    throw new WorkspaceProviderError('finish');
  }
  return choice.message.content;
}

export function requestedRetryDelay(value: string | null, now = Date.now()) {
  if (!value?.trim()) return 0;
  const seconds = /^\d+$/.test(value.trim()) ? Number(value) * 1000 : Date.parse(value) - now;
  return Number.isFinite(seconds) ? Math.min(Math.max(0, seconds), 24 * 60 * 60 * 1000) : 0;
}

export function runFailureUpdate(
  run: Pick<ProjectRun, 'attempts' | 'max_steps'> & Partial<Pick<ProjectRun, 'planning' | 'steps'>>,
  error: unknown,
  now = Date.now(),
): Pick<ProjectRun, 'state' | 'last_error' | 'retry_at'> {
  if (error instanceof RetryableWorkspaceError || (error instanceof DOMException && error.name === 'TimeoutError')) {
    const retryMessage = workspaceRetryMessage(error);
    if (run.attempts >= run.max_steps) {
      return { state: 'limit', last_error: retryMessage ?? 'The provider did not recover within the attempt budget. Saved progress is still available.', retry_at: null };
    }
    const drafts = run.steps ?? [];
    const completedReviews = drafts.filter(({ agentReview }) => agentReview && agentReview.status !== 'pending').length;
    const savedTurns = (run.planning?.length ?? 0) + drafts.length + completedReviews;
    const failedAttempts = Math.max(1, run.attempts - savedTurns);
    const backoff = Math.min(15 * 60_000, 60_000 * 2 ** (failedAttempts - 1));
    const providerDelay = error instanceof RetryableWorkspaceError ? error.retryAfterMs : 0;
    return {
      state: 'queued',
      last_error: retryMessage,
      retry_at: new Date(now + Math.max(backoff, providerDelay)).toISOString(),
    };
  }
  const message = error instanceof WorkspaceSearchError ? error.message : error instanceof WorkspaceProviderError
    ? error.kind === 'http' && typeof error.status === 'number' && Number.isInteger(error.status) && error.status >= 400 && error.status <= 599
      ? 'DeepSeek rejected the workspace request (HTTP ' + error.status + '). Saved progress is still available.'
      : error.message
    : LEGACY_WORKSPACE_FAILURE;
  return { state: 'failed', last_error: message, retry_at: null };
}
