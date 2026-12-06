export type ProjectWorkspace = {
  id: string;
  conversation_id: string;
  title: string;
  goal: string;
  completion_criteria: string;
  chat_launch_id?: string | null;
  required_files: string[];
  approved_run_id: string | null;
  approved_step: number | null;
  status: 'in_progress' | 'complete';
  web_search_enabled: boolean;
  run_web_search_default: boolean;
  run_files_default: boolean;
};

export const PROJECT_COLUMNS = 'id,conversation_id,title,goal,completion_criteria,required_files,status,web_search_enabled,run_web_search_default,run_files_default,approved_run_id,approved_step,chat_launch_id';

export function isProjectId(value: unknown): value is string {
  return typeof value === 'string' && /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(value);
}

export function workspaceDraft(value: unknown) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const body = value as Record<string, unknown>;
  const title = typeof body.title === 'string' ? body.title.trim() : '';
  const goal = typeof body.goal === 'string' ? body.goal.trim() : '';
  const criteria = typeof body.completion_criteria === 'string' ? body.completion_criteria.trim() : '';
  const status = body.status ?? 'in_progress';
  if (!title || title.length > 100 || !goal || goal.length > 4000 || !criteria || criteria.length > 4000 ||
      (status !== 'in_progress' && status !== 'complete') || typeof body.web_search_enabled !== 'boolean') return null;
  return { title, goal, completion_criteria: criteria, status, web_search_enabled: body.web_search_enabled } as const;
}

export function canUsePaidWorkspace(subscription: { plan: string; status: string } | null) {
  return (subscription?.plan === 'pro' || subscription?.plan === 'unlimited') &&
    (subscription.status === 'active' || subscription.status === 'trialing');
}
