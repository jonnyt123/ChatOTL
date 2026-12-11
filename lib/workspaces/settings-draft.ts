import type { ProjectWorkspace } from './project';

export type WorkspaceSettingsDraft = Pick<ProjectWorkspace,
  'title' | 'goal' | 'completion_criteria' | 'status' | 'web_search_enabled' | 'run_web_search_default' | 'run_files_default'
> & { requiredFiles: string };

export function workspaceDraftChanged(draft: WorkspaceSettingsDraft, saved: WorkspaceSettingsDraft): boolean {
  return draft.title !== saved.title || draft.goal !== saved.goal ||
    draft.completion_criteria !== saved.completion_criteria || draft.requiredFiles !== saved.requiredFiles ||
    draft.status !== saved.status || draft.web_search_enabled !== saved.web_search_enabled ||
    draft.run_web_search_default !== saved.run_web_search_default || draft.run_files_default !== saved.run_files_default;
}
