'use client';

import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import Link from 'next/link';
import { ArrowLeft, ArrowUpRight, ChevronDown, Download, Folder, Globe, Plus, Search, Settings2, X } from 'lucide-react';
import ProjectRunsPanel from './project-runs-panel';
import TwoAiLauncher from './two-ai-launcher';
import styles from './workspace-studio.module.css';
import type { ProjectWorkspace } from '@/lib/workspaces/project';
import { workspaceDraftChanged, type WorkspaceSettingsDraft } from '@/lib/workspaces/settings-draft';
import { filterConversationHistory } from '@/lib/chat/conversation-history';

const EMPTY: Draft = {
  title: '', goal: '', completion_criteria: '', requiredFiles: '', status: 'in_progress',
  web_search_enabled: false, run_web_search_default: false, run_files_default: false,
};
type Draft = WorkspaceSettingsDraft;

function toDraft(workspace: ProjectWorkspace): Draft {
  return {
    title: workspace.title,
    goal: workspace.goal,
    completion_criteria: workspace.completion_criteria,
    status: workspace.status,
    web_search_enabled: workspace.web_search_enabled,
    run_web_search_default: workspace.run_web_search_default,
    run_files_default: workspace.run_files_default,
    requiredFiles: workspace.required_files.join('\n'),
  };
}
type WorkspaceList = { workspaces: ProjectWorkspace[]; canCreate: boolean; twoAiAvailable: boolean; webSearchAvailable: boolean };

export default function WorkspacePanel() {
  const [data, setData] = useState<WorkspaceList | null>(null);
  const [loadAttempt, setLoadAttempt] = useState(0);
  const [selected, setSelected] = useState<string | null>(null);
  const [draft, setDraft] = useState<Draft>(EMPTY);
  const [error, setError] = useState('');
  const [status, setStatus] = useState('');
  const [saving, setSaving] = useState(false);
  const [manualSetup, setManualSetup] = useState(false);
  const [projectSearch, setProjectSearch] = useState('');
  const searchRef = useRef<HTMLInputElement>(null);
  const visibleProjects = useMemo(() => filterConversationHistory(data?.workspaces ?? [], projectSearch), [data, projectSearch]);
  const project = data?.workspaces.find(({ id }) => id === selected);
  const showProjectSettings = Boolean(project);
  const dirty = Boolean(data?.canCreate && workspaceDraftChanged(draft, project ? toDraft(project) : EMPTY));
  const approved = project?.approved_run_id && project.approved_step
    ? { runId: project.approved_run_id, step: project.approved_step } : null;
  const fieldClass = 'w-full rounded-lg border border-white/15 bg-black/20 px-3 py-2 text-sm text-white disabled:opacity-65';

  useEffect(() => {
    const controller = new AbortController();
    let disposed = false;
    const timeout = setTimeout(() => {
      if (!disposed) setError('Could not load your workspaces. Please try again.');
      controller.abort();
    }, 12000);
    async function load() {
      try {
        const requested = new URLSearchParams(window.location.search).get('project');
        const endpoint = requested ? '/api/workspaces?project=' + encodeURIComponent(requested) : '/api/workspaces';
        const response = await fetch(endpoint, { signal: controller.signal });
        if (controller.signal.aborted || disposed) return;
        if (response.status === 401) {
          window.location.assign('/auth?next=' + encodeURIComponent('/workspaces' + window.location.search));
          return;
        }
        if (!response.ok) throw new Error('Could not load your workspaces.');
        const result = await response.json() as WorkspaceList;
        if (controller.signal.aborted) return;
        setData(result);
        const selectedProject = requested ? result.workspaces.find(({ id }) => id === requested) : result.workspaces[0];
        if (selectedProject) {
          setSelected(selectedProject.id);
          setDraft(toDraft(selectedProject));
        } else if (requested) {
          setError('Could not find this project.');
        }
      } catch {
        if (!controller.signal.aborted && !disposed) setError('Could not load your workspaces. Please try again.');
      } finally {
        clearTimeout(timeout);
      }
    }
    void load();
    return () => {
      disposed = true;
      clearTimeout(timeout);
      controller.abort();
    };
  }, [loadAttempt]);

  // No browser storage of private workspace drafts. Only guard this mounted editor.
  useEffect(() => {
    if (!dirty && !saving) return;
    const preventLoss = (event: BeforeUnloadEvent) => {
      event.preventDefault();
      event.returnValue = '';
    };
    window.addEventListener('beforeunload', preventLoss);
    return () => window.removeEventListener('beforeunload', preventLoss);
  }, [dirty, saving]);

  function confirmLeave() {
    return !saving && (!dirty || window.confirm('Discard unsaved workspace settings?'));
  }

  function requestOpen(next?: ProjectWorkspace) {
    if (next && next.id === selected) return false;
    if (!confirmLeave()) return false;
    open(next);
    return true;
  }

  function open(next?: ProjectWorkspace) {
    const url = new URL(window.location.href);
    if (next) url.searchParams.set('project', next.id);
    else url.searchParams.delete('project');
    window.history.replaceState(window.history.state, '', url);
    setManualSetup(false);
    setSelected(next?.id ?? null);
    setDraft(next ? toDraft(next) : EMPTY);
    setError('');
    setStatus('');
  }

  function onTeamStarted(workspace: ProjectWorkspace) {
    setData((current) => current && {
      ...current,
      workspaces: [workspace, ...current.workspaces.filter(({ id }) => id !== workspace.id)],
    });
    open(workspace);
  }

  async function saveWorkspace(payload: Record<string, unknown>, approval = false) {
    if (!data?.canCreate || saving) return;
    setSaving(true);
    setError('');
    setStatus('');
    try {
      const response = await fetch('/api/workspaces', {
        method: project ? 'PATCH' : 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const result = await response.json() as { workspace?: ProjectWorkspace; error?: string };
      if (!response.ok || !result.workspace) throw new Error(result.error || 'Could not save this workspace.');
      const workspace = result.workspace;
      setData({ ...data, workspaces: [workspace, ...data.workspaces.filter(({ id }) => id !== workspace.id)] });
      setSelected(workspace.id);
      setDraft((current) => approval ? { ...current, status: workspace.status } : toDraft(workspace));
      setStatus(approval ? 'Draft approved.' : 'Workspace saved.');
    } catch (error) {
      setError(error instanceof Error ? error.message : 'Could not save this workspace.');
    } finally {
      setSaving(false);
    }
  }

  function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const { requiredFiles, ...fields } = draft;
    void saveWorkspace({
      ...fields,
      id: project?.id,
      required_files: requiredFiles.split(/\r?\n/).map((path) => path.trim()).filter(Boolean),
    });
  }

  const runPanel = data && project && (
      <ProjectRunsPanel key={project.id} workspaceId={project.id} canEdit={data.canCreate}
        canUseSearch={project.web_search_enabled && data.webSearchAvailable}
        defaultWebSearch={project.run_web_search_default} defaultProjectFiles={project.run_files_default}
        approved={approved} onApprove={data.canCreate && !saving ? (runId, step) => {
          void saveWorkspace({ id: project.id, action: 'approve', runId, step }, true);
        } : undefined} />
  );
  const settingsForm = data && (
    <form onSubmit={save} className="space-y-4">
      <fieldset disabled={saving || !data.canCreate} className="space-y-4">
        <label className="block space-y-1 text-sm">
          <span>Project name</span>
          <input className={fieldClass} value={draft.title} required maxLength={100} onChange={(e) => setDraft({ ...draft, title: e.target.value })} />
        </label>
        <div className="space-y-1 text-sm">
          <label htmlFor="workspace-goal">Goal</label>
          <textarea id="workspace-goal" className={fieldClass} rows={4} required maxLength={4000} value={draft.goal}
            onChange={(e) => setDraft({ ...draft, goal: e.target.value })} />
        </div>
        <label className="block space-y-1 text-sm">
          <span>Completion criteria</span>
          <textarea className={fieldClass} rows={4} required maxLength={4000} value={draft.completion_criteria} onChange={(e) => setDraft({ ...draft, completion_criteria: e.target.value })} />
        </label>
        <div className="space-y-1 text-sm">
          <label htmlFor="required-project-files">Required files</label>
          <textarea id="required-project-files" aria-describedby="required-project-files-help" className={fieldClass}
            rows={3} maxLength={4000} value={draft.requiredFiles} placeholder={'README.md\nsrc/index.ts'}
            onChange={(e) => setDraft({ ...draft, requiredFiles: e.target.value })} />
          <p id="required-project-files-help" className="text-slate-400">
            Optional. Enter one relative file path per line. Runs check that each file exists and contains text before review.
          </p>
        </div>
        {project && (
          <label className="block space-y-1 text-sm">
            <span>Project status</span>
            <select className={fieldClass} value={draft.status} onChange={(e) => setDraft({ ...draft, status: e.target.value as Draft['status'] })}>
              <option value="in_progress">In progress</option>
              <option value="complete">Complete</option>
            </select>
          </label>
        )}
        <div className="space-y-2 border-t border-white/10 pt-4">
          <h3 className="text-sm font-semibold">Plugins</h3>
          <label className="flex items-center gap-2 text-sm">
            <input type="checkbox" checked={draft.web_search_enabled}
              disabled={!data.webSearchAvailable && !draft.web_search_enabled}
              onChange={(e) => setDraft({
                ...draft,
                web_search_enabled: e.target.checked,
                run_web_search_default: e.target.checked && draft.run_web_search_default,
              })} />
            <Globe size={15} aria-hidden="true" /> Web Search by default in project chat
          </label>
          <p className="text-sm text-slate-400">
            {data.webSearchAvailable
              ? 'When Web Search is selected in this project chat, your current message is sent to an external search provider.'
              : 'Web Search is unavailable right now. Any saved preference will be kept.'}
          </p>
          <label className="flex items-center gap-2 text-sm">
            <input type="checkbox" checked={draft.run_web_search_default}
              disabled={!draft.web_search_enabled || (!data.webSearchAvailable && !draft.run_web_search_default)}
              onChange={(e) => setDraft({ ...draft, run_web_search_default: e.target.checked })} />
            Use Web Search by default for runs
          </label>
          <label className="flex items-center gap-2 text-sm">
            <input type="checkbox" checked={draft.run_files_default}
              onChange={(e) => setDraft({ ...draft, run_files_default: e.target.checked })} />
            Use attached files by default for runs
          </label>
          <p className="text-sm text-slate-400">
            Each run shows its plugin choices before it starts. Attach files in the project chat.
          </p>
        </div>
      </fieldset>
      {data.canCreate && (
        <div className={styles.settingsActions}>
          <button type="submit" disabled={saving} className={styles.primary}>
            {saving ? 'Saving…' : 'Save workspace'}
          </button>
          {dirty && <p role="status" className={styles.unsaved}>Unsaved changes</p>}
        </div>
      )}
      {!showProjectSettings && <p role="status" className="text-sm text-teal-100">{status}</p>}
    </form>
  );

  return (
    <main className={styles.studio}>
      <header className={styles.topBar}>
        <div className={styles.topBarContent}>
          <Link href="/chat" className={styles.backLink} onNavigate={event => { if (!confirmLeave()) event.preventDefault(); }}><ArrowLeft size={16} aria-hidden="true" /> Back to chat</Link>
          <h1>Workspaces</h1>
        </div>
      </header>

      <div className={styles.content}>
        {error && <p role="alert" className={styles.error}>{error}</p>}
        {!data && error && <button type="button" className={styles.secondary} onClick={() => { setError(''); setLoadAttempt(attempt => attempt + 1); }}>Retry loading workspaces</button>}
        {!data && !error && <p role="status" className={styles.loading}>Loading workspaces…</p>}
        {data && (
          <div className={styles.shell}>
            <nav aria-label="Your workspaces" className={styles.rail}>
              <div className={styles.railHeader}>
                <h2 className={styles.railTitle}>Projects</h2>
                <div className={styles.projectPicker}>
                  <select aria-label="Choose a project" value={selected ?? ''} disabled={saving || !data.workspaces.length} onChange={(event) => {
                    const next = data.workspaces.find(({ id }) => id === event.target.value);
                    if (next && !requestOpen(next)) event.currentTarget.value = selected ?? '';
                  }}>
                    <option value="" disabled>Projects</option>
                    {project && !visibleProjects.some(item => item.id === project.id) && <option value={project.id}>{project.title} (current)</option>}
                    {visibleProjects.map(({ id, title }) => <option key={id} value={id}>{title}</option>)}
                  </select>
                  <ChevronDown size={15} aria-hidden="true" />
                </div>
                {data.canCreate && (
                  <button type="button" disabled={saving} onClick={() => requestOpen()} className={styles.newProject}>
                    <Plus size={16} aria-hidden="true" /> New project
                  </button>
                )}
              </div>
              {data.workspaces.length > 0 && (
                <div className={styles.projectSearchArea}>
                  <div className={styles.projectSearch}>
                    <Search size={16} aria-hidden="true" />
                    <input ref={searchRef} type="search" aria-label="Search projects" placeholder="Search projects" value={projectSearch}
                      onChange={event => setProjectSearch(event.target.value)} />
                    {projectSearch && <button type="button" aria-label="Clear project search" onClick={() => { setProjectSearch(''); searchRef.current?.focus(); }}><X size={16} aria-hidden="true" /></button>}
                  </div>
                  <p role="status" className={styles.projectSearchStatus}>{visibleProjects.length === 0 ? 'No matching projects.' : visibleProjects.length + ' of ' + data.workspaces.length + ' projects'}</p>
                </div>
              )}
              {visibleProjects.length > 0 && (
                <ul className={styles.projectList}>
                  {visibleProjects.map((item) => (
                    <li key={item.id}>
                      <button type="button" disabled={saving} onClick={() => requestOpen(item)} title={item.title}
                        aria-current={selected === item.id ? 'true' : undefined} className={styles.projectLink}>
                        <Folder size={16} aria-hidden="true" />
                        <span>{item.title}</span>
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </nav>

            {(!data.canCreate && !project) ? (
              <section className={styles.sheet}>
                <h2 className="text-xl font-semibold">Workspaces</h2>
                <p className="mt-3 text-sm text-slate-300">Available with Pro and Unlimited. <Link href="/pricing" className="text-teal-200 underline">View plans</Link></p>
              </section>
            ) : !project && data.twoAiAvailable && !manualSetup ? (
              <TwoAiLauncher onStarted={onTeamStarted} onManualSetup={() => setManualSetup(true)} />
            ) : (
              <section className={styles.sheet}>
                <div className={styles.projectHeader}>
                  <h2>{project?.title ?? 'Set up a workspace'}</h2>
                  {project ? (
                    <Link href={`/chat?workspaceChat=${encodeURIComponent(project.conversation_id)}`} className={styles.secondary} onNavigate={event => { if (!confirmLeave()) event.preventDefault(); }}>
                      Open project chat <ArrowUpRight size={15} aria-hidden="true" />
                    </Link>
                  ) : data.twoAiAvailable && (
                    <button type="button" className={styles.textButton} onClick={() => { if (confirmLeave()) { setDraft(EMPTY); setManualSetup(false); } }}>Build with two AIs</button>
                  )}
                </div>
                {showProjectSettings && runPanel}
                {approved && (
                  <section aria-label="Last approved draft" className={styles.approved}>
                    <h3>Approved draft · Step {approved.step}</h3>
                    <a href={`/api/workspaces/runs/${approved.runId}/archive?step=${approved.step}`} className={styles.secondary}>
                      <Download size={15} aria-hidden="true" /> Download approved ZIP
                    </a>
                  </section>
                )}
                {showProjectSettings ? (
                  <>
                    <details key={project?.id} className={styles.disclosure}>
                      <summary><Settings2 size={16} aria-hidden="true" /> Project settings {dirty && <span className={styles.unsavedMarker}>Unsaved</span>} <ChevronDown size={15} aria-hidden="true" /></summary>
                      <div className={styles.disclosureBody}>{settingsForm}</div>
                    </details>
                    {status && <p role="status" className="mt-3 text-sm text-teal-100">{status}</p>}
                  </>
                ) : settingsForm}
              </section>
            )}
          </div>
        )}
      </div>
    </main>
  );
}
