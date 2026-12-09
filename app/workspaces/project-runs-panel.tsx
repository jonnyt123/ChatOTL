'use client';

import { useEffect, useRef, useState } from 'react';
import { ChevronDown, Pause, Play, SkipForward, SlidersHorizontal, Square } from 'lucide-react';
import { createDirectionPrompt } from '@/lib/chat/idea-directions';
import { CLOSED_WORKSPACE_RUN_STATES, canRetryFailedWorkspaceRun, isWorkspaceSearchFailure, workspaceFailureDiagnostic, nextTeamPlanningPhase, TEAM_PLANNING_LABELS, WORKSPACE_RUN_LABELS, workspaceRunActive, workspaceRunLabel, workspaceRunTurn, type ProjectRun } from '@/lib/workspaces/run-state';
import ProjectRunDraft from './project-run-draft';
import { readRunList } from '@/lib/workspaces/run-list-refresh';
import TwoAiProgress from './two-ai-progress';
import styles from './workspace-studio.module.css';
import { emitDebugEvent, DEBUG_ENABLE_EVENT } from '@/lib/debug/events';

export default function ProjectRunsPanel({
  workspaceId, canEdit, canUseSearch, defaultWebSearch, defaultProjectFiles, approved, onApprove,
}: {
  workspaceId: string;
  canEdit: boolean;
  canUseSearch: boolean;
  defaultWebSearch: boolean;
  defaultProjectFiles: boolean;
  approved: { runId: string; step: number } | null;
  onApprove?: (runId: string, step: number) => void;
}) {
  const [runs, setRuns] = useState<ProjectRun[]>([]);
  const [runnable, setRunnable] = useState(false);
  const [backgroundAvailable, setBackgroundAvailable] = useState(false);
  const [canAdvance, setCanAdvance] = useState(false);
  const [stepping, setStepping] = useState(false);
  const [refreshCount, setRefreshCount] = useState(0);
  const [runListError, setRunListError] = useState(false);
  const [retryingRunList, setRetryingRunList] = useState(false);
  const [hasProjectFiles, setHasProjectFiles] = useState(false);
  const [collaborationOverride, setCollaborationOverride] = useState<boolean | null>(null);
  const [webSearchOverride, setWebSearchOverride] = useState<boolean | null>(null);
  const [projectFilesOverride, setProjectFilesOverride] = useState<boolean | null>(null);
  const useWebSearch = canUseSearch && (webSearchOverride ?? defaultWebSearch);
  const useProjectFiles = hasProjectFiles && (projectFilesOverride ?? defaultProjectFiles);
  const [busy, setBusy] = useState(false);
  const [feedback, setFeedback] = useState('');
  const [source, setSource] = useState<{ id: string; step: number } | null>(null);
  const startControls = useRef<HTMLDivElement>(null);
  const continuationOptions = useRef<HTMLDetailsElement>(null);
  const [confirmEnd, setConfirmEnd] = useState(false);
  const [error, setError] = useState('');
  const [backgroundMessage, setBackgroundMessage] = useState('');
  const run = runs[0];
  const isWorking = workspaceRunActive(run?.state);
  const open = isWorking || run?.state === 'paused';
  const sourceRun = source && runs.find(({ id }) => id === source.id);
  const selectedStep = source && sourceRun?.steps[source.step - 1];
  const continuation = run && !open && (run.steps.length > 0 || run.parent_run_id) ? run : null;
  const collaborative = collaborationOverride ?? ((sourceRun ?? continuation ?? run)?.collaborative === true);
  const teamTurn = run?.collaborative
    ? workspaceRunTurn(run.state, run.steps.at(-1)?.agentReview?.status === 'pending',
        nextTeamPlanningPhase(run.planning?.at(-1)?.phase, run.steps.length > 0))
    : null;
  const showStart = runnable && canEdit && !open;
  const retryAvailable = runnable && canEdit && canRetryFailedWorkspaceRun(run);
  const searchRetryAvailable = retryAvailable && isWorkspaceSearchFailure(run?.last_error);
  const retryAt = run?.state === 'queued' && run.retry_at ? new Date(run.retry_at) : null;
  const lastDiagnostic = useRef('');
  useEffect(() => {
    if (!run) return;
    const failure = run.last_error ? workspaceFailureDiagnostic(run.last_error) : null;
    const diagnostic = failure && (run.state === 'failed' || failure.code !== 'WORKSPACE_FAILED') ? failure : null;
    const code = diagnostic?.code ?? (run.state === 'limit' ? 'WORKSPACE_LIMIT' : run.retry_at ? 'WORKSPACE_RETRY' : null);
    if (!code) { lastDiagnostic.current = ''; return; }
    const key = run.id + ':' + code + ':' + run.attempts;
    const report = () => emitDebugEvent(code, { attempts: run.attempts, maxSteps: run.max_steps, status: diagnostic?.status });
    if (lastDiagnostic.current !== key) { lastDiagnostic.current = key; report(); }
    window.addEventListener(DEBUG_ENABLE_EVENT, report);
    return () => window.removeEventListener(DEBUG_ENABLE_EVENT, report);
  }, [run]);

  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    async function refresh() {
      try {
        const result = await readRunList<ProjectRun>(workspaceId, controller.signal);
        if (controller.signal.aborted) return;
        setRunListError(false);
        setRetryingRunList(false);
        setRuns(result.runs);
        setRunnable(result.runnable);
        setBackgroundAvailable(result.backgroundAvailable);
        setCanAdvance(result.canAdvance);
        setHasProjectFiles(result.hasProjectFiles);
        if (result.runs[0]?.state === 'running' || result.runs[0]?.state === 'queued') {
          timer = setTimeout(() => void refresh(), 4000);
        }
      } catch {
        if (controller.signal.aborted) return;
        setRunListError(true);
        setRetryingRunList(false);
        setCanAdvance(false);
        if (isWorking) timer = setTimeout(() => void refresh(), 4000);
      }
    }
    void refresh();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [workspaceId, isWorking, refreshCount]);

  async function update(action?: 'pause' | 'resume' | 'end' | 'background' | 'retry', direction?: {
    runId: string; step: number; prompt: string;
  }, withoutWebSearch = false) {
    if (busy) return;
    setBusy(true);
    setError('');
    setBackgroundMessage('');
    try {
      const response = await fetch('/api/workspaces/runs', {
        method: action ? 'PATCH' : 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(action ? { action, id: run?.id, ...(withoutWebSearch ? { withoutWebSearch: true } : {}) } : {
          workspace: workspaceId,
          useWebSearch,
          useProjectFiles,
          collaborative,
          ...(direction ? { parentRunId: direction.runId, parentStep: direction.step, feedback: direction.prompt }
            : source && selectedStep ? { parentRunId: source.id, parentStep: source.step, feedback }
            : continuation ? { parentRunId: continuation.id, feedback } : {}),
        }),
      });
      const result = await response.json() as {
        run?: ProjectRun; error?: string; code?: string; background?: 'running' | 'restarted' | 'started';
      };
      if (result.code === 'WORKSPACE_DAILY_LIMIT') emitDebugEvent('WORKSPACE_DAILY_LIMIT', { status: 429 });
      if (!response.ok || !result.run) throw new Error(result.error ?? 'Could not update the run.');
      const next = result.run;
      if (result.background === 'running') setBackgroundMessage('Checked. Background work is active.');
      if (result.background === 'restarted') setBackgroundMessage('Background work restarted from your saved progress.');
      setConfirmEnd(false);
      if (!action) {
        setFeedback('');
        setSource(null);
        setWebSearchOverride(null);
        setProjectFilesOverride(null);
        setCollaborationOverride(null);
      }
      setRuns((current) => [next, ...current.filter(({ id }) => id !== next.id)]);
      if (!action && !next.workflow_run_id && (direction || collaborative)) void advance(next.id, true);
    } catch (error) {
      setError(error instanceof Error ? error.message : 'Could not update the run.');
    } finally {
      setBusy(false);
    }
  }

  async function advance(id: string, afterQueue = false) {
    if (!afterQueue && (!canAdvance || busy || stepping)) return;
    setStepping(true);
    setCanAdvance(false);
    setError('');
    try {
      const response = await fetch('/api/workspaces/runs', {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'advance', id }),
      });
      if (!response.ok && !(afterQueue && response.status === 409)) {
        const result = await response.json().catch(() => null) as { error?: string } | null;
        throw new Error(result?.error ?? 'Could not run the next step.');
      }
    } catch (error) {
      setError(error instanceof Error ? error.message : 'Could not run the next step.');
    } finally {
      setStepping(false);
      setRefreshCount((count) => count + 1);
    }
  }

  const actionClass = 'inline-flex items-center gap-2 rounded-lg border border-white/15 px-3 py-2 text-sm font-medium text-teal-200 hover:bg-white/5 disabled:opacity-50';

  const startOptions = (
    <div className="space-y-3">
      <label className="flex gap-2 text-sm text-slate-300">
        <input type="checkbox" checked={collaborative} disabled={busy}
          onChange={(event) => setCollaborationOverride(event.target.checked)} />
        Have two AIs plan and build together
      </label>
      {canUseSearch && (
        <label className="flex gap-2 text-sm text-slate-300">
          <input type="checkbox" checked={useWebSearch} disabled={busy}
            onChange={(event) => setWebSearchOverride(event.target.checked)} />
          Use saved Web Search for this run. This sends the project goal to an external search provider.
        </label>
      )}
      <label className="flex gap-2 text-sm text-slate-300">
        <input type="checkbox" checked={useProjectFiles} disabled={busy || !hasProjectFiles}
          onChange={(event) => setProjectFilesOverride(event.target.checked)} />
        Use attached project files for this run. This sends limited excerpts to DeepSeek.
      </label>
      {!hasProjectFiles && <p className="text-xs text-slate-400">Attach a readable file in project chat to use it in a run.</p>}
    </div>
  );

  const startForm = showStart && (
    <div ref={startControls} tabIndex={-1} className="space-y-3 rounded-md focus-visible:outline-2 focus-visible:outline-teal-300">
      {source && selectedStep && (
        <div className="flex flex-wrap items-center gap-2 text-sm text-slate-300">
          <p>Starting from step {source.step} · {selectedStep.summary}</p>
          <button type="button" className="text-teal-200 underline underline-offset-2" disabled={busy} onClick={() => setSource(null)}>
            Clear saved step
          </button>
        </div>
      )}
      {(selectedStep || continuation) && (
        <label className="block space-y-1 text-sm text-slate-300">
          <span>{run?.collaborative ? 'What should change? (optional)' : 'Feedback for the next run'}</span>
          <textarea rows={3} maxLength={2000} value={feedback} disabled={busy}
            placeholder="What should ChatOTL change or finish?"
            onChange={(event) => setFeedback(event.target.value)}
            className="w-full rounded-lg border border-white/15 bg-black/20 px-3 py-2 text-slate-100" />
        </label>
      )}
      {run?.collaborative ? (
        <details className={styles.disclosure}>
          <summary><SlidersHorizontal size={15} aria-hidden="true" /> Run options <ChevronDown size={15} aria-hidden="true" /></summary>
          <div className={styles.disclosureBody}>{startOptions}</div>
        </details>
      ) : startOptions}
      <button className={actionClass} type="button" disabled={busy} onClick={() => void update()}>
        <Play size={15} aria-hidden="true" />
        {source && selectedStep ? `Continue from step ${source.step}` : continuation
          ? collaborative ? 'Continue with two AIs' : 'Continue from draft'
          : collaborative ? 'Build with two AIs' : 'Start a run'}
      </button>
    </div>
  );

  const runControls = (
    <div className="flex flex-wrap items-center gap-2">
      {isWorking && backgroundAvailable && canEdit && run?.collaborative && (
        <button className={actionClass} type="button" disabled={busy || stepping} onClick={() => void update('background')}>
          <Play size={15} aria-hidden="true" /> {run.workflow_run_id ? 'Check background work' : 'Start in background'}
        </button>
      )}
      {isWorking && runnable && canEdit && !run?.workflow_run_id && (
        <button className={actionClass} type="button" disabled={busy || stepping || !canAdvance} onClick={() => run && void advance(run.id)}>
          <SkipForward size={15} aria-hidden="true" /> {stepping ? 'Running step…' : 'Run next step'}
        </button>
      )}
      {isWorking && (
        <button className={actionClass} type="button" disabled={busy} onClick={() => void update('pause')}>
          <Pause size={15} aria-hidden="true" /> Pause
        </button>
      )}
      {run?.state === 'paused' && canEdit && runnable && (
        <button className={actionClass} type="button" disabled={busy} onClick={() => void update('resume')}>
          <Play size={15} aria-hidden="true" /> Resume
        </button>
      )}
      {confirmEnd ? (
        <div role="group" aria-label="Confirm ending this run" className="flex basis-full flex-wrap items-center gap-2">
          <p className="basis-full text-sm text-slate-300">Saved drafts will stay available. Any step still in progress will be discarded.</p>
          <button className={actionClass} type="button" disabled={busy} onClick={() => void update('end')}>End this run</button>
          <button className={actionClass} type="button" disabled={busy} onClick={() => setConfirmEnd(false)}>Keep run open</button>
        </div>
      ) : (
        <button className={actionClass} type="button" disabled={busy} onClick={() => setConfirmEnd(true)}>
          <Square size={15} aria-hidden="true" /> End run
        </button>
      )}
    </div>
  );

  if (!runnable && !run && !runListError) return null;
  return (
    <section aria-labelledby="project-runs" className="mt-6 space-y-4 border-t border-white/10 pt-5">
      {run?.collaborative ? <TwoAiProgress run={run} activity={teamTurn} backgroundMessage={backgroundMessage} /> : (
        <h3 id="project-runs" className="font-semibold">Project runs</h3>
      )}
      {runListError && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-300/20 p-3 text-sm text-amber-200">
          <p role="status">{retryingRunList ? 'Refreshing project runs…' : run ? 'Could not refresh project runs. Showing the last loaded progress.' : 'Could not load project runs.'}</p>
          <button type="button" className={actionClass + ' min-h-11'} disabled={retryingRunList || busy || stepping} onClick={() => { setRetryingRunList(true); setRefreshCount(count => count + 1); }}>Retry project runs</button>
        </div>
      )}
      {error && <p role="alert" className="text-sm text-red-200">{error}</p>}
      {run && !run.collaborative && (
        <p role="status" className="text-sm text-slate-300">
          {workspaceRunLabel(run)} · {run.attempts} of {run.max_steps} attempts
        </p>
      )}
      {retryAt && (
        <p className="text-sm text-slate-300">
          Next attempt available at{' '}
          <time dateTime={retryAt.toISOString()}>{retryAt.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })}</time>.
        </p>
      )}
      {run?.last_error && <p className={isWorking ? 'text-sm text-amber-200' : 'text-sm text-red-200'}>{isWorking ? 'Previous attempt: ' : ''}{run.last_error}</p>}
      {retryAvailable && run && (
        <div className="space-y-2 rounded-xl border border-teal-300/20 p-3">
          <p className="text-sm text-slate-300">Keep your saved planning and use the {run.max_steps - run.attempts} remaining attempts. This does not create a new run or use another daily run slot.</p>
          <div className="flex flex-wrap gap-2">
            <button type="button" className={actionClass} disabled={busy || stepping} onClick={() => void update('retry')}><Play size={15} aria-hidden="true" /> Retry failed run</button>
            {searchRetryAvailable && <button type="button" className={actionClass} disabled={busy || stepping} onClick={() => void update('retry', undefined, true)}>Retry without Web Search</button>}
          </div>
        </div>
      )}
      {isWorking && run?.workflow_run_id && !run.collaborative && (
        <p className="text-sm text-teal-200" role="status">
          {backgroundMessage || 'Working in the background. You can leave and come back later.'}
        </p>
      )}
      {open && (run?.collaborative ? (
        <details className={styles.disclosure}>
          <summary><SlidersHorizontal size={15} aria-hidden="true" /> Run controls <ChevronDown size={15} aria-hidden="true" /></summary>
          <div className={styles.disclosureBody}>{runControls}</div>
        </details>
      ) : runControls)}
      {runs.filter((item) => item.steps.length).map((item, index) => {
        const parentRun = runs.find(({ id }) => id === item.parent_run_id);
        const parent = item.parent_step ? parentRun?.steps[item.parent_step - 1] : parentRun?.steps.at(-1);
        return (
          <ProjectRunDraft key={item.id} run={item} latest={index === 0} status={WORKSPACE_RUN_LABELS[item.state]}
            parent={parent} actionClass={actionClass} isDefaultSource={continuation?.id === item.id}
            approvedStep={approved?.runId === item.id ? approved.step : undefined}
            onRevision={!open && !busy && !stepping && item.id === run?.id ? (revised) => {
              setRuns(current => current.map(existing => existing.id === revised.id ? revised : existing));
              setRefreshCount(count => count + 1);
            } : undefined}
            onApprove={onApprove && CLOSED_WORKSPACE_RUN_STATES.some((state) => item.state === state)
              ? (step) => onApprove(item.id, step) : undefined}
            onChooseDirection={showStart && !busy && !stepping && CLOSED_WORKSPACE_RUN_STATES.some((state) => item.state === state)
              ? (step, direction) => void update(undefined, { runId: item.id, step, prompt: createDirectionPrompt(direction) })
              : undefined}
            onChooseStep={showStart && !busy ? (step) => {
              setSource({ id: item.id, step });
              if (continuationOptions.current) continuationOptions.current.open = true;
              startControls.current?.focus();
            } : undefined} />
        );
      })}
      {Boolean(run?.planning?.length) && (
        <details open={!run?.steps.length} className={styles.disclosure}>
          <summary>Planning conversation <ChevronDown size={15} aria-hidden="true" /></summary>
          <ol className={`${styles.disclosureBody} space-y-4`}>
            {run?.planning?.map((note) => (
              <li key={note.phase} className="rounded-lg bg-white/[.04] p-3 text-sm text-slate-300">
                <h4 className="font-medium text-slate-100">{TEAM_PLANNING_LABELS[note.phase].note}</h4>
                <p className="mt-1 whitespace-pre-wrap break-words">{note.summary}</p>
                {note.points.length > 0 && (
                  <ol className="mt-2 list-decimal space-y-1 pl-5">
                    {note.points.map((point, index) => <li key={index} className="break-words">{point}</li>)}
                  </ol>
                )}
                {note.checks.length > 0 && (
                  <>
                    <p className="mt-3 font-medium text-slate-100">Done when</p>
                    <ul className="mt-1 list-disc space-y-1 pl-5">
                      {note.checks.map((check, index) => <li key={index} className="break-words">{check}</li>)}
                    </ul>
                  </>
                )}
              </li>
            ))}
          </ol>
        </details>
      )}
      {run?.collaborative && showStart ? (
        <details ref={continuationOptions} className={styles.disclosure}>
          <summary>Continue this project <ChevronDown size={15} aria-hidden="true" /></summary>
          <div className={styles.disclosureBody}>{startForm}</div>
        </details>
      ) : startForm}
    </section>
  );
}
