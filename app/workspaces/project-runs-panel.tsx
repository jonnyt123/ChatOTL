'use client';

import { useEffect, useState } from 'react';
import { Download, ExternalLink, Pause, Play, SkipForward, Square } from 'lucide-react';
import type { ProjectRun } from '@/lib/workspaces/run-state';

const LABELS: Record<ProjectRun['state'], string> = {
  queued: 'Waiting for the runner',
  running: 'Working',
  paused: 'Paused',
  review: 'Ready for your review',
  limit: 'Step budget reached',
  failed: 'Stopped after an error',
  ended: 'Ended',
};

export default function ProjectRunsPanel({ workspaceId, canEdit, canUseSearch }: {
  workspaceId: string;
  canEdit: boolean;
  canUseSearch: boolean;
}) {
  const [runs, setRuns] = useState<ProjectRun[]>([]);
  const [runnable, setRunnable] = useState(false);
  const [canAdvance, setCanAdvance] = useState(false);
  const [stepping, setStepping] = useState(false);
  const [refreshCount, setRefreshCount] = useState(0);
  const [useWebSearch, setUseWebSearch] = useState(false);
  const [useProjectFiles, setUseProjectFiles] = useState(false);
  const [busy, setBusy] = useState(false);
  const [feedback, setFeedback] = useState('');
  const [confirmEnd, setConfirmEnd] = useState(false);
  const [error, setError] = useState('');
  const run = runs[0];
  const isWorking = run?.state === 'queued' || run?.state === 'running';
  const open = isWorking || run?.state === 'paused';
  const continuation = run && !open && (run.steps.length > 0 || run.parent_run_id) ? run : null;

  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    async function refresh() {
      try {
        const response = await fetch('/api/workspaces/runs?workspace=' + encodeURIComponent(workspaceId), {
          signal: controller.signal,
        });
        if (!response.ok) throw new Error('Could not refresh workspace runs.');
        const result = await response.json() as { runs: ProjectRun[]; runnable: boolean; canAdvance: boolean };
        if (controller.signal.aborted) return;
        setRuns(result.runs);
        setRunnable(result.runnable);
        setCanAdvance(result.canAdvance);
        if (result.runs[0]?.state === 'running' || result.runs[0]?.state === 'queued') {
          timer = setTimeout(() => void refresh(), 4000);
        }
      } catch {
        // User-triggered requests report errors. Polling resumes while the run is active.
        if (isWorking && !controller.signal.aborted) timer = setTimeout(() => void refresh(), 4000);
      }
    }
    void refresh();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [workspaceId, isWorking, refreshCount]);

  async function update(action?: 'pause' | 'resume' | 'end') {
    if (busy) return;
    setBusy(true);
    setError('');
    try {
      const response = await fetch('/api/workspaces/runs', {
        method: action ? 'PATCH' : 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(action ? { action, id: run?.id } : {
          workspace: workspaceId,
          useWebSearch: canUseSearch && useWebSearch,
          useProjectFiles,
          ...(continuation ? { parentRunId: continuation.id, feedback } : {}),
        }),
      });
      const result = await response.json() as { run?: ProjectRun; error?: string };
      if (!response.ok || !result.run) throw new Error(result.error ?? 'Could not update the run.');
      const next = result.run;
      setConfirmEnd(false);
      if (!action) {
        setFeedback('');
        setUseWebSearch(false);
        setUseProjectFiles(false);
      }
      setRuns((current) => [next, ...current.filter(({ id }) => id !== next.id)]);
    } catch (error) {
      setError(error instanceof Error ? error.message : 'Could not update the run.');
    } finally {
      setBusy(false);
    }
  }

  async function advance() {
    if (!run || !canAdvance || busy || stepping) return;
    setStepping(true);
    setCanAdvance(false);
    setError('');
    try {
      const response = await fetch('/api/workspaces/runs', {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'advance', id: run.id }),
      });
      if (!response.ok) {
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

  if (!runnable && !run) return null;
  return (
    <section aria-labelledby="project-runs" className="mt-6 space-y-4 border-t border-white/10 pt-5">
      <h3 id="project-runs" className="font-semibold">Project runs</h3>
      {error && <p role="alert" className="text-sm text-red-200">{error}</p>}
      {run && (
        <p role="status" className="text-sm text-slate-300">
          {run.state === 'queued' && run.retry_at ? 'Waiting to retry' : LABELS[run.state]} · {run.attempts} of {run.max_steps} attempts
        </p>
      )}
      {run?.last_error && <p className="text-sm text-red-200">{run.last_error}</p>}
      {runnable && canEdit && !open && (
        <>
          {continuation && (
            <label className="block space-y-1 text-sm text-slate-300">
              <span>Feedback for the next run</span>
              <textarea rows={3} maxLength={2000} value={feedback} disabled={busy}
                placeholder="What should ChatOTL change or finish?"
                onChange={(event) => setFeedback(event.target.value)}
                className="w-full rounded-lg border border-white/15 bg-black/20 px-3 py-2 text-slate-100" />
            </label>
          )}
          {canUseSearch && (
            <label className="flex gap-2 text-sm text-slate-300">
              <input type="checkbox" checked={useWebSearch} onChange={(event) => setUseWebSearch(event.target.checked)} />
              Use saved Web Search for this run. This sends the project goal to Brave Search.
            </label>
          )}
          <label className="flex gap-2 text-sm text-slate-300">
            <input type="checkbox" checked={useProjectFiles} onChange={(event) => setUseProjectFiles(event.target.checked)} />
            Use attached project files for this run. This sends limited excerpts to DeepSeek.
          </label>
          <button className={actionClass} type="button" disabled={busy} onClick={() => void update()}>
            <Play size={15} aria-hidden="true" /> {continuation ? 'Continue from draft' : 'Start a run'}
          </button>
        </>
      )}
      {open && (
        <div className="flex flex-wrap items-center gap-2">
          {isWorking && runnable && canEdit && (
            <button className={actionClass} type="button" disabled={busy || stepping || !canAdvance} onClick={() => void advance()}>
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
      )}
      {runs.filter((item) => item.steps.length).map((item, index) => (
        <details key={item.id} open={index === 0} className="rounded-xl border border-white/10 p-3">
          <summary className="cursor-pointer text-sm font-medium">{index === 0 ? 'Latest draft' : 'Earlier draft'} · {LABELS[item.state]}</summary>
          {item.feedback && <p className="mt-3 whitespace-pre-wrap break-words text-sm text-slate-300">Feedback for this run · {item.feedback}</p>}
          <ol className="mt-3 space-y-2 text-sm text-slate-300">
            {item.steps.map((step, stepIndex) => <li key={stepIndex}>{stepIndex + 1}. {step.summary}</li>)}
          </ol>
          {item.steps.at(-1) && (
            <>
              <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
                <p className="text-sm text-slate-300">{item.steps.at(-1)?.files?.length ?? 0} project files</p>
                <a href={`/api/workspaces/runs/${item.id}/archive`} className={actionClass}>
                  <Download size={15} aria-hidden="true" /> Download ZIP
                </a>
              </div>
              <ul aria-label="Project files" className="mt-2 space-y-1 break-all font-mono text-xs text-slate-400">
                {item.steps.at(-1)?.files?.map(({ path }) => <li key={path}>{path}</li>)}
              </ul>
              <pre className="mt-3 max-h-96 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-black/25 p-3 text-sm">{item.steps.at(-1)?.artifact}</pre>
              {item.steps.at(-1)?.nextStep && <p className="mt-3 text-sm text-slate-300">{item.steps.at(-1)?.nextStep}</p>}
              {Boolean(item.steps.at(-1)?.fileSources?.length) && (
                <p className="mt-3 break-words text-sm text-slate-300">Attached sources · {item.steps.at(-1)?.fileSources?.join(', ')}</p>
              )}
              {item.steps.at(-1)?.sources.map(({ title, url }) => (
                <a key={url} href={url} target="_blank" rel="noopener noreferrer"
                  className="mt-2 flex items-center gap-2 text-sm text-teal-200">
                  <ExternalLink size={14} aria-hidden="true" /> {title}
                </a>
              ))}
            </>
          )}
        </details>
      ))}
    </section>
  );
}
