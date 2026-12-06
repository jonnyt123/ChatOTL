'use client';

import { useId, useState } from 'react';
import { Check, Download, ExternalLink, GitBranch } from 'lucide-react';
import type { IdeaDirection } from '@/lib/chat/idea-directions';
import type { ProjectRevisionOperation } from '@/lib/workspaces/project-files';
import type { ProjectRun, RunStep } from '@/lib/workspaces/run-state';
import IdeaDirectionButtons from '../idea-direction-buttons';
import ProjectFileReview from './project-file-review';
import styles from './workspace-studio.module.css';

type Props = {
  run: ProjectRun;
  latest: boolean;
  isDefaultSource: boolean;
  status: string;
  parent?: RunStep;
  actionClass: string;
  onChooseStep?: (step: number) => void;
  onChooseDirection?: (step: number, direction: IdeaDirection) => void;
  onApprove?: (step: number) => void;
  approvedStep?: number;
  onRevision?: (run: ProjectRun) => void;
};

export default function ProjectRunDraft({ run, latest, isDefaultSource, status, parent, actionClass, onChooseStep, onChooseDirection, onApprove, approvedStep, onRevision }: Props) {
  const pickerId = useId();
  const [pinnedStep, setPinnedStep] = useState<number | null>(null);
  const [restoring, setRestoring] = useState(false);
  const [confirmRestore, setConfirmRestore] = useState(false);
  const [revisionError, setRevisionError] = useState('');
  const stepNumber = pinnedStep ?? run.steps.length;
  const draft = run.steps[stepNumber - 1];
  if (!draft) return null;

  const previous = stepNumber === 1 ? parent : run.steps[stepNumber - 2];
  const previousFiles = previous ? (previous.files ?? []) : run.parent_run_id ? undefined : [];
  const archive = `/api/workspaces/runs/${run.id}/archive?step=${stepNumber}`;
  const finished = latest && run.collaborative && run.state === 'review';
  const canReviseRun = !!onRevision && latest && ['review', 'limit', 'ended'].includes(run.state);
  const canRevise = canReviseRun && stepNumber === run.steps.length;
  async function saveRevision(operation: ProjectRevisionOperation) {
    const response = await fetch('/api/workspaces/runs/' + run.id + '/revision', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ step: run.steps.length, ...operation }) });
    const result = await response.json() as { run?: ProjectRun; error?: string };
    if (!response.ok || !result.run) throw new Error(result.error ?? 'Could not save the revision.');
    setPinnedStep(null);
    onRevision?.(result.run);
  }
  async function restoreVersion() {
    setRestoring(true); setRevisionError('');
    try { await saveRevision({ action: 'restore', restoreStep: stepNumber }); setConfirmRestore(false); }
    catch (error) { setRevisionError(error instanceof Error ? error.message : 'Could not restore version.'); }
    finally { setRestoring(false); }
  }
  const title = finished ? 'Project result' : latest ? 'Latest draft' : 'Earlier draft';
  const download = (
    <a href={archive} className={finished ? styles.primary : actionClass}>
      <Download size={15} aria-hidden="true" />
      {(finished && stepNumber === run.steps.length) || run.steps.length === 1 ? 'Download ZIP' : `Download step ${stepNumber} ZIP`}
    </a>
  );

  return (
    <details open={latest} className="rounded-xl border border-white/10 p-3">
      <summary className="cursor-pointer text-sm font-medium">{finished ? title : title + ' · ' + status}</summary>
      {finished && <div className={styles.resultDownload}>{download}</div>}
      {run.parent_step && <p className="mt-3 text-sm text-slate-300">Continued from step {run.parent_step} of a saved draft</p>}
      {run.feedback && <p className="mt-3 whitespace-pre-wrap break-words text-sm text-slate-300">Feedback for this run · {run.feedback}</p>}
      <ol className="mt-3 space-y-2 text-sm text-slate-300">
        {run.steps.map((step, index) => <li key={index}>{index + 1}. {step.summary}</li>)}
      </ol>
      {run.steps.length > 1 && (
        <div className="mt-3 flex flex-wrap items-center gap-2 text-sm text-slate-300">
          <label htmlFor={pickerId}>Saved step</label>
          <select id={pickerId} value={pinnedStep ?? 'latest'} onChange={(event) => {
            const value = event.target.value;
            setPinnedStep(value === 'latest' ? null : Number(value));
            setConfirmRestore(false); setRevisionError('');
          }} className="rounded-md border border-white/15 bg-slate-950 px-2 py-1 text-slate-200">
            <option value="latest">Step {run.steps.length} (latest)</option>
            {run.steps.slice(0, -1).map((_, index) => <option key={index} value={index + 1}>Step {index + 1}</option>)}
          </select>
        </div>
      )}
      <pre className="mt-3 max-h-96 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-black/25 p-3 text-sm">{draft.artifact}</pre>
      {draft.manualRevision && <p className="mt-3 rounded-lg border border-amber-300/20 p-2 text-xs text-amber-200">Manual revision · Not AI reviewed</p>}
      {draft.agentReview ? (
        <section aria-label="AI reviewer" className="mt-3 rounded-lg border border-white/10 p-3 text-sm text-slate-300">
          <h4 className="font-medium text-slate-100">Reviewer</h4>
          {draft.agentReview.status === 'pending' ? (
            <p className="mt-1">The builder saved this draft. Review is pending.</p>
          ) : (
            <>
              <p className="mt-1 whitespace-pre-wrap break-words">{draft.agentReview.summary}</p>
              {draft.agentReview.changes.length > 0 && (
                <ul className="mt-2 list-disc space-y-1 pl-5">
                  {draft.agentReview.changes.map((change, index) => <li key={index} className="break-words">{change}</li>)}
                </ul>
              )}
            </>
          )}
        </section>
      ) : draft.nextStep && <p className="mt-3 text-sm text-slate-300">{draft.nextStep}</p>}
      {onChooseDirection && draft.directions && (finished ? (
        <details className={styles.disclosure}>
          <summary>Ideas for a next version</summary>
          <div className={styles.disclosureBody}>
            <IdeaDirectionButtons directions={draft.directions} onChoose={(direction) => onChooseDirection(stepNumber, direction)} />
          </div>
        </details>
      ) : <IdeaDirectionButtons directions={draft.directions} onChoose={(direction) => onChooseDirection(stepNumber, direction)} />)}
      {Boolean(draft.fileSources?.length) && (
        <p className="mt-3 break-words text-sm text-slate-300">Attached sources · {draft.fileSources?.join(', ')}</p>
      )}
      {draft.sources.map(({ title, url }) => (
        <a key={url} href={url} target="_blank" rel="noopener noreferrer"
          className="mt-2 flex items-center gap-2 text-sm text-teal-200">
          <ExternalLink size={14} aria-hidden="true" /> {title}
        </a>
      ))}
      {Boolean(draft.requiredFileChecks?.length) && (
        <section aria-label="Required file checks" className="mt-3 rounded-lg border border-white/10 p-3">
          <h4 className="text-sm font-medium">Required file checks</h4>
          <ul className="mt-2 space-y-1 text-xs">
            {draft.requiredFileChecks?.map(({ path, status }) => (
              <li key={path} className="flex flex-wrap items-center gap-x-2 text-slate-200">
                <span className="min-w-0 break-all font-mono">{path}</span>
                <span className={status === 'present' ? 'text-teal-200' : 'text-amber-200'}>
                  {status === 'present' ? 'Present' : status === 'missing' ? 'Missing' : 'Empty'}
                </span>
              </li>
            ))}
          </ul>
        </section>
      )}
      {canReviseRun && stepNumber < run.steps.length && <div className="mt-3 space-y-2">
        {confirmRestore ? <div className="flex flex-wrap items-center gap-2">
          <p className="basis-full text-xs text-slate-300">Restore these files as a new version? All intervening versions remain available.</p>
          <button type="button" className={actionClass} disabled={restoring} onClick={() => void restoreVersion()}>Confirm restore</button>
          <button type="button" className={actionClass} disabled={restoring} onClick={() => setConfirmRestore(false)}>Cancel restore</button>
        </div> : <button type="button" className={actionClass} onClick={() => setConfirmRestore(true)}>Restore step {stepNumber}</button>}
        {revisionError && <p role="alert" className="text-sm text-red-200">{revisionError}</p>}
      </div>}
      {(canRevise || Boolean(draft.files?.length || previousFiles?.length)) &&
        <ProjectFileReview key={stepNumber} current={draft.files ?? []} previous={previousFiles} onSave={canRevise ? saveRevision : undefined} />}
      <div className="mt-3 flex flex-wrap gap-2">
        {!finished && download}
        {stepNumber === approvedStep ? (
          <p className="inline-flex items-center gap-2 px-2 py-2 text-sm text-teal-200"><Check size={15} aria-hidden="true" /> Approved step</p>
        ) : onApprove && (
          <button type="button" className={actionClass} onClick={() => onApprove(stepNumber)}>
            <Check size={15} aria-hidden="true" /> Approve step {stepNumber}
          </button>
        )}
        {onChooseStep && (!isDefaultSource || stepNumber !== run.steps.length) && (
          <button type="button" className={actionClass} onClick={() => onChooseStep(stepNumber)}>
            <GitBranch size={15} aria-hidden="true" /> Use step {stepNumber} for next run
          </button>
        )}
      </div>
    </details>
  );
}
