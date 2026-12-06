import { Check } from 'lucide-react';
import { workspaceRunActive, workspaceRunLabel, type ProjectRun } from '@/lib/workspaces/run-state';
import styles from './workspace-studio.module.css';

const stages = ['Plan', 'Build', 'Review'];

export default function TwoAiProgress({ run, activity, backgroundMessage }: {
  run: ProjectRun;
  activity: string | null;
  backgroundMessage: string;
}) {
  const latest = run.steps.at(-1);
  const agreed = run.planning?.at(-1)?.phase === 'agree' && run.planning.at(-1)?.status === 'ready';
  const ready = run.state === 'review';
  const stage = ready || latest?.agentReview?.status === 'pending' ? 2 : latest || agreed ? 1 : 0;
  const progress = latest?.manualRevision ? 'Manual revision saved — not AI reviewed' : workspaceRunActive(run.state) && !run.retry_at && activity ? activity : workspaceRunLabel(run);

  return (
    <div className={styles.progress}>
      <h3 id="project-runs">Project progress</h3>
      <p className={styles.progressStatus} role="status">{progress}</p>
      <p className={styles.progressHint}>
        {run.attempts} of {run.max_steps} attempts used · {Math.max(0, run.max_steps - run.attempts)} remaining
      </p>
      {run.state === 'review' && (
        <p className={styles.progressHint}>AI review complete. Test and verify the saved deliverable before relying on it.</p>
      )}
      {workspaceRunActive(run.state) && run.workflow_run_id && (
        <p className={styles.progressHint}>{backgroundMessage || 'Working in the background. You can leave and come back later.'}</p>
      )}
      <ol className={styles.phaseList} aria-label="Project stages">
        {stages.map((label, index) => {
          const done = ready || index < stage;
          return (
            <li key={label} data-done={done} aria-current={!ready && index === stage ? 'step' : undefined}>
              {done && <Check size={14} aria-hidden="true" />}
              {label}
              {done && <span className="sr-only"> complete</span>}
            </li>
          );
        })}
      </ol>
    </div>
  );
}
