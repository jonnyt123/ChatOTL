'use client';

import { useRef, useState, type FormEvent } from 'react';
import { ArrowRight, Loader2, LockKeyhole, Users } from 'lucide-react';
import { launchTwoAiWorkspace } from '@/lib/workspaces/launch-client';
import { chatErrorText } from '@/lib/chat/error-policy';
import type { ProjectWorkspace } from '@/lib/workspaces/project';
import styles from './workspace-studio.module.css';

export default function TwoAiLauncher({ onStarted, onManualSetup }: {
  onStarted: (workspace: ProjectWorkspace) => void;
  onManualSetup: () => void;
}) {
  const [prompt, setPrompt] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const pending = useRef(false);
  const lastLaunch = useRef<{ id: string; goal: string } | null>(null);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const goal = prompt.trim();
    if (!goal || pending.current) return;
    pending.current = true;
    setBusy(true);
    setError('');
    try {
      const launchId = lastLaunch.current?.goal === goal ? lastLaunch.current.id : crypto.randomUUID();
      lastLaunch.current = { id: launchId, goal };
      const workspace = await launchTwoAiWorkspace(goal, launchId);
      onStarted(workspace);
    } catch (error) {
      setError(chatErrorText(error));
    } finally {
      pending.current = false;
      setBusy(false);
    }
  }

  return (
    <section className={styles.launch} aria-labelledby="two-ai-launch">
      <div className={styles.launchBody}>
        <div className={styles.launchIcon}><Users size={23} aria-hidden="true" /></div>
        <h2 id="two-ai-launch">Build with two AIs</h2>
        <p>Describe what you want to make. The Builder and Reviewer will plan it, build it, and check the result.</p>
        <form className={styles.promptForm} onSubmit={submit}>
          <label htmlFor="team-project-prompt">What do you want to make?</label>
          <div className={styles.promptBox}>
            <textarea id="team-project-prompt" rows={4} value={prompt} onChange={(event) => setPrompt(event.target.value)}
              placeholder="Describe your idea…" maxLength={4000} required disabled={busy} />
            <div className={styles.promptFooter}>
              <span><LockKeyhole size={13} aria-hidden="true" /> Private project</span>
              <button type="submit" className={styles.primary} disabled={busy || !prompt.trim()}>
                {busy ? 'Starting…' : 'Start project'}
                {busy ? <Loader2 size={16} className="animate-spin" aria-hidden="true" /> : <ArrowRight size={16} aria-hidden="true" />}
              </button>
            </div>
          </div>
          {error && <p role="alert" className={styles.error}>{error}</p>}
        </form>
        <button type="button" disabled={busy} className={styles.textButton} onClick={onManualSetup}>Set up manually</button>
      </div>
    </section>
  );
}
