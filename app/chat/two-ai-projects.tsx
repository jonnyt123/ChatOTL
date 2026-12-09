'use client';

import { useEffect, useState } from 'react';
import Link from 'next/link';
import { createOverviewPoll } from '@/lib/workspaces/overview-poll';
import { workspaceRunActive, workspaceRunLabel, workspaceRunTurn, type TwoAiProjectProgress } from '@/lib/workspaces/run-state';

export default function TwoAiProjects() {
  const [projects, setProjects] = useState<TwoAiProjectProgress[]>([]);

  useEffect(() => {
    const poll = createOverviewPoll({
      visible: () => !document.hidden,
      async refresh(signal) {
        const response = await fetch('/api/workspaces/runs?overview=true', { signal });
        if (signal.aborted) return 'stop';
        if (response.status === 401 || response.status === 403) {
          setProjects([]);
          return 'stop';
        }
        if (!response.ok) throw new Error('Overview unavailable');
        const result = await response.json() as { projects: TwoAiProjectProgress[] };
        if (signal.aborted) return 'stop';
        if (!Array.isArray(result.projects)) throw new Error('Invalid overview');
        // Determine activity before publishing so malformed responses cannot replace saved progress.
        const active = result.projects.some(({ state }) => workspaceRunActive(state));
        setProjects(result.projects);
        return active ? 'active' : 'idle';
      },
    });
    const onFocus = () => poll.wake();
    onFocus();
    window.addEventListener('focus', onFocus);
    document.addEventListener('visibilitychange', onFocus);
    window.addEventListener('online', onFocus);
    return () => {
      poll.dispose();
      window.removeEventListener('focus', onFocus);
      document.removeEventListener('visibilitychange', onFocus);
      window.removeEventListener('online', onFocus);
    };
  }, []);

  if (!projects.length) return null;

  return (
    <section aria-label="Two-AI projects" className="mb-3 space-y-1 border-b border-white/10 pb-3">
      <h2 className="px-2 pb-1 text-xs uppercase tracking-wider text-slate-400">Two-AI projects</h2>
      {projects.map((project) => {
        const turn = workspaceRunTurn(project.state, project.reviewPending, project.planningPhase);
        return (
          <Link key={project.workspaceId} href={'/workspaces?project=' + encodeURIComponent(project.workspaceId)}
            className="block rounded-xl px-2 py-2 hover:bg-white/5">
            <span className="block truncate text-slate-100">{project.title}</span>
            <span className="block text-xs text-slate-400">
              {turn && <>{turn} · </>}{workspaceRunLabel(project)}
            </span>
          </Link>
        );
      })}
    </section>
  );
}
