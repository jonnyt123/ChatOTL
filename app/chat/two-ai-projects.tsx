'use client';

import { useEffect, useState } from 'react';
import Link from 'next/link';
import { workspaceRunActive, workspaceRunLabel, workspaceRunTurn, type TwoAiProjectProgress } from '@/lib/workspaces/run-state';

export default function TwoAiProjects() {
  const [projects, setProjects] = useState<TwoAiProjectProgress[]>([]);

  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    let refreshing = false;
    let hasActiveRun = false;

    async function refresh() {
      if (refreshing || document.hidden || controller.signal.aborted) return;
      clearTimeout(timer);
      refreshing = true;
      try {
        const response = await fetch('/api/workspaces/runs?overview=true', { signal: controller.signal });
        if (!response.ok) return;
        const result = await response.json() as { projects: TwoAiProjectProgress[] };
        if (controller.signal.aborted) return;
        setProjects(result.projects);
        hasActiveRun = result.projects.some(({ state }) => workspaceRunActive(state));
      } catch {
        // Preserve the last known progress through a brief connection failure.
      } finally {
        refreshing = false;
        if (hasActiveRun && !controller.signal.aborted) timer = setTimeout(() => void refresh(), 15_000);
      }
    }

    const onFocus = () => void refresh();
    onFocus();
    window.addEventListener('focus', onFocus);
    document.addEventListener('visibilitychange', onFocus);
    return () => {
      controller.abort();
      clearTimeout(timer);
      window.removeEventListener('focus', onFocus);
      document.removeEventListener('visibilitychange', onFocus);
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
