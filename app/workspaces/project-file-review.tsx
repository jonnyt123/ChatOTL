'use client';

import { useId, useState } from 'react';
import { FileText } from 'lucide-react';
import type { ProjectFile } from '@/lib/workspaces/project-files';

type ReviewFile = {
  path: string;
  content?: string;
  previous?: string;
  change?: 'Added' | 'Updated' | 'Removed';
};

function reviewFiles(current: ProjectFile[], previous?: ProjectFile[]): ReviewFile[] {
  const baseline = new Map(previous?.map(({ path, content }) => [path, content]));
  const files = current.map<ReviewFile>((file) => {
    const before = baseline.get(file.path);
    baseline.delete(file.path);
    if (previous === undefined || file.content === before) return file;
    return { ...file, previous: before, change: before === undefined ? 'Added' : 'Updated' };
  });
  for (const [path, content] of baseline) {
    files.push({ path, previous: content, change: 'Removed' });
  }
  return files;
}

export default function ProjectFileReview({ current, previous }: { current: ProjectFile[]; previous?: ProjectFile[] }) {
  const title = useId();
  const [selectedPath, setSelectedPath] = useState<string | null>(null);
  const [showPrevious, setShowPrevious] = useState(false);

  const files = reviewFiles(current, previous);
  const file = files.find(({ path }) => path === selectedPath) ??
    files.find(({ change }) => change === 'Added' || change === 'Updated') ?? files[0];
  const previousVisible = file?.change === 'Removed' || (showPrevious && file?.change === 'Updated');

  return (
    <section aria-labelledby={title} className="mt-4 min-w-0 rounded-xl border border-white/10 bg-black/20 p-3">
      <h4 id={title} className="mb-3 text-sm font-semibold">Project files</h4>

      {file ? (
        <div className="grid gap-3 sm:grid-cols-[minmax(0,12rem)_minmax(0,1fr)]">
          <ul aria-label="Project files" className="max-h-44 min-w-0 space-y-1 overflow-auto sm:max-h-80">
            {files.map(({ path, change }) => (
              <li key={path}>
                <button type="button" aria-pressed={file.path === path} onClick={() => {
                  setSelectedPath(path);
                  setShowPrevious(false);
                }} className="flex w-full items-start gap-2 rounded-md border border-transparent px-2 py-1.5 text-left text-sm text-slate-200 hover:bg-white/5 focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-teal-300 aria-pressed:border-teal-400/30 aria-pressed:bg-teal-400/10">
                  <FileText size={14} aria-hidden="true" className="mt-0.5 shrink-0 text-slate-400" />
                  <span className="min-w-0 flex-1">
                    <span className="block break-all font-mono text-xs">{path}</span>
                    {change && <span className="block text-xs text-slate-300">{change}</span>}
                  </span>
                </button>
              </li>
            ))}
          </ul>

          <div role="region" aria-label="File preview" className="min-w-0 rounded-lg border border-white/10 bg-black/30">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 px-3 py-2">
              <div className="min-w-0">
                <h5 className="break-all font-mono text-xs font-medium text-slate-200">{file.path}</h5>
                {previousVisible && <p className="mt-1 text-xs text-slate-300">Previous version</p>}
              </div>
              {file.change === 'Updated' && (
                <button type="button" onClick={() => setShowPrevious((current) => !current)}
                  className="rounded-md border border-white/15 px-2 py-1 text-xs font-medium text-teal-200 hover:bg-white/5">
                  {previousVisible ? 'Show saved version' : 'Show previous version'}
                </button>
              )}
            </div>
            <pre tabIndex={0} aria-label={previousVisible ? 'Previous file contents' : 'Saved file contents'}
              className="max-h-72 overflow-auto whitespace-pre-wrap p-3 font-mono text-xs leading-relaxed text-slate-200 [overflow-wrap:anywhere]">{previousVisible ? file.previous : file.content}</pre>
          </div>
        </div>
      ) : <p className="text-sm text-slate-300">No project files in this step.</p>}
    </section>
  );
}
