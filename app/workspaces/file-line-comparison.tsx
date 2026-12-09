'use client';

import { useMemo, useRef, useState } from 'react';
import { compareFileLines } from '@/lib/workspaces/line-diff';
import { compactDiffLines, changedDiffPages } from '@/lib/workspaces/line-diff-view';

const PAGE_SIZE = 200;

export default function FileLineComparison({ previous, current }: { previous: string; current: string }) {
  const result = useMemo(() => compareFileLines(previous, current), [previous, current]);
  const [requestedPage, setPage] = useState(0);
  const [compact, setCompact] = useState(false);
  const [wrap, setWrap] = useState(false);
  const viewport = useRef<HTMLDivElement>(null);
  const rows = useMemo(() => compact ? compactDiffLines(result.lines) : result.lines, [compact, result.lines]);
  function navigate(next: number) {
    setPage(next);
    if (viewport.current) { viewport.current.scrollTop = 0; viewport.current.scrollLeft = 0; }
  }
  const changes = useMemo(() => changedDiffPages(rows, PAGE_SIZE), [rows]);
  const pages = Math.max(1, Math.ceil(rows.length / PAGE_SIZE));
  const page = Math.min(requestedPage, pages - 1);
  const offset = page * PAGE_SIZE;
  const added = result.lines.filter(line => line.kind === 'added').length;
  const removed = result.lines.filter(line => line.kind === 'removed').length;
  return (
    <div role="region" aria-label="File change comparison" className="min-w-0 space-y-2 p-2">
      <p className="text-xs text-slate-300">+{added} added · −{removed} removed lines</p>
      {result.coarse && <p className="text-xs text-amber-200">Large comparison: changed blocks are shown without detailed line alignment.</p>}
      <p className="text-xs text-slate-400">Minus indicates a removed line; plus indicates an added line. Numbers show previous and saved line positions.</p>
      <label className="flex min-h-11 cursor-pointer items-center gap-2 text-xs text-slate-200">
        <input type="checkbox" checked={compact} onChange={event => { setCompact(event.target.checked); navigate(0); }} className="h-4 w-4 accent-teal-300" />
        Hide unchanged sections
      </label>
      <label className="flex min-h-11 cursor-pointer items-center gap-2 text-xs text-slate-200">
        <input type="checkbox" checked={wrap} onChange={event => { setWrap(event.target.checked); if (viewport.current) viewport.current.scrollLeft = 0; }} className="h-4 w-4 accent-teal-300" />
        Wrap long lines
      </label>
      {pages > 1 && changes.length > 0 && <label className="flex min-w-0 flex-wrap items-center gap-2 text-xs text-slate-200">
        Jump to changed page
        <select aria-label="Jump to changed page" value={changes.some(change => change.page === page) ? String(page) : ''}
          onChange={event => { if (event.target.value !== '') navigate(Number(event.target.value)); }}
          className="min-h-11 min-w-0 max-w-full rounded-md border border-white/15 bg-slate-950 px-2 text-sm">
          <option value="" disabled>Choose a changed page</option>
          {changes.map(change => <option key={change.page} value={change.page}>Page {change.page + 1} ({change.count} changed {change.count === 1 ? 'line' : 'lines'})</option>)}
        </select>
      </label>}
      <div ref={viewport} tabIndex={0} aria-label="Compared file lines" className="max-h-80 overflow-auto rounded border border-white/10 font-mono text-xs focus-visible:outline-teal-200">
        {rows.slice(offset, offset + PAGE_SIZE).map((line, index) => line.kind === 'omitted' ? (
          <p key={offset + index} className="border-y border-white/10 px-2 py-2 text-center text-slate-400">{line.count} unchanged {line.count === 1 ? 'line' : 'lines'} hidden</p>
        ) : (
          <div key={offset + index} className={'flex gap-2 px-2 py-1 ' + (wrap ? 'min-w-0 ' : 'min-w-max ') + (line.kind === 'added' ? 'bg-emerald-400/10 text-emerald-200' : line.kind === 'removed' ? 'bg-red-400/10 text-red-200' : 'text-slate-300')}>
            <span aria-label="Previous line" className="w-10 shrink-0 text-right text-slate-400">{line.before ?? ''}</span>
            <span aria-label="Saved line" className="w-10 shrink-0 text-right text-slate-400">{line.after ?? ''}</span>
            <span className="w-3 shrink-0">{line.kind === 'added' ? '+' : line.kind === 'removed' ? '−' : ' '}</span>
            <span className={wrap ? 'min-w-0 whitespace-pre-wrap [overflow-wrap:anywhere]' : 'whitespace-pre'}>{line.text || ' '}</span>
          </div>
        ))}
      </div>
      {pages > 1 && <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <button type="button" disabled={page === 0} onClick={() => navigate(page - 1)} className="min-h-11 rounded border border-white/15 px-3 disabled:opacity-50">Previous lines</button>
        <span role="status">Page {page + 1} of {pages}</span>
        <button type="button" disabled={page === pages - 1} onClick={() => navigate(page + 1)} className="min-h-11 rounded border border-white/15 px-3 disabled:opacity-50">Next lines</button>
      </div>}
    </div>
  );
}
