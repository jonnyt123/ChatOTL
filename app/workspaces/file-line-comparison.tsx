'use client';

import { useEffect, useMemo, useRef, useState } from 'react';
import { compareFileLines } from '@/lib/workspaces/line-diff';
import { compactDiffLines, changedDiffPages, findDiffMatches, diffChangeGroups, nextDiffChange, findDiffLine } from '@/lib/workspaces/line-diff-view';

const PAGE_SIZE = 200;

export default function FileLineComparison({ previous, current }: { previous: string; current: string }) {
  const result = useMemo(() => compareFileLines(previous, current), [previous, current]);
  const [requestedPage, setPage] = useState(0);
  const [compact, setCompact] = useState(false);
  const [wrap, setWrap] = useState(false);
  const [query, setQuery] = useState('');
  const [changedOnly, setChangedOnly] = useState(false);
  const [lineSide, setLineSide] = useState<'before' | 'after'>('after');
  const [lineInput, setLineInput] = useState('');
  const [lineMessage, setLineMessage] = useState('');
  const [selectedRow, setSelectedRow] = useState<number | null>(null);
  const viewport = useRef<HTMLDivElement>(null);
  const rows = useMemo(() => compact ? compactDiffLines(result.lines) : result.lines, [compact, result.lines]);
  function navigate(next: number) {
    setSelectedRow(null);
    setLineMessage('');
    setPage(next);
    if (viewport.current) { viewport.current.scrollTop = 0; viewport.current.scrollLeft = 0; }
  }
  const matches = useMemo(() => findDiffMatches(rows, query, changedOnly), [rows, query, changedOnly]);
  const matchIndex = selectedRow === null ? -1 : matches.indexOf(selectedRow);
  function moveMatch(direction: number) {
    if (!matches.length) return;
    const next = matchIndex < 0 ? (direction > 0 ? 0 : matches.length - 1) : (matchIndex + direction + matches.length) % matches.length;
    const row = matches[next];
    navigate(Math.floor(row / PAGE_SIZE));
    setSelectedRow(row);
  }
  useEffect(() => {
    if (selectedRow === null) return;
    const container = viewport.current;
    const row = container?.querySelector<HTMLElement>('[data-diff-row="' + selectedRow + '"]');
    if (container && row) {
      const top = row.getBoundingClientRect().top - container.getBoundingClientRect().top + container.scrollTop;
      container.scrollTop = Math.max(0, top - 12);
    }
  }, [selectedRow, compact]);
  const groups = useMemo(() => diffChangeGroups(rows), [rows]);
  const groupIndex = selectedRow === null ? -1 : groups.findIndex(group => selectedRow >= group.start && selectedRow <= group.end);
  function moveChange(direction: -1 | 1) {
    // With no active selection, start from the current page rather than the whole file.
    const anchor = selectedRow ?? (direction === 1 ? offset - 1 : offset + PAGE_SIZE);
    const row = nextDiffChange(groups, anchor, direction);
    if (row === null) return;
    navigate(Math.floor(row / PAGE_SIZE));
    setSelectedRow(row);
  }
  function jumpLine() {
    let target = findDiffLine(rows, lineSide, lineInput);
    let expanded = false;
    if (target === null && compact) {
      target = findDiffLine(result.lines, lineSide, lineInput);
      if (target !== null) { setCompact(false); expanded = true; }
    }
    if (target === null) {
      setLineMessage('Enter a line number that exists in the selected version.');
      return;
    }
    navigate(Math.floor(target / PAGE_SIZE));
    setSelectedRow(target);
    setLineMessage((lineSide === 'before' ? 'Previous' : 'Saved') + ' line ' + Number(lineInput.trim()) + (expanded ? ' · unchanged sections shown' : ''));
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
      <div className="space-y-1">
        <label className="block text-xs text-slate-200">
          Find in comparison
          <input type="search" value={query} maxLength={200} onChange={event => { setQuery(event.target.value); setSelectedRow(null); }}
            onKeyDown={event => { if (event.key === 'Enter' && !event.nativeEvent.isComposing) { event.preventDefault(); moveMatch(event.shiftKey ? -1 : 1); } }}
            className="mt-1 block min-h-11 w-full min-w-0 rounded-md border border-white/15 bg-slate-950 px-2 text-base" />
        </label>
        {query.trim() && <div className="flex flex-wrap items-center gap-2 text-xs">
          <label className="flex min-h-11 cursor-pointer items-center gap-2 text-slate-200">
            <input type="checkbox" checked={changedOnly} onChange={event => { setChangedOnly(event.target.checked); setSelectedRow(null); }} className="h-4 w-4 accent-teal-300" />
            Changed lines only
          </label>
          <button type="button" disabled={!matches.length} onClick={() => moveMatch(-1)} className="min-h-11 rounded border border-white/15 px-3 disabled:opacity-50">Previous match</button>
          <button type="button" disabled={!matches.length} onClick={() => moveMatch(1)} className="min-h-11 rounded border border-white/15 px-3 disabled:opacity-50">Next match</button>
          <span role="status">{matches.length === 0 ? 'No matching lines' : matchIndex < 0 ? matches.length + ' matching lines' : 'Match ' + (matchIndex + 1) + ' of ' + matches.length}</span>
          {compact && <span className="text-slate-400">Hidden unchanged lines are excluded.</span>}
        </div>}
      </div>
      <div role="group" aria-label="Go to file line" className="space-y-1">
        <div className="flex flex-wrap items-end gap-2">
          <label className="text-xs text-slate-200">
            Version
            <select value={lineSide} onChange={event => { setLineSide(event.target.value === 'before' ? 'before' : 'after'); setLineMessage(''); }}
              className="mt-1 block min-h-11 rounded-md border border-white/15 bg-slate-950 px-2 text-base">
              <option value="after">Saved</option>
              <option value="before">Previous</option>
            </select>
          </label>
          <label className="min-w-0 flex-1 text-xs text-slate-200">
            Line number
            <input type="text" inputMode="numeric" pattern="[0-9]*" value={lineInput} maxLength={16}
              onChange={event => { setLineInput(event.target.value); setLineMessage(''); }}
              onKeyDown={event => { if (event.key === 'Enter' && !event.nativeEvent.isComposing) { event.preventDefault(); jumpLine(); } }}
              className="mt-1 block min-h-11 w-full rounded-md border border-white/15 bg-slate-950 px-2 text-base" />
          </label>
          <button type="button" onClick={jumpLine} disabled={!lineInput.trim()} className="min-h-11 rounded border border-white/15 px-3 text-xs disabled:opacity-50">Go to line</button>
        </div>
        {lineMessage && <p role="status" className="text-xs text-slate-300">{lineMessage}</p>}
      </div>
      {groups.length > 0 && <div role="group" aria-label="Navigate changes" className="flex flex-wrap items-center gap-2 text-xs text-slate-200">
        <button type="button" onClick={() => moveChange(-1)} className="min-h-11 rounded border border-white/15 px-3">Previous change</button>
        <button type="button" onClick={() => moveChange(1)} className="min-h-11 rounded border border-white/15 px-3">Next change</button>
        <span role="status">{groupIndex < 0 ? groups.length + (groups.length === 1 ? ' change group' : ' change groups') : 'Change ' + (groupIndex + 1) + ' of ' + groups.length}</span>
      </div>}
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
          <div key={offset + index} data-diff-row={offset + index} className={'flex gap-2 px-2 py-1 ' + (selectedRow === offset + index ? 'outline outline-2 -outline-offset-2 outline-teal-300 ' : '') + (wrap ? 'min-w-0 ' : 'min-w-max ') + (line.kind === 'added' ? 'bg-emerald-400/10 text-emerald-200' : line.kind === 'removed' ? 'bg-red-400/10 text-red-200' : 'text-slate-300')}>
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
