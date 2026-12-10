'use client';

import { useId, useMemo, useState } from 'react';
import FileLineComparison from './file-line-comparison';
import { Copy, Download, FileText, Pencil, Eye } from 'lucide-react';
import { buildSafeHtmlPreview } from '@/lib/workspaces/html-preview';
import { selectProjectFiles, planProjectFileCopy, applyProjectFileOperation, projectFileCapacity, type ProjectFile, type ProjectFileOperation } from '@/lib/workspaces/project-files';

import { reviewFiles, reviewCounts, filterReviewFiles, reviewEmptyMessage, contentSearchSummary, type ReviewFilter, type ReviewSearchScope } from '@/lib/workspaces/file-review';

export default function ProjectFileReview({ current, previous, onSave }: { current: ProjectFile[]; previous?: ProjectFile[]; onSave?: (operation: ProjectFileOperation) => Promise<void> }) {
  const title = useId();
  const [selectedPath, setSelectedPath] = useState<string | null>(null);
  const [importOpen, setImportOpen] = useState(false);
  const [importFiles, setImportFiles] = useState<ProjectFile[]>([]);
  const [importError, setImportError] = useState('');
  const [readingImport, setReadingImport] = useState(false);
  const [exportPaths, setExportPaths] = useState<string[]>([]);
  const [exporting, setExporting] = useState(false);
  const [exportNotice, setExportNotice] = useState('');
  const [showPrevious, setShowPrevious] = useState(false);
  const [comparisonPath, setComparisonPath] = useState<string | null>(null);
  const [query, setQuery] = useState('');
  const [searchScope, setSearchScope] = useState<ReviewSearchScope>('path');
  const [changeFilter, setChangeFilter] = useState<ReviewFilter>('all');
  const [notice, setNotice] = useState('');
  const [editing, setEditing] = useState<{ path: string; content: string } | null>(null);
  const [saving, setSaving] = useState(false);
  const [fileAction, setFileAction] = useState<{ action: 'create' | 'rename' | 'delete' | 'duplicate' | 'restore' | 'revert'; path: string; newPath: string; content?: string } | null>(null);
  const [htmlPreview, setHtmlPreview] = useState<{ path: string; source: string; previous: boolean; html: string } | null>(null);
  async function saveRevision() {
    if (!editing || !onSave || saving) return;
    setSaving(true);
    setNotice('');
    try { await onSave({ action: 'edit', path: editing.path, content: editing.content }); setEditing(null); }
    catch (error) { setNotice(error instanceof Error ? error.message : 'Could not save the revision.'); }
    finally { setSaving(false); }
  }

  async function submitFileAction() {
    if (!fileAction || !onSave || saving) return;
    setSaving(true); setNotice('');
    try {
      const { action, path, newPath, content } = fileAction;
      const operation: ProjectFileOperation = action === 'duplicate' || action === 'restore' ? planProjectFileCopy(current, { path, content: content ?? '' }, newPath) : action === 'revert' ? { action: 'edit', path, content: content ?? '' } : action === 'create' ? { action, path: newPath.trim(), content: content ?? '' } : action === 'rename' ? { action, path, newPath: newPath.trim() } : { action, path };
      applyProjectFileOperation(current, operation);
      await onSave(operation);
      setFileAction(null);
    } catch (error) { setNotice(error instanceof Error ? error.message : 'Could not save file operation.'); }
    finally { setSaving(false); }
  }

  async function prepareImport(selected: File[]) {
    setImportFiles([]); setImportError(''); setReadingImport(true);
    try {
      const capacity = projectFileCapacity(current);
      if (!selected.length || selected.length > capacity.remainingFiles ||
        selected.some(file => file.size > capacity.maxFileBytes) ||
        selected.reduce((sum, file) => sum + file.size, 0) > capacity.remainingBytes) throw new Error('Selected files exceed remaining workspace capacity.');
      const decoder = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });
      const files = await Promise.all(selected.map(async file => {
        const bytes = await file.arrayBuffer();
        try { return { path: file.name, content: decoder.decode(bytes) }; }
        catch { throw new Error('Selected files must contain valid UTF-8 text.'); }
      }));
      applyProjectFileOperation(current, { action: 'import', files });
      setImportFiles(files);
    } catch (error) { setImportError(error instanceof Error ? error.message : 'Could not read UTF-8 text files.'); }
    finally { setReadingImport(false); }
  }
  async function submitImport() {
    if (!onSave || saving || readingImport || !importFiles.length) return;
    setSaving(true); setImportError('');
    try {
      const operation: ProjectFileOperation = { action: 'import', files: importFiles };
      applyProjectFileOperation(current, operation);
      await onSave(operation);
      setImportFiles([]); setImportOpen(false);
    } catch (error) { setImportError(error instanceof Error ? error.message : 'Could not import the selected files.'); }
    finally { setSaving(false); }
  }
  const files = useMemo(() => reviewFiles(current, previous), [current, previous]);
  const capacity = projectFileCapacity(current);
  const editingBytes = new TextEncoder().encode(editing?.content ?? '').byteLength;
  const existingBytes = new TextEncoder().encode(current.find(file => file.path === editing?.path)?.content ?? '').byteLength;
  const editBudget = Math.min(capacity.maxFileBytes, capacity.remainingBytes + existingBytes);
  const initialBytes = new TextEncoder().encode(fileAction?.content ?? '').byteLength;
  const creationTooLarge = fileAction?.action === 'create' && (initialBytes > capacity.maxFileBytes || initialBytes > capacity.remainingBytes || capacity.remainingFiles < 1);
  const hasBaseline = previous !== undefined;
  const counts = reviewCounts(files);
  const scope = searchScope === 'previous' && !hasBaseline ? 'path' : searchScope;
  const filtered = useMemo(() => filterReviewFiles(files, query, changeFilter, hasBaseline, scope), [files, query, changeFilter, hasBaseline, scope]);
  const savedPaths = new Set(current.map(file => file.path));
  const selectedExportPaths = exportPaths.filter(path => savedPaths.has(path));
  const visibleSavedPaths = filtered.filter(file => file.content !== undefined).map(file => file.path);
  async function downloadSelectedFiles() {
    if (exporting || !selectedExportPaths.length) return;
    setExporting(true); setExportNotice('');
    try {
      const selected = selectProjectFiles(current, selectedExportPaths);
      const { zipSync, strToU8 } = await import('fflate');
      const entries = Object.fromEntries(selected.map(file => ['project/' + file.path, strToU8(file.content)]));
      const bytes = Uint8Array.from(zipSync(entries, { level: 6 })).buffer;
      const url = URL.createObjectURL(new Blob([bytes], { type: 'application/zip' }));
      const link = document.createElement('a');
      link.href = url; link.download = 'chatotl-selected-files.zip'; link.rel = 'noopener';
      document.body.appendChild(link);
      link.click(); link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 10_000);
      setExportNotice('ZIP download requested for ' + selected.length + (selected.length === 1 ? ' saved file.' : ' saved files.'));
    } catch (error) { setExportNotice(error instanceof Error ? error.message : 'Could not export selected files.'); }
    finally { setExporting(false); }
  }
  const summaries = useMemo(() => new Map(filtered.map(file => [file.path, contentSearchSummary(file, query, scope, hasBaseline)])), [filtered, query, scope, hasBaseline]);
  const file = filtered.find(({ path }) => path === selectedPath) ??
    filtered.find(({ change }) => change === 'Added' || change === 'Updated') ?? filtered[0];
  const previousVisible = file?.change === 'Removed' || ((showPrevious || (scope === 'previous' && !!query.trim())) && file?.change === 'Updated');
  const visibleContent = previousVisible ? file?.previous : file?.content;
  const comparing = file?.change === 'Updated' && comparisonPath === file.path && !previousVisible && !editing && !fileAction;
  const canPreview = !!file && /\.html?$/i.test(file.path) && typeof visibleContent === 'string';
  const previewOpen = !!htmlPreview && htmlPreview.path === file?.path && htmlPreview.source === visibleContent && htmlPreview.previous === previousVisible;
  function togglePreview() {
    if (previewOpen) { setHtmlPreview(null); return; }
    if (!file || typeof visibleContent !== 'string') return;
    setHtmlPreview({ path: file.path, source: visibleContent, previous: previousVisible, html: buildSafeHtmlPreview(file.path, visibleContent, previousVisible ? previous ?? [] : current, document) });
  }
  async function copyFile() {
    if (visibleContent === undefined) return;
    try {
      await navigator.clipboard.writeText(visibleContent);
      setNotice('File copied.');
    } catch {
      setNotice('Clipboard unavailable. Select and copy the file text instead.');
    }
  }
  function downloadFile() {
    if (!file || visibleContent === undefined) return;
    const url = URL.createObjectURL(new Blob([visibleContent], { type: 'application/octet-stream' }));
    const link = document.createElement('a');
    const filename = file.path.split('/').at(-1) || 'project-file.txt';
    link.href = url;
    link.download = previousVisible ? 'previous-' + filename : filename;
    link.rel = 'noopener';
    document.body.appendChild(link);
    link.click();
    link.remove();
    // Give mobile browsers time to consume the object URL before revocation.
    setTimeout(() => URL.revokeObjectURL(url), 10_000);
    setNotice('File download requested.');
  }

  return (
    <section aria-labelledby={title} className="mt-4 min-w-0 rounded-xl border border-white/10 bg-black/20 p-3">
      <h4 id={title} className="mb-3 text-sm font-semibold">Project files <span className="font-normal text-slate-400">({files.length})</span></h4>
      <div aria-label="Saved project capacity" className="mb-3 space-y-1 text-xs text-slate-300">
        <p>{capacity.filesUsed} of {capacity.maxFiles} saved files · {capacity.remainingFiles} file slots remaining</p>
        <p>{capacity.bytesUsed.toLocaleString('en-US')} of {capacity.maxTotalBytes.toLocaleString('en-US')} bytes · {capacity.remainingBytes.toLocaleString('en-US')} bytes remaining</p>
        <progress aria-label="Saved project bytes used" value={Math.min(capacity.bytesUsed, capacity.maxTotalBytes)} max={capacity.maxTotalBytes} className="h-1.5 w-full accent-teal-300" />
        <p className="text-slate-400">Maximum {capacity.maxFileBytes.toLocaleString('en-US')} bytes per file. Removed files do not count toward the saved snapshot.</p>
      </div>
      {onSave && !editing && !fileAction && !importOpen && <button type="button" disabled={capacity.remainingFiles < 1} onClick={() => { setImportError(''); setImportFiles([]); setImportOpen(true); }} className="mb-3 mr-2 min-h-11 rounded-md border border-white/15 px-3 text-xs text-teal-200 disabled:opacity-50">Import text files</button>}
      {importOpen && <div role="region" aria-label="Import project text files" className="mb-3 min-w-0 space-y-3 rounded-lg border border-white/15 p-3">
        <p className="text-sm text-slate-200">Import UTF-8 text files into the project root in one saved revision. Existing files will not be overwritten.</p>
        <label className="block space-y-1 text-xs text-slate-300">Choose text files
          <input type="file" multiple disabled={saving || readingImport} onChange={event => { const selected = Array.from(event.currentTarget.files ?? []); event.currentTarget.value = ''; void prepareImport(selected); }} className="block min-h-11 w-full min-w-0 rounded-md border border-white/15 p-2 text-sm file:mr-2 file:rounded file:border-0 file:bg-teal-200 file:px-2 file:py-1 file:text-slate-950" />
        </label>
        {readingImport && <p role="status" className="text-xs">Reading selected files…</p>}
        {importFiles.length > 0 && <ul aria-label="Files ready to import" className="space-y-1 text-xs text-slate-200">{importFiles.map(file => <li key={file.path} className="break-all font-mono">{file.path} · {new TextEncoder().encode(file.content).byteLength} bytes</li>)}</ul>}
        {importError && <p role="alert" className="text-xs text-red-200">{importError}</p>}
        <div className="flex flex-wrap gap-2">
          <button type="button" disabled={saving || readingImport || !importFiles.length} onClick={() => void submitImport()} className="min-h-11 rounded-md bg-teal-200 px-3 text-xs font-semibold text-slate-950 disabled:opacity-50">Save imported files</button>
          <button type="button" disabled={saving || readingImport} onClick={() => { setImportOpen(false); setImportFiles([]); setImportError(''); }} className="min-h-11 rounded-md border border-white/15 px-3 text-xs">Cancel import</button>
        </div>
      </div>}
      {onSave && !editing && !fileAction && !importOpen && <button type="button" onClick={() => { setNotice(''); setFileAction({ action: 'create', path: '', newPath: '' }); }} disabled={capacity.remainingFiles < 1} className="mb-3 min-h-11 rounded-md border border-white/15 px-3 text-xs text-teal-200 disabled:opacity-50">New file</button>}
      {fileAction && <div className="mb-3 space-y-2 rounded-lg border border-white/15 p-3">
        <p className="text-sm text-slate-200">{fileAction.action === 'delete' ? 'Delete ' + fileAction.path + '? Previous versions retain this file.' : fileAction.action === 'rename' ? 'Rename ' + fileAction.path : fileAction.action === 'duplicate' ? 'Duplicate ' + fileAction.path + ' into a new saved file.' : fileAction.action === 'restore' ? 'Restore ' + fileAction.path + ' into a new saved version. Other files stay unchanged.' : fileAction.action === 'revert' ? 'Restore the previous contents of ' + fileAction.path + ' in a new saved version. Other files stay unchanged.' : 'Create a text file with optional initial contents'}</p>
        {fileAction.action !== 'delete' && fileAction.action !== 'restore' && fileAction.action !== 'revert' && <label className="block space-y-1 text-xs text-slate-300">File path
          <input value={fileAction.newPath} disabled={saving} maxLength={160} onChange={event => setFileAction({ ...fileAction, newPath: event.target.value })} className="w-full min-h-11 rounded-md border border-white/15 bg-slate-950 p-2 font-mono text-base" />
        </label>}
        {fileAction.action === 'create' && <div className="space-y-2">
          <label className="block space-y-1 text-xs text-slate-300">Initial file contents (optional)
            <textarea aria-label="Initial file contents (optional)" value={fileAction.content ?? ''} disabled={saving} rows={6} maxLength={24_000}
              onChange={event => setFileAction({ ...fileAction, content: event.target.value })} className="w-full min-w-0 resize-y rounded-md border border-white/15 bg-slate-950 p-2 font-mono text-base" />
          </label>
          <p role="status" className={creationTooLarge ? 'text-xs text-red-200' : 'text-xs text-slate-300'}>{initialBytes.toLocaleString('en-US')} of {Math.min(capacity.maxFileBytes, capacity.remainingBytes).toLocaleString('en-US')} available bytes{creationTooLarge ? ' · exceeds available capacity' : ''}</p>
        </div>}
        <div className="flex flex-wrap gap-2">
          <button type="button" disabled={saving || creationTooLarge || (fileAction.action !== 'delete' && !fileAction.newPath.trim())} onClick={() => void submitFileAction()} className="min-h-10 rounded-md bg-teal-200 px-3 text-xs font-semibold text-slate-950 disabled:opacity-50">{saving ? 'Saving…' : fileAction.action === 'delete' ? 'Confirm delete' : fileAction.action === 'rename' ? 'Confirm rename' : fileAction.action === 'duplicate' ? 'Confirm duplicate' : fileAction.action === 'restore' ? 'Confirm file restore' : fileAction.action === 'revert' ? 'Confirm previous contents' : 'Create file'}</button>
          <button type="button" disabled={saving} onClick={() => { setFileAction(null); setNotice(''); }} className="min-h-10 rounded-md border border-white/15 px-3 text-xs">Cancel file action</button>
        </div>
        {notice && <p role="alert" className="text-xs text-red-200">{notice}</p>}
      </div>}
      {files.length > 0 && (
        <div className="mb-3 flex min-w-0 flex-wrap items-center gap-2">
          <input type="search" disabled={!!editing || !!fileAction || importOpen} aria-label="Filter project files" placeholder={scope === 'path' ? 'Find a file…' : 'Find text in files…'} value={query} maxLength={200}
            onChange={(event) => { setQuery(event.target.value); setComparisonPath(null); setShowPrevious(false); setNotice(''); setHtmlPreview(null); }}
            className="min-w-0 flex-1 min-h-11 rounded-lg border border-white/15 bg-slate-950 px-3 py-2 text-base text-slate-100" />
          <label className="flex min-w-0 flex-wrap items-center gap-2 text-xs text-slate-300">Search in
            <select aria-label="Project file search scope" value={scope} disabled={!!editing || !!fileAction || importOpen}
              onChange={event => { setSearchScope(event.target.value as ReviewSearchScope); setComparisonPath(null); setShowPrevious(false); setHtmlPreview(null); setNotice(''); }}
              className="min-h-11 min-w-0 max-w-full rounded-md border border-white/15 bg-slate-950 px-2 text-base text-slate-200">
              <option value="path">File names</option>
              <option value="saved">Saved contents</option>
              {hasBaseline && <option value="previous">Previous contents</option>}
            </select>
          </label>
          {query && <button type="button" disabled={!!editing || !!fileAction || importOpen} onClick={() => { setQuery(''); setComparisonPath(null); setShowPrevious(false); setNotice(''); setHtmlPreview(null); }}
            className="rounded-md border border-white/15 px-3 py-2 text-xs">Clear search</button>}
        </div>
      )}

      {!hasBaseline && query.trim() && <p role="status" className="mb-2 text-xs text-slate-300">Showing {filtered.length} of {files.length} files</p>}
      {scope !== 'path' && query.trim() && <p className="mb-2 text-xs text-slate-400">Matches are counted by line in the selected snapshot. Clear search to return to ordinary file review.</p>}
      {hasBaseline && files.length > 0 && (
        <div className="mb-3 flex min-w-0 flex-wrap items-center gap-2 text-xs text-slate-300">
          <label className="flex min-w-0 items-center gap-2">
            Changes
            <select aria-label="Filter by file change" value={changeFilter} disabled={!!editing || !!fileAction || importOpen}
              onChange={event => { setChangeFilter(event.target.value as ReviewFilter); setComparisonPath(null); setShowPrevious(false); setHtmlPreview(null); setNotice(''); }}
              className="min-h-10 min-w-0 rounded-md border border-white/15 bg-slate-950 px-2 text-sm text-slate-200">
              <option value="all">All ({files.length})</option>
              <option value="changed">Changed ({counts.Added + counts.Updated + counts.Removed})</option>
              <option value="Added">Added ({counts.Added})</option>
              <option value="Updated">Updated ({counts.Updated})</option>
              <option value="Removed">Removed ({counts.Removed})</option>
              <option value="unchanged">Unchanged ({counts.unchanged})</option>
            </select>
          </label>
          <span role="status" aria-live="polite">Showing {filtered.length} of {files.length} files</span>
        </div>
      )}
      {current.length > 0 && !editing && !fileAction && !importOpen && <details className="mb-3 min-w-0 rounded-lg border border-white/10 p-3">
        <summary className="cursor-pointer text-sm font-medium text-teal-200">Export selected saved files</summary>
        <div className="mt-2 space-y-2">
          <p className="text-xs text-slate-300">Choose files from this saved version. The ZIP contains only the selected file paths and contents, without project review notes or previous files.</p>
          <div className="flex flex-wrap gap-2">
            <button type="button" disabled={exporting || !visibleSavedPaths.length} onClick={() => { setExportPaths([...new Set([...selectedExportPaths, ...visibleSavedPaths])]); setExportNotice(''); }} className="min-h-11 rounded-md border border-white/15 px-3 text-xs disabled:opacity-50">Select visible saved files</button>
            <button type="button" disabled={exporting || !selectedExportPaths.length} onClick={() => { setExportPaths([]); setExportNotice(''); }} className="min-h-11 rounded-md border border-white/15 px-3 text-xs disabled:opacity-50">Clear export selection</button>
          </div>
          <fieldset disabled={exporting} className="max-h-48 min-w-0 space-y-1 overflow-auto">
            <legend className="text-xs text-slate-300">Saved files to export</legend>
            {current.map(file => <label key={file.path} className="flex min-h-11 items-center gap-2 rounded-md px-2 text-xs text-slate-200 hover:bg-white/5">
              <input type="checkbox" checked={selectedExportPaths.includes(file.path)} onChange={event => {
                setExportPaths(event.target.checked ? [...selectedExportPaths, file.path] : selectedExportPaths.filter(path => path !== file.path)); setExportNotice('');
              }} className="size-5 shrink-0 accent-teal-300" />
              <span className="min-w-0 break-all font-mono">{file.path}</span>
            </label>)}
          </fieldset>
          <p role="status" className="text-xs text-slate-300">{selectedExportPaths.length} of {current.length} saved files selected</p>
          <button type="button" disabled={exporting || !selectedExportPaths.length} onClick={() => void downloadSelectedFiles()} className="inline-flex min-h-11 items-center gap-2 rounded-md bg-teal-200 px-3 text-xs font-semibold text-slate-950 disabled:opacity-50"><Download size={14} aria-hidden="true" />{exporting ? 'Preparing ZIP…' : 'Download selected ZIP'}</button>
          {exportNotice && <p role="status" className="text-xs text-slate-300">{exportNotice}</p>}
        </div>
      </details>}
      {file ? (
        <div className="grid gap-3 sm:grid-cols-[minmax(0,12rem)_minmax(0,1fr)]">
          <ul aria-label="Project files" className="max-h-44 min-w-0 space-y-1 overflow-auto sm:max-h-80">
            {filtered.map(({ path, change }) => (
              <li key={path}>
                <button type="button" disabled={!!editing || !!fileAction || importOpen} aria-pressed={file.path === path} onClick={() => {
                  setSelectedPath(path);
                  setComparisonPath(null);
                  setHtmlPreview(null);
                  setShowPrevious(false);
                  setNotice('');
                }} className="flex w-full items-start gap-2 rounded-md border border-transparent px-2 py-1.5 text-left text-sm text-slate-200 hover:bg-white/5 focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-teal-300 aria-pressed:border-teal-400/30 aria-pressed:bg-teal-400/10">
                  <FileText size={14} aria-hidden="true" className="mt-0.5 shrink-0 text-slate-400" />
                  <span className="min-w-0 flex-1">
                    <span className="block break-all font-mono text-xs">{path}</span>
                    {change && <span className="block text-xs text-slate-300">{change}</span>}
                    {summaries.get(path) && <span aria-hidden="true" className="block text-xs text-teal-200">{summaries.get(path)!.count} matching {summaries.get(path)!.count === 1 ? 'line' : 'lines'} · first at {summaries.get(path)!.firstLine}</span>}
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
              {file.change === 'Updated' && !editing && !fileAction && !importOpen && !(scope === 'previous' && query.trim()) && (
                <button type="button" onClick={() => { setShowPrevious((current) => !current); setComparisonPath(null); setNotice(''); setHtmlPreview(null); }}
                  className="rounded-md border border-white/15 px-2 py-1 text-xs font-medium text-teal-200 hover:bg-white/5">
                  {previousVisible ? 'Show saved version' : 'Show previous version'}
                </button>
              )}
            </div>
            {!editing && !fileAction && !importOpen && <div className="flex flex-wrap gap-2 border-b border-white/10 px-3 py-2">
              <button type="button" onClick={() => void copyFile()} className="inline-flex min-h-10 items-center gap-1.5 rounded-md border border-white/15 px-3 text-xs text-teal-200"><Copy size={14} aria-hidden="true" /> Copy file</button>
              <button type="button" onClick={downloadFile} className="inline-flex min-h-10 items-center gap-1.5 rounded-md border border-white/15 px-3 text-xs text-teal-200"><Download size={14} aria-hidden="true" /> Download file</button>
              {file.change === 'Updated' && !previousVisible && <button type="button" aria-pressed={comparing}
                onClick={() => { setComparisonPath(comparing ? null : file.path); setHtmlPreview(null); setNotice(''); }}
                className="min-h-10 rounded-md border border-white/15 px-3 text-xs text-teal-200">{comparing ? 'Close comparison' : 'Compare changes'}</button>}
              {canPreview && !comparing && <button type="button" onClick={togglePreview} className="inline-flex min-h-10 items-center gap-1.5 rounded-md border border-white/15 px-3 text-xs text-teal-200"><Eye size={14} aria-hidden="true" /> {previewOpen ? 'View source' : 'Preview HTML'}</button>}
              {onSave && !previousVisible && file.content !== undefined && <button type="button" onClick={() => { setEditing({ path: file.path, content: file.content! }); setComparisonPath(null); setNotice(''); setHtmlPreview(null); }} className="inline-flex min-h-10 items-center gap-1.5 rounded-md border border-white/15 px-3 text-xs text-teal-200"><Pencil size={14} aria-hidden="true" /> Edit file</button>}
              {onSave && typeof visibleContent === 'string' && <button type="button" onClick={() => { setNotice(''); setFileAction({ action: 'duplicate', path: file.path, newPath: '', content: visibleContent }); }} className="min-h-11 rounded-md border border-white/15 px-3 text-xs text-teal-200">Duplicate file</button>}
              {onSave && previousVisible && file.change === 'Updated' && typeof file.previous === 'string' && <button type="button" onClick={() => { setNotice(''); setFileAction({ action: 'revert', path: file.path, newPath: file.path, content: file.previous }); }} className="min-h-11 rounded-md border border-white/15 px-3 text-xs text-teal-200">Restore previous contents</button>}
              {onSave && file.change === 'Removed' && typeof file.previous === 'string' && <button type="button" onClick={() => { setNotice(''); setFileAction({ action: 'restore', path: file.path, newPath: file.path, content: file.previous }); }} className="min-h-11 rounded-md border border-white/15 px-3 text-xs text-teal-200">Restore removed file</button>}
              {onSave && !previousVisible && file.content !== undefined && <>
                <button type="button" onClick={() => { setNotice(''); setFileAction({ action: 'rename', path: file.path, newPath: file.path }); }} className="min-h-10 rounded-md border border-white/15 px-3 text-xs text-teal-200">Rename file</button>
                <button type="button" onClick={() => { setNotice(''); setFileAction({ action: 'delete', path: file.path, newPath: '' }); }} className="min-h-10 rounded-md border border-white/15 px-3 text-xs text-red-200">Delete file</button>
              </>}
            </div>}
            {notice && !fileAction && <p role="status" className="px-3 pt-2 text-xs text-slate-300">{notice}</p>}
            {editing ? <div className="space-y-2 p-3">
              <p className="text-xs text-slate-300">Saving creates a new version. Your previous file and review stay unchanged.</p>
              <textarea aria-label="Edit file contents" value={editing.content} disabled={saving} rows={12} maxLength={24_000}
                onChange={event => setEditing({ ...editing, content: event.target.value })} className="w-full resize-y rounded-md border border-white/15 bg-slate-950 p-2 font-mono text-base text-slate-100" />
              <p role="status" className={editingBytes > editBudget ? 'text-xs text-red-200' : 'text-xs text-slate-300'}>{editingBytes.toLocaleString('en-US')} of {editBudget.toLocaleString('en-US')} available bytes{editingBytes > editBudget ? ' · exceeds available capacity' : ''}</p>
              <div className="flex flex-wrap gap-2">
                <button type="button" disabled={saving || editing.content === file.content || editingBytes > editBudget} onClick={() => void saveRevision()} className="min-h-10 rounded-md bg-teal-200 px-3 text-xs font-semibold text-slate-950 disabled:opacity-50">{saving ? 'Saving…' : 'Save new version'}</button>
                <button type="button" disabled={saving} onClick={() => { setEditing(null); setNotice(''); }} className="min-h-10 rounded-md border border-white/15 px-3 text-xs">Cancel edit</button>
              </div>
            </div> : comparing ? <FileLineComparison key={file.path} previous={file.previous ?? ''} current={file.content ?? ''} /> : previewOpen && htmlPreview ? <div className="space-y-2 p-2">
              <p className="text-xs text-slate-300">Isolated HTML/CSS preview. Native controls work; scripts, external resources, links and submissions are disabled.</p>
              <iframe title="Isolated project preview" sandbox="" referrerPolicy="no-referrer" srcDoc={htmlPreview.html}
                className="h-80 w-full rounded-md border border-white/10 bg-white sm:h-96" />
            </div> : <pre tabIndex={0} aria-label={previousVisible ? 'Previous file contents' : 'Saved file contents'}
              className="max-h-72 overflow-auto whitespace-pre-wrap p-3 font-mono text-xs leading-relaxed text-slate-200 [overflow-wrap:anywhere]">{visibleContent}</pre>}
          </div>
        </div>
      ) : <p className="text-sm text-slate-300">{reviewEmptyMessage(query, changeFilter, hasBaseline)}</p>}
    </section>
  );
}
