'use client';

import { useEffect, useRef, useState } from 'react';
import { DEBUG_DURATION_MS, DEBUG_MAX_ENTRIES, DEBUG_STORAGE_KEY, activeDebugExpiry, classifyRequest, isDebugCode, makeReport, safeCount, safeRequestRef, type DebugEntry } from '@/lib/debug/diagnostics';
import { DEBUG_ENABLE_EVENT, DEBUG_EVENT } from '@/lib/debug/events';

export default function DeveloperConsole() {
  const [enabled, setEnabled] = useState(false);
  const [expanded, setExpanded] = useState(true);
  const [entries, setEntries] = useState<DebugEntry[]>([]);
  const [copyStatus, setCopyStatus] = useState('');
  const reportRef = useRef<HTMLTextAreaElement>(null);
  const stopRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    let expiryTimer: ReturnType<typeof setTimeout> | undefined;
    let cleanupCapture: (() => void) | undefined;
    let collecting = false;
    function add(entry: Omit<DebugEntry, 'at'>) {
      if (!collecting) return;
      setEntries(current => [...current.slice(-(DEBUG_MAX_ENTRIES - 1)), { ...entry, at: new Date().toISOString() }]);
    }
    function disable() {
      collecting = false;
      cleanupCapture?.();
      cleanupCapture = undefined;
      clearTimeout(expiryTimer);
      try { sessionStorage.removeItem(DEBUG_STORAGE_KEY); } catch { /* blocked storage */ }
      setEntries([]);
      setCopyStatus('');
      setEnabled(false);
    }
    function enable(expiry = Date.now() + DEBUG_DURATION_MS) {
      if (collecting) { setExpanded(true); return; }
      collecting = true;
      try { sessionStorage.setItem(DEBUG_STORAGE_KEY, String(expiry)); } catch { /* this page only */ }
      setEnabled(true);
      setExpanded(true);
      expiryTimer = setTimeout(disable, Math.max(0, expiry - Date.now()));
      const original = window.fetch;
      const wrapped: typeof fetch = async function (input, init) {
        const target = classifyRequest(input, window.location.origin, init);
        try {
          const response = await original.call(window, input, init);
          if (target && !response.ok) add({ code: 'HTTP_ERROR', ...target, status: response.status, requestRef: safeRequestRef(response.headers.get('x-vercel-id')) });
          return response;
        } catch (error) {
          if (target && !(error instanceof DOMException && error.name === 'AbortError')) add({ code: 'NETWORK_ERROR', ...target });
          throw error;
        }
      };
      window.fetch = wrapped;
      const browserError = () => add({ code: 'BROWSER_ERROR' });
      const rejection = () => add({ code: 'UNHANDLED_REJECTION' });
      const applicationEvent = (event: Event) => {
        const detail = (event as CustomEvent).detail;
        if (!detail || !isDebugCode(detail.code)) return;
        const attempts = safeCount(detail.attempts);
        const maxSteps = safeCount(detail.maxSteps);
        const requestRef = safeRequestRef(detail.requestRef);
        const status = typeof detail.status === 'number' && Number.isInteger(detail.status) && detail.status >= 400 && detail.status <= 599 ? detail.status : undefined;
        add({ code: detail.code, ...(attempts !== undefined ? { attempts } : {}), ...(maxSteps !== undefined ? { maxSteps } : {}), ...(requestRef ? { requestRef } : {}), ...(status !== undefined ? { status } : {}) });
      };
      window.addEventListener('error', browserError);
      window.addEventListener('unhandledrejection', rejection);
      window.addEventListener(DEBUG_EVENT, applicationEvent);
      cleanupCapture = () => {
        if (window.fetch === wrapped) window.fetch = original;
        window.removeEventListener('error', browserError);
        window.removeEventListener('unhandledrejection', rejection);
        window.removeEventListener(DEBUG_EVENT, applicationEvent);
      };
    }
    const activate = () => enable();
    window.addEventListener(DEBUG_ENABLE_EVENT, activate);
    stopRef.current = disable;
    let saved: number | null = null;
    try { saved = activeDebugExpiry(sessionStorage.getItem(DEBUG_STORAGE_KEY)); } catch { /* blocked storage */ }
    const url = new URL(window.location.href);
    if (url.searchParams.get('debug') === '1') {
      const expiry = saved ?? Date.now() + DEBUG_DURATION_MS;
      try { sessionStorage.setItem(DEBUG_STORAGE_KEY, String(expiry)); } catch { /* blocked storage */ }
      url.searchParams.delete('debug');
      window.history.replaceState(window.history.state, '', url);
      // Defer initial React state updates out of the effect body.
      queueMicrotask(() => { if (!disposed) enable(expiry); });
    } else if (saved) {
      queueMicrotask(() => { if (!disposed) enable(saved); });
    }
    let disposed = false;
    return () => {
      disposed = true;
      collecting = false;
      clearTimeout(expiryTimer);
      cleanupCapture?.();
      window.removeEventListener(DEBUG_ENABLE_EVENT, activate);
      stopRef.current = null;
    };
  }, []);

  async function copyReport() {
    const report = makeReport(entries);
    try {
      await navigator.clipboard.writeText(report);
      setCopyStatus('Copied. Paste the report into ChatGPT.');
    } catch {
      setCopyStatus('Clipboard unavailable. Select and copy the report below.');
      reportRef.current?.focus();
      reportRef.current?.select();
    }
  }

  if (!enabled) return null;
  return (
    <aside aria-label="Developer debugging console" className="fixed bottom-[max(4.5rem,env(safe-area-inset-bottom))] right-3 z-[100] w-[min(24rem,calc(100vw-1.5rem))] rounded-xl border border-teal-400/40 bg-[#101522] text-slate-100 shadow-2xl">
      <div className="flex items-center justify-between gap-2 p-3">
        <button type="button" aria-expanded={expanded} onClick={() => setExpanded(!expanded)} className="text-left text-sm font-semibold text-teal-200">
          Developer console · {entries.length}
        </button>
        <button type="button" onClick={() => stopRef.current?.()} className="rounded-lg border border-white/15 px-2 py-1 text-xs">Disable debug</button>
      </div>
      {expanded && <div className="space-y-3 border-t border-white/10 p-3">
        <p className="text-xs text-slate-300">Temporary, local to this tab for 30 minutes. No chat contents or credentials. Reloading clears captured entries.</p>
        <div className="flex flex-wrap gap-2">
          <button type="button" onClick={() => void copyReport()} className="rounded-lg bg-teal-200 px-3 py-2 text-xs font-semibold text-slate-950">Copy debug report</button>
          <button type="button" onClick={() => { setEntries([]); setCopyStatus(''); }} className="rounded-lg border border-white/15 px-3 py-2 text-xs">Clear entries</button>
          <button type="button" onClick={() => setExpanded(false)} className="rounded-lg border border-white/15 px-3 py-2 text-xs">Minimize</button>
        </div>
        <p role="status" className="text-xs text-teal-200">{copyStatus}</p>
        <textarea ref={reportRef} aria-label="Debug report" readOnly value={makeReport(entries)}
          className="h-40 max-h-[35vh] w-full resize-y rounded-lg border border-white/10 bg-[#080b12] p-2 font-mono text-xs text-slate-200" />
      </div>}
    </aside>
  );
}
