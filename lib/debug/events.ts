import type { DebugCode } from './diagnostics';

export const DEBUG_EVENT = 'chatotl:debug-event';
export const DEBUG_ENABLE_EVENT = 'chatotl:debug-enable';

export function emitDebugEvent(code: DebugCode, details: { attempts?: number; maxSteps?: number; requestRef?: string; status?: number } = {}) {
  if (typeof window !== 'undefined') {
    window.dispatchEvent(new CustomEvent(DEBUG_EVENT, { detail: { code, ...details } }));
  }
}
