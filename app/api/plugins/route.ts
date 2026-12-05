import { NextResponse } from 'next/server';
import { getPluginAvailability } from '@/lib/chat/plugin-availability';
import { getWorkspaceRuntimeReadiness } from '@/lib/workspaces/runtime-readiness.mjs';

export const dynamic = 'force-dynamic';

let lastWarning: string | undefined;

export function GET() {
  const readiness = getWorkspaceRuntimeReadiness(process.env);
  // Report inconsistent rollout configuration to server logs only. Deduplicate
  // per runtime instance; the public endpoint returns capabilities, not key metadata.
  if (process.env.VERCEL_ENV === 'production' &&
      ((readiness.workspaceFlag && !readiness.workspaces) ||
       (readiness.runnerFlag && !readiness.collaborativeRuns) ||
       (readiness.workflowFlag && !readiness.backgroundRuns))) {
    const warning = JSON.stringify(readiness);
    if (warning !== lastWarning) {
      console.warn('Workspace runtime readiness mismatch', warning);
      lastWarning = warning;
    }
  } else {
    lastWarning = undefined;
  }
  return NextResponse.json({
    ...getPluginAvailability(),
    collaborativeRuns: readiness.collaborativeRuns,
    backgroundRuns: readiness.backgroundRuns,
  }, { headers: { 'Cache-Control': 'no-store' } });
}
