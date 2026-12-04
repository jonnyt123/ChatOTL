import { NextResponse } from 'next/server';
import { getPluginAvailability } from '@/lib/chat/plugin-availability';
import { canRunWorkspaceJobs } from '@/lib/workspaces/run-state';

export const dynamic = 'force-dynamic';

export function GET() {
  return NextResponse.json({ ...getPluginAvailability(), collaborativeRuns: canRunWorkspaceJobs(process.env) }, {
    headers: { 'Cache-Control': 'no-store' },
  });
}
