import { timingSafeEqual } from 'node:crypto';
import { NextResponse } from 'next/server';
import { createAdminClient } from '@/lib/supabase/admin';
import { canRunWorkspaceJobs } from '@/lib/workspaces/run-state';
import { runWorkspaceStep } from '@/lib/workspaces/run-worker';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';
export const maxDuration = 60;

function authorized(request: Request, secret: string) {
  const incoming = Buffer.from(request.headers.get('authorization') ?? '');
  const expected = Buffer.from('Bearer ' + secret);
  return incoming.length === expected.length && timingSafeEqual(incoming, expected);
}

export async function GET(request: Request) {
  const secret = process.env.CRON_SECRET;
  const key = process.env.DEEPSEEK_WORKSPACE_API_KEY?.trim();
  if (!canRunWorkspaceJobs(process.env) || !secret || secret.length < 16 || !key) {
    return NextResponse.json({ error: 'Workspace runner unavailable.' }, { status: 404 });
  }
  if (!authorized(request, secret)) return NextResponse.json({ error: 'Unauthorized.' }, { status: 401 });

  try {
    const result = await runWorkspaceStep(createAdminClient(), key);
    return NextResponse.json({ processed: result === 'saved' });
  } catch {
    return NextResponse.json({ error: 'Could not process a workspace step.' }, { status: 500 });
  }
}
