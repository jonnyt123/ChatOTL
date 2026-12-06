import { NextResponse } from 'next/server';
import { getPluginAvailability } from '@/lib/chat/plugin-availability';
import { createClient } from '@/lib/supabase/server';
import { createAdminClient } from '@/lib/supabase/admin';
import { checkRequiredProjectFiles, editProjectFile, MAX_SAVED_PROJECT_VERSIONS } from '@/lib/workspaces/project-files';
import { isProjectId } from '@/lib/workspaces/project';
import { RUN_COLUMNS, type ProjectRun, type RunStep } from '@/lib/workspaces/run-state';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

function respond(body: unknown, status = 200) {
  return NextResponse.json(body, { status, headers: { 'Cache-Control': 'private, no-store' } });
}

export async function POST(request: Request, context: { params: Promise<{ id: string }> }) {
  const { id } = await context.params;
  if (!getPluginAvailability().workspaces || !isProjectId(id)) return respond({ error: 'Workspace run not found.' }, 404);
  try {
    const supabase = await createClient();
    const { data: { user }, error: authError } = await supabase.auth.getUser();
    if (authError || !user) return respond({ error: 'Sign in to save a file revision.' }, 401);
    const raw = await request.text();
    if (raw.length > 150_000) return respond({ error: 'File revision is too large.' }, 413);
    const payload = JSON.parse(raw) as { step?: unknown; path?: unknown; content?: unknown } | null;
    if (!payload || typeof payload.step !== 'number' || !Number.isSafeInteger(payload.step) ||
        payload.step < 1 || typeof payload.path !== 'string' || typeof payload.content !== 'string') {
      return respond({ error: 'Invalid file revision.' }, 400);
    }
    const { data, error } = await supabase.from('project_workspace_runs').select('state,steps,brief,updated_at')
      .eq('id', id).eq('user_id', user.id).maybeSingle();
    if (error) throw error;
    if (!data) return respond({ error: 'Workspace run not found.' }, 404);
    if (!['review', 'limit', 'ended'].includes(data.state) || data.steps.length !== payload.step) {
      return respond({ error: 'Only the latest saved version of a closed run can be edited. Refresh before trying again.' }, 409);
    }
    if (data.steps.length >= MAX_SAVED_PROJECT_VERSIONS) {
      return respond({ error: 'This run has reached its saved version limit. Continue from a saved draft to create another run.' }, 409);
    }
    const base = data.steps.at(-1) as RunStep | undefined;
    if (!base) return respond({ error: 'Saved version not found.' }, 404);
    let files;
    try {
      files = editProjectFile(base.files ?? [], payload.path, payload.content);
    } catch {
      return respond({ error: 'No changes, unknown file, or file exceeds the workspace limits.' }, 400);
    }
    const required = data.brief.requiredFiles ?? [];
    const revision: RunStep = {
      summary: 'Manual edit: ' + payload.path,
      artifact: 'File revision saved by the workspace owner. The previous version is unchanged. This revision has not been AI reviewed or tested.',
      nextStep: 'Review and test the edited file, or continue from this draft.',
      readyForReview: false, manualRevision: true, files,
      sources: base.sources ?? [],
      ...(base.fileSources?.length ? { fileSources: base.fileSources } : {}),
      ...(required.length ? { requiredFileChecks: checkRequiredProjectFiles(required, files) } : {}),
    };
    // An append-only version and monotonic timestamp provide optimistic locking.
    // No model call, new run, quota modification, or change to approved pointers.
    const updatedAt = new Date(Math.max(Date.now(), Date.parse(data.updated_at) + 1)).toISOString();
    const { data: saved, error: writeError } = await createAdminClient().from('project_workspace_runs')
      .update({ steps: [...data.steps, revision], state: 'ended', retry_at: null, last_error: null, updated_at: updatedAt })
      .eq('id', id).eq('user_id', user.id).eq('state', data.state).eq('updated_at', data.updated_at)
      .select(RUN_COLUMNS).maybeSingle();
    if (writeError) throw writeError;
    if (!saved) return respond({ error: 'The saved version changed. Refresh before retrying.' }, 409);
    return respond({ run: saved as ProjectRun }, 201);
  } catch (error) {
    if (error instanceof SyntaxError) return respond({ error: 'Invalid file revision.' }, 400);
    return respond({ error: 'Could not save the file revision.' }, 500);
  }
}
