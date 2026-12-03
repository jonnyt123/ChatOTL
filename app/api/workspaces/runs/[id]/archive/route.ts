import { NextResponse } from 'next/server';
import { zipSync, strToU8 } from 'fflate';
import { getPluginAvailability } from '@/lib/chat/plugin-availability';
import { createClient } from '@/lib/supabase/server';
import { mergeProjectFiles } from '@/lib/workspaces/project-files';
import { isProjectId } from '@/lib/workspaces/project';
import type { ProjectBrief } from '@/lib/workspaces/deepseek-runner';
import type { RunStep } from '@/lib/workspaces/run-state';

export const runtime = 'nodejs';

type ArchiveRun = { brief: ProjectBrief; steps: RunStep[] };

export async function GET(_request: Request, context: { params: Promise<{ id: string }> }) {
  const { id } = await context.params;
  if (!getPluginAvailability().workspaces || !isProjectId(id)) {
    return NextResponse.json({ error: 'Workspace run not found.' }, { status: 404 });
  }
  try {
    const supabase = await createClient();
    const { data: { user }, error: authError } = await supabase.auth.getUser();
    if (authError || !user) return NextResponse.json({ error: 'Sign in to download workspace files.' }, { status: 401 });
    const { data, error } = await supabase.from('project_workspace_runs')
      .select('brief,steps').eq('id', id).eq('user_id', user.id).maybeSingle();
    if (error) throw error;
    const run = data as ArchiveRun | null;
    const latest = run?.steps.at(-1);
    if (!run || !latest) return NextResponse.json({ error: 'There are no saved outputs for this run.' }, { status: 404 });

    const files = mergeProjectFiles(latest.files);
    const filename = run.brief.title.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 60) || 'chatotl-project';
    const notes = [
      '# ' + run.brief.title,
      '## Project goal\n' + run.brief.goal,
      '## Completion criteria\n' + run.brief.criteria,
      '## Latest draft\n' + latest.artifact,
      ...(latest.nextStep ? ['## Next action\n' + latest.nextStep] : []),
      ...(latest.sources.length ? ['## Sources\n' + latest.sources.map(({ title, url }) => '- ' + title + ' ' + url).join('\n')] : []),
    ].join('\n\n') + '\n';
    const entries = Object.fromEntries([
      ['WORKSPACE-REVIEW.md', strToU8(notes)],
      ...files.map(({ path, content }) => ['project/' + path, strToU8(content)] as const),
    ]);
    return new Response(Uint8Array.from(zipSync(entries, { level: 6 })).buffer, {
      headers: {
        'Content-Type': 'application/zip',
        'Content-Disposition': 'attachment; filename="' + filename + '.zip"',
        'Cache-Control': 'private, no-store',
        'X-Content-Type-Options': 'nosniff',
      },
    });
  } catch {
    return NextResponse.json({ error: 'Could not export this workspace run.' }, { status: 500 });
  }
}
