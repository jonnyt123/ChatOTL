import { NextResponse } from 'next/server';
import { zipSync, strToU8 } from 'fflate';
import { getPluginAvailability } from '@/lib/chat/plugin-availability';
import { createClient } from '@/lib/supabase/server';
import { mergeProjectFiles } from '@/lib/workspaces/project-files';
import { isProjectId } from '@/lib/workspaces/project';
import type { ProjectBrief } from '@/lib/workspaces/deepseek-runner';
import type { RunStep, TeamPlanningNote } from '@/lib/workspaces/run-state';

export const runtime = 'nodejs';

type ArchiveRun = { brief: ProjectBrief; steps: RunStep[]; planning?: TeamPlanningNote[] | null };

export async function GET(request: Request, context: { params: Promise<{ id: string }> }) {
  const { id } = await context.params;
  if (!getPluginAvailability().workspaces || !isProjectId(id)) {
    return NextResponse.json({ error: 'Workspace run not found.' }, { status: 404 });
  }
  try {
    const supabase = await createClient();
    const { data: { user }, error: authError } = await supabase.auth.getUser();
    if (authError || !user) return NextResponse.json({ error: 'Sign in to download workspace files.' }, { status: 401 });
    const requested = new URL(request.url).searchParams.get('step');
    const stepNumber = requested === null ? undefined : Number(requested);
    if (requested !== null && (!/^[1-9]\d*$/.test(requested) || !Number.isSafeInteger(stepNumber))) {
      return NextResponse.json({ error: 'Invalid saved step.' }, { status: 400 });
    }
    const { data, error } = await supabase.from('project_workspace_runs')
      .select('brief,steps,planning').eq('id', id).eq('user_id', user.id).maybeSingle();
    if (error) throw error;
    const run = data as ArchiveRun | null;
    const step = stepNumber === undefined ? run?.steps.at(-1) : run?.steps[stepNumber - 1];
    if (!run || !step) return NextResponse.json({ error: 'Saved workspace step not found.' }, { status: 404 });

    const files = mergeProjectFiles(step.files);
    const plan = run.planning?.find(({ phase, status }) => phase === 'agree' && status === 'ready');
    const filename = run.brief.title.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 60) || 'chatotl-project';
    const notes = [
      '# ' + run.brief.title,
      '## Project goal\n' + run.brief.goal,
      '## Completion criteria\n' + run.brief.criteria,
      ...(plan ? [
        '## Agreed plan\n' + [plan.summary, ...plan.points.map((point, index) => (index + 1) + '. ' + point)].join('\n'),
        '## Done when\n' + plan.checks.map((check) => '- ' + check).join('\n'),
      ] : []),
      (stepNumber === undefined ? '## Latest draft' : '## Saved step ' + stepNumber) + '\n' + step.artifact,
      ...(step.nextStep ? ['## Next action\n' + step.nextStep] : []),
      ...(step.requiredFileChecks?.length ? [
        '## Required files\n' + step.requiredFileChecks.map(({ path, status }) => '- `' + path + '` · ' + status).join('\n'),
      ] : []),
      ...(step.sources.length ? ['## Sources\n' + step.sources.map(({ title, url }) => '- ' + title + ' ' + url).join('\n')] : []),
    ].join('\n\n') + '\n';
    const entries = Object.fromEntries([
      ['WORKSPACE-REVIEW.md', strToU8(notes)],
      ...files.map(({ path, content }) => ['project/' + path, strToU8(content)] as const),
    ]);
    return new Response(Uint8Array.from(zipSync(entries, { level: 6 })).buffer, {
      headers: {
        'Content-Type': 'application/zip',
        'Content-Disposition': 'attachment; filename="' + filename + (stepNumber ? '-step-' + stepNumber : '') + '.zip"',
        'Cache-Control': 'private, no-store',
        'X-Content-Type-Options': 'nosniff',
      },
    });
  } catch {
    return NextResponse.json({ error: 'Could not export this workspace run.' }, { status: 500 });
  }
}
