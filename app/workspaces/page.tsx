import { notFound } from 'next/navigation';
import { getPluginAvailability } from '@/lib/chat/plugin-availability';
import WorkspacePanel from './workspace-panel';

export const dynamic = 'force-dynamic';

export default function WorkspacesPage() {
  if (!getPluginAvailability().workspaces) notFound();
  return <WorkspacePanel />;
}
