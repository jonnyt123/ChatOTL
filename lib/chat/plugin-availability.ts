import { REFERENCE_PLUGIN_IDS } from '@/lib/chat/reference-plugins';
import { getWorkspaceRuntimeReadiness } from '@/lib/workspaces/runtime-readiness.mjs';

export function getPluginAvailability() {
  const readiness = getWorkspaceRuntimeReadiness(process.env);
  return {
    referencePlugins: REFERENCE_PLUGIN_IDS,
    workspaces: readiness.workspaces,
    webSearch: process.env.WEB_SEARCH_ENABLED === 'true' && Boolean(process.env.BRAVE_SEARCH_API_KEY?.trim()),
    imageGeneration: process.env.IMAGE_GENERATION_ENABLED === 'true' &&
      Boolean(process.env.BFL_API_KEY?.trim() && readiness.adminConfigured),
  };
}
