import { REFERENCE_PLUGIN_IDS } from '@/lib/chat/reference-plugins';

export function getPluginAvailability() {
  return {
    referencePlugins: REFERENCE_PLUGIN_IDS,
    workspaces: process.env.PROJECT_WORKSPACES_ENABLED === 'true' && Boolean(process.env.SUPABASE_SERVICE_ROLE_KEY?.trim()),
    webSearch: process.env.WEB_SEARCH_ENABLED === 'true' && Boolean(process.env.BRAVE_SEARCH_API_KEY?.trim()),
    imageGeneration: process.env.IMAGE_GENERATION_ENABLED === 'true' &&
      Boolean(process.env.BFL_API_KEY?.trim() && process.env.SUPABASE_SERVICE_ROLE_KEY?.trim()),
  };
}
