import { REFERENCE_PLUGIN_IDS } from '@/lib/chat/reference-plugins';
import { getSupabaseAdminKey } from '@/lib/supabase/admin-key.mjs';

export function getPluginAvailability() {
  const hasAdminKey = Boolean(getSupabaseAdminKey(process.env));
  return {
    referencePlugins: REFERENCE_PLUGIN_IDS,
    workspaces: process.env.PROJECT_WORKSPACES_ENABLED === 'true' && hasAdminKey,
    webSearch: process.env.WEB_SEARCH_ENABLED === 'true' && Boolean(process.env.BRAVE_SEARCH_API_KEY?.trim()),
    imageGeneration: process.env.IMAGE_GENERATION_ENABLED === 'true' &&
      Boolean(process.env.BFL_API_KEY?.trim() && hasAdminKey),
  };
}
