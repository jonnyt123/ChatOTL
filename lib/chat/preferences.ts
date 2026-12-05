import type { SupabaseClient } from '@supabase/supabase-js';

export async function readChatPreferences(supabase: SupabaseClient, userId: string) {
  const { data, error } = await supabase.from('user_settings')
    .select('system_instructions,chat_idea_buttons')
    .eq('user_id', userId)
    .maybeSingle();

  if (error?.code !== '42703' || !error.message.includes('chat_idea_buttons')) {
    return { data, error, ideaButtonsAvailable: true };
  }

  // Keep chat and writing preferences available before the idea button migration.
  const legacy = await supabase.from('user_settings')
    .select('system_instructions')
    .eq('user_id', userId)
    .maybeSingle();
  return {
    data: legacy.data ? { ...legacy.data, chat_idea_buttons: true } : null,
    error: legacy.error,
    ideaButtonsAvailable: false,
  };
}
