import type { SupabaseClient } from '@supabase/supabase-js';

type ChatPreferenceRow = {
  system_instructions?: string | null;
  chat_idea_buttons?: boolean | null;
  auto_read_responses?: boolean | null;
};

export async function readChatPreferences(supabase: SupabaseClient, userId: string) {
  const current = await supabase.from('user_settings')
    .select('system_instructions,chat_idea_buttons,auto_read_responses')
    .eq('user_id', userId)
    .maybeSingle();

  if (!current.error) {
    return {
      data: current.data as ChatPreferenceRow | null,
      error: null,
      ideaButtonsAvailable: true,
      autoReadResponsesAvailable: true,
    };
  }

  if (current.error.code !== '42703') {
    return {
      data: current.data as ChatPreferenceRow | null,
      error: current.error,
      ideaButtonsAvailable: true,
      autoReadResponsesAvailable: true,
    };
  }

  // Older deployments may have either of the preference columns pending migration.
  const withoutAutoRead = await supabase.from('user_settings')
    .select('system_instructions,chat_idea_buttons')
    .eq('user_id', userId)
    .maybeSingle();

  if (!withoutAutoRead.error) {
    return {
      data: { ...(withoutAutoRead.data ?? {}), auto_read_responses: false } as ChatPreferenceRow | null,
      error: null,
      ideaButtonsAvailable: true,
      autoReadResponsesAvailable: false,
    };
  }

  if (withoutAutoRead.error.code !== '42703') {
    return {
      data: null,
      error: withoutAutoRead.error,
      ideaButtonsAvailable: true,
      autoReadResponsesAvailable: false,
    };
  }

  const legacy = await supabase.from('user_settings')
    .select('system_instructions')
    .eq('user_id', userId)
    .maybeSingle();

  return {
    data: legacy.data ? { ...legacy.data, chat_idea_buttons: true, auto_read_responses: false } as ChatPreferenceRow : null,
    error: legacy.error,
    ideaButtonsAvailable: false,
    autoReadResponsesAvailable: false,
  };
}
