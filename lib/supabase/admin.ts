import { createClient as createSupabaseClient } from '@supabase/supabase-js';
import { getSupabaseAdminKey } from './admin-key.mjs';

export function createAdminClient() {
  const url = process.env.NEXT_PUBLIC_SUPABASE_URL;
  const adminKey = getSupabaseAdminKey(process.env);

  if (!url || !adminKey) {
    throw new Error('Supabase needs its project URL and a server key.');
  }

  return createSupabaseClient(url, adminKey, {
    auth: {
      autoRefreshToken: false,
      persistSession: false,
    },
  });
}
