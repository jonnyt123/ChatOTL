import { NextResponse } from 'next/server';
import { createClient } from '@/lib/supabase/server';
import { safeAuthNext } from '@/lib/auth/safe-next';

export async function GET(request: Request) {
  const url = new URL(request.url);
  const next = safeAuthNext(url.searchParams.get('next'));
  const attempt = crypto.randomUUID();
  const callback = new URL('/auth/callback', url.origin);
  callback.searchParams.set('next', next);
  callback.searchParams.set('attempt', attempt);

  const supabase = await createClient(attempt);
  const { data, error } = await supabase.auth.signInWithOAuth({
    provider: 'google',
    options: { redirectTo: callback.toString(), skipBrowserRedirect: true },
  });
  if (!error && data.url) return NextResponse.redirect(data.url);

  const signIn = new URL('/auth', url.origin);
  signIn.searchParams.set('next', next);
  signIn.searchParams.set('error', 'Google sign-in could not start. Please try again.');
  return NextResponse.redirect(signIn);
}
