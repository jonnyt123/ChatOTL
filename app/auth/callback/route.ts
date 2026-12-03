import { NextResponse } from 'next/server';
import { createClient } from '@/lib/supabase/server';
import { safeAuthNext } from '@/lib/auth/safe-next';

export async function GET(request: Request) {
  const url = new URL(request.url);
  const code = url.searchParams.get('code');
  const attempt = url.searchParams.get('attempt');
  const next = safeAuthNext(url.searchParams.get('next'));
  const providerError = url.searchParams.get('error');
  const providerDescription = url.searchParams.get('error_description');

  // Supabase returns ?error=access_denied&error_code=otp_expired when a
  // confirmation/recovery link has been rejected. Do not obscure this
  // actionable provider error with a misleading "Missing code" message.
  if (providerError || providerDescription) {
    const redirect = new URL('/auth', url.origin);
    const safeDescription = (providerDescription || providerError || 'Authentication link failed.').slice(0, 400);
    redirect.searchParams.set('error', safeDescription);
    redirect.searchParams.set('next', next);
    if (url.searchParams.has('error_code')) {
      redirect.searchParams.set('error_code', (url.searchParams.get('error_code') ?? '').slice(0, 60));
    }
    return NextResponse.redirect(redirect);
  }

  if (!code) {
    return NextResponse.redirect(new URL('/auth?error=Authentication%20link%20is%20missing%20a%20code.%20Request%20a%20new%20confirmation%20or%20password-reset%20email.', url.origin));
  }

  if (attempt && !/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(attempt)) {
    return retrySignIn();
  }

  function retrySignIn() {
    const redirect = new URL('/auth', url.origin);
    redirect.searchParams.set('next', next);
    redirect.searchParams.set('error', 'Start a new Google sign-in and finish it in the same browser.');
    return NextResponse.redirect(redirect);
  }

  const supabase = await createClient(attempt ?? undefined);
  const { error } = await supabase.auth.exchangeCodeForSession(code);

  if (error) {
    if (attempt) return retrySignIn();
    const redirect = new URL('/auth', url.origin);
    redirect.searchParams.set('next', next);
    redirect.searchParams.set('error', error.message);
    return NextResponse.redirect(redirect);
  }

  return NextResponse.redirect(new URL(next, url.origin));
}
