import { NextResponse } from 'next/server';
import { createClient } from '@/lib/supabase/server';

function safeNext(value: string | null) {
  if (value && value.startsWith('/') && !value.startsWith('//')) return value;
  return '/chat';
}

export async function GET(request: Request) {
  const url = new URL(request.url);
  const code = url.searchParams.get('code');
  const next = safeNext(url.searchParams.get('next'));
  const providerError = url.searchParams.get('error');
  const providerDescription = url.searchParams.get('error_description');

  // Supabase returns ?error=access_denied&error_code=otp_expired when a
  // confirmation/recovery link has been rejected. Do not obscure this
  // actionable provider error with a misleading "Missing code" message.
  if (providerError || providerDescription) {
    const redirect = new URL('/auth', url.origin);
    const safeDescription = (providerDescription || providerError || 'Authentication link failed.').slice(0, 400);
    redirect.searchParams.set('error', safeDescription);
    if (url.searchParams.has('error_code')) {
      redirect.searchParams.set('error_code', (url.searchParams.get('error_code') ?? '').slice(0, 60));
    }
    return NextResponse.redirect(redirect);
  }

  if (!code) {
    return NextResponse.redirect(new URL('/auth?error=Authentication%20link%20is%20missing%20a%20code.%20Request%20a%20new%20confirmation%20or%20password-reset%20email.', url.origin));
  }

  const supabase = await createClient();
  const { error } = await supabase.auth.exchangeCodeForSession(code);

  if (error) {
    const redirect = new URL('/auth', url.origin);
    redirect.searchParams.set('error', error.message);
    return NextResponse.redirect(redirect);
  }

  return NextResponse.redirect(new URL(next, url.origin));
}
