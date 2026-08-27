import { NextResponse } from 'next/server';

export const dynamic = 'force-dynamic';

export async function GET() {
  const supabaseUrl = process.env.NEXT_PUBLIC_SUPABASE_URL;
  const publishableKey =
    process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY ??
    process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY;
  const siteUrl = process.env.NEXT_PUBLIC_SITE_URL?.replace(/\/$/, '') ?? null;

  if (!supabaseUrl || !publishableKey) {
    return NextResponse.json(
      {
        ok: false,
        error: 'Supabase public configuration is incomplete.',
        siteUrl,
      },
      { status: 503 },
    );
  }

  try {
    const response = await fetch(`${supabaseUrl.replace(/\/$/, '')}/auth/v1/settings`, {
      headers: {
        apikey: publishableKey,
      },
      cache: 'no-store',
    });

    const settings = (await response.json().catch(() => null)) as
      | { external?: Record<string, boolean> }
      | null;

    return NextResponse.json(
      {
        ok: response.ok,
        siteUrl,
        appCallbackUrl: siteUrl ? `${siteUrl}/auth/callback` : null,
        supabaseOAuthCallbackUrl: `${supabaseUrl.replace(/\/$/, '')}/auth/v1/callback`,
        googleProviderEnabled: Boolean(settings?.external?.google),
      },
      { status: response.ok ? 200 : 502 },
    );
  } catch (error) {
    return NextResponse.json(
      {
        ok: false,
        error: error instanceof Error ? error.message : 'Could not read Supabase Auth settings.',
        siteUrl,
      },
      { status: 502 },
    );
  }
}
