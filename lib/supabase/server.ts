import { createServerClient } from '@supabase/ssr'
import { cookies } from 'next/headers'

function serverConfig() {
  const url = process.env.NEXT_PUBLIC_SUPABASE_URL
  const key =
    process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY ??
    process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY

  if (!url || !key) {
    throw new Error(
      'Missing NEXT_PUBLIC_SUPABASE_URL and NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY (or legacy NEXT_PUBLIC_SUPABASE_ANON_KEY).',
    )
  }

  return { url, key }
}

export async function createClient(oauthAttempt?: string) {
  const cookieStore = await cookies()
  const { url, key } = serverConfig()

  const verifierName = /-auth-token-code-verifier(?:\.\d+)?$/;
  const attemptPrefix = 'chatotl-oauth-' + oauthAttempt + '-';

  return createServerClient(url, key, {
    cookies: {
      getAll() {
        const all = cookieStore.getAll()
        if (!oauthAttempt) return all
        // Keep the normal session cookies. Only this attempt's verifier is visible to the SDK.
        return all.flatMap(({ name, value }) => {
          if (name.startsWith(attemptPrefix)) return [{ name: name.slice(attemptPrefix.length), value }]
          return verifierName.test(name) ? [] : [{ name, value }]
        })
      },
      setAll(cookiesToSet) {
        try {
          cookiesToSet.forEach(({ name, value, options }) => {
            if (oauthAttempt && verifierName.test(name)) {
              cookieStore.set(attemptPrefix + name, value, {
                ...options,
                httpOnly: true,
                sameSite: 'lax',
                maxAge: value ? 600 : 0,
              })
            } else {
              cookieStore.set(name, value, options)
            }
          })
        } catch {
          // Server Components cannot always mutate cookies. proxy.ts refreshes
          // sessions before protected Server Components render.
        }
      },
    },
  })
}
