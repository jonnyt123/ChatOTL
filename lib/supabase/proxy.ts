import { createServerClient } from '@supabase/ssr'
import { NextResponse, type NextRequest } from 'next/server'

function supabaseConfig() {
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

function isProtectedPage(pathname: string) {
  return (
    pathname === '/chat' ||
    pathname.startsWith('/chat/') ||
    pathname === '/workspaces' ||
    pathname.startsWith('/workspaces/') ||
    pathname === '/settings' ||
    pathname.startsWith('/settings/')
  )
}

export async function updateSession(request: NextRequest) {
  let response = NextResponse.next({ request })
  // A cookie-free public request cannot have a session to refresh. Keep all
  // protected routes and cookie-bearing requests on the verified claims path.
  if (!isProtectedPage(request.nextUrl.pathname) && request.cookies.getAll().length === 0) {
    return response
  }
  const { url, key } = supabaseConfig()

  const supabase = createServerClient(url, key, {
    cookies: {
      getAll() {
        return request.cookies.getAll()
      },
      setAll(cookiesToSet) {
        cookiesToSet.forEach(({ name, value }) => request.cookies.set(name, value))
        response = NextResponse.next({ request })
        cookiesToSet.forEach(({ name, value, options }) => {
          response.cookies.set(name, value, options)
        })
      },
    },
  })

  const { data: claimsData } = await supabase.auth.getClaims()
  const claims = claimsData?.claims

  if (!claims?.sub && isProtectedPage(request.nextUrl.pathname)) {
    const redirectUrl = request.nextUrl.clone()
    redirectUrl.pathname = '/auth'
    redirectUrl.search = ''
    const requested = `${request.nextUrl.pathname}${request.nextUrl.search}`
    redirectUrl.searchParams.set('next', requested)
    return NextResponse.redirect(redirectUrl)
  }

  return response
}
