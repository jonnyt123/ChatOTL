'use client';

import { FormEvent, useEffect, useMemo, useState } from 'react';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { Loader2 } from 'lucide-react';
import { createClient } from '@/lib/supabase/client';

function safeNext(value: string | null) {
  if (value && value.startsWith('/') && !value.startsWith('//')) return value;
  return '/chat';
}

function getRequestedNext() {
  if (typeof window === 'undefined') return '/chat';
  return safeNext(new URLSearchParams(window.location.search).get('next'));
}

export default function AuthPage() {
  const router = useRouter();
  const supabase = useMemo(() => createClient(), []);
  const [mode, setMode] = useState<'signin' | 'signup'>('signin');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [authErrorCode, setAuthErrorCode] = useState<string | null>(null);

  useEffect(() => {
    supabase.auth.getUser().then(({ data }) => {
      const params = new URLSearchParams(window.location.search);
      // Supabase GoTrue may return verification failures as URL fragments.
      // Fragments never reach the Next.js server callback; handle them here.
      const fragment = new URLSearchParams(window.location.hash.replace(/^#/, ''));
      const providerError = fragment.get('error_description') || fragment.get('error');
      const queryError = params.get('error');
      if (providerError || queryError) setError(providerError || queryError);
      setAuthErrorCode(fragment.get('error_code') || params.get('error_code'));
      if (fragment.has('error') || fragment.has('error_description')) {
        window.history.replaceState(null, '', window.location.pathname + window.location.search);
      }
      if (data.user) router.replace(safeNext(params.get('next')));
    });
  }, [router, supabase]);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (busy) return;
    setBusy(true);
    setStatus(null);
    setError(null);

    try {
      const next = getRequestedNext();
      if (mode === 'signup') {
        const { data, error: signUpError } = await supabase.auth.signUp({
          email,
          password,
          options: {
            emailRedirectTo: `${window.location.origin}/auth/callback?next=${encodeURIComponent(next)}`,
          },
        });
        if (signUpError) throw signUpError;
        if (!data.session) {
          setStatus('Check your email to confirm your ChatOTL account.');
          return;
        }
      } else {
        const { error: signInError } = await supabase.auth.signInWithPassword({ email, password });
        if (signInError) throw signInError;
      }

      router.replace(next);
      router.refresh();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Authentication failed.');
    } finally {
      setBusy(false);
    }
  }

  async function resendConfirmation() {
    if (busy) return;
    if (!email.trim()) {
      setError('Enter your email address above to resend a confirmation link.');
      return;
    }

    setBusy(true);
    setStatus(null);
    setError(null);
    try {
      const next = getRequestedNext();
      const { error: resendError } = await supabase.auth.resend({
        type: 'signup',
        email: email.trim(),
        options: {
          emailRedirectTo: `${window.location.origin}/auth/callback?next=${encodeURIComponent(next)}`,
        },
      });
      if (resendError) throw resendError;
      setStatus('If this account is awaiting confirmation, a new link has been sent. Check your inbox and spam folder.');
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Could not request another confirmation link.');
    } finally {
      setBusy(false);
    }
  }

  async function signInWithGoogle() {
    setBusy(true);
    setStatus(null);
    setError(null);
    const next = getRequestedNext();
    const { error: oauthError } = await supabase.auth.signInWithOAuth({
      provider: 'google',
      options: {
        redirectTo: `${window.location.origin}/auth/callback?next=${encodeURIComponent(next)}`,
      },
    });
    if (oauthError) {
      setError(oauthError.message);
      setBusy(false);
    }
  }

  return (
    <main className="flex min-h-screen items-center justify-center bg-[#080b12] px-4 py-12 text-white">
      <div className="w-full max-w-md">
        <Link href="/" className="mb-8 flex items-center justify-center gap-3 font-semibold">
          <span className="grid h-10 w-10 place-items-center rounded-2xl border border-cyan-300/30 bg-cyan-300/10 text-sm text-cyan-200">OTL</span>
          ChatOTL
        </Link>

        <section className="rounded-3xl border border-white/10 bg-white/[.045] p-6 shadow-2xl shadow-black/20">
          <h1 className="text-2xl font-semibold tracking-tight">
            {mode === 'signin' ? 'Sign in' : 'Create your workspace'}
          </h1>
          <p className="mt-2 text-sm text-slate-400">
            {mode === 'signin'
              ? 'Continue to your private AI workspace.'
              : 'Create your ChatOTL account and keep your conversations synced.'}
          </p>

          <button
            type="button"
            onClick={() => void signInWithGoogle()}
            disabled={busy}
            className="mt-6 w-full rounded-2xl border border-white/10 bg-white/10 px-4 py-3 text-sm font-medium hover:bg-white/15 disabled:opacity-50"
          >
            Continue with Google
          </button>

          <div className="my-5 flex items-center gap-3 text-xs text-slate-500">
            <span className="h-px flex-1 bg-white/10" />
            or
            <span className="h-px flex-1 bg-white/10" />
          </div>

          <form onSubmit={submit} className="space-y-4">
            <label className="block text-sm text-slate-300">
              Email
              <input
                type="email"
                autoComplete="email"
                required
                value={email}
                onChange={(event) => setEmail(event.target.value)}
                className="mt-2 w-full rounded-2xl border border-white/10 bg-black/20 px-4 py-3 text-white outline-none focus:border-cyan-300/50"
              />
            </label>

            <label className="block text-sm text-slate-300">
              Password
              <input
                type="password"
                autoComplete={mode === 'signin' ? 'current-password' : 'new-password'}
                minLength={8}
                required
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                className="mt-2 w-full rounded-2xl border border-white/10 bg-black/20 px-4 py-3 text-white outline-none focus:border-cyan-300/50"
              />
            </label>

            {mode === 'signin' && (
              <div className="text-right">
                <Link href="/auth/forgot-password" className="text-xs text-cyan-200 hover:text-cyan-100">
                  Forgot password?
                </Link>
              </div>
            )}

            {status && <p className="rounded-2xl border border-emerald-300/20 bg-emerald-300/10 p-3 text-sm text-emerald-100">{status}</p>}
            {error && <p className="rounded-2xl border border-red-300/20 bg-red-300/10 p-3 text-sm text-red-100">{error}</p>}
            {(mode === 'signup' || Boolean(authErrorCode)) && (
              <button
                type="button"
                disabled={busy}
                onClick={() => void resendConfirmation()}
                className="w-full rounded-xl border border-cyan-300/20 px-3 py-2 text-sm text-cyan-200 hover:bg-cyan-300/5 disabled:opacity-50"
              >
                Resend confirmation email
              </button>
            )}

            <button
              type="submit"
              disabled={busy}
              className="flex w-full items-center justify-center gap-2 rounded-2xl bg-cyan-200 px-4 py-3 font-semibold text-slate-950 disabled:opacity-50"
            >
              {busy && <Loader2 size={17} className="animate-spin" />}
              {mode === 'signin' ? 'Sign in' : 'Create account'}
            </button>
          </form>

          <button
            type="button"
            onClick={() => {
              setMode(mode === 'signin' ? 'signup' : 'signin');
              setStatus(null);
              setError(null);
            }}
            className="mt-5 w-full text-center text-xs text-slate-400 hover:text-white"
          >
            {mode === 'signin' ? 'No account yet? Create one' : 'Already have an account? Sign in'}
          </button>
          <p className="mt-5 text-center text-xs leading-5 text-slate-400">
            By using ChatOTL, you agree to the <Link href="/terms" className="text-cyan-200 hover:underline">Terms of Service</Link>.
            {' '}Read our <Link href="/privacy" className="text-cyan-200 hover:underline">Privacy Policy</Link>.
          </p>
        </section>
      </div>
    </main>
  );
}
