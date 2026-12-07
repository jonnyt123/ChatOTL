'use client';

import { FormEvent, useEffect, useMemo, useState } from 'react';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { Loader2 } from 'lucide-react';
import { Brand } from '../site-chrome';
import { createClient } from '@/lib/supabase/client';
import { safeAuthNext } from '@/lib/auth/safe-next';

function getRequestedNext() {
  if (typeof window === 'undefined') return '/chat';
  return safeAuthNext(new URLSearchParams(window.location.search).get('next'));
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
  const [initializing, setInitializing] = useState(true);
  const [confirmationPending, setConfirmationPending] = useState(false);

  useEffect(() => {
    let settled = false;
    const params = new URLSearchParams(window.location.search);
    const fragment = new URLSearchParams(window.location.hash.replace(/^#/, ''));
    const callbackError = fragment.get('error_description') || fragment.get('error') || params.get('error');
    // Read browser callback state after hydration, independently of the network.
    queueMicrotask(() => {
      if (settled) return;
      if (params.get('mode') === 'signup' && !callbackError) setMode('signup');
      if (callbackError) setError(callbackError);
      setAuthErrorCode(fragment.get('error_code') || params.get('error_code'));
      if (fragment.has('error') || fragment.has('error_description')) {
        window.history.replaceState(null, '', window.location.pathname + window.location.search);
      }
    });
    function recover() {
      if (settled) return;
      settled = true;
      window.clearTimeout(timeout);
      setInitializing(false);
    }
    const timeout = window.setTimeout(recover, 5000);
    void supabase.auth.getUser().then(({ data }) => {
      if (settled) return;
      if (data.user && !callbackError) {
        settled = true;
        window.clearTimeout(timeout);
        router.replace(safeAuthNext(params.get('next')));
      } else {
        recover();
      }
    }).catch(recover);
    return () => {
      settled = true;
      window.clearTimeout(timeout);
    };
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
          setConfirmationPending(true);
          setStatus('Check your email to confirm your ChatOTL account.');
          return;
        }
      } else {
        const { error: signInError } = await supabase.auth.signInWithPassword({ email, password });
        if (signInError) {
          if (signInError.code === 'email_not_confirmed') setConfirmationPending(true);
          throw signInError;
        }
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

  function signInWithGoogle() {
    if (busy) return;
    setBusy(true);
    const next = getRequestedNext();
    window.location.assign('/auth/google?next=' + encodeURIComponent(next));
  }

  return (
    <main className="site-paper site-account">
      <div className="w-full max-w-[27.5rem]">
        <Link href="/" className="mb-5 inline-flex" aria-label="ChatOTL home"><Brand /></Link>

        <section className="site-account-card" aria-busy={initializing}>
          {initializing ? (
            <p role="status" className="site-account-loading"><Loader2 size={20} className="animate-spin" aria-hidden="true" /> Opening your workspace…</p>
          ) : <>

          <h1 className="text-2xl font-semibold tracking-tight">
            {mode === 'signin' ? 'Sign in' : 'Create your workspace'}
          </h1>
          <p className="mt-2 text-sm site-account-muted">
            {mode === 'signin'
              ? 'Continue to your private AI workspace.'
              : 'Create your ChatOTL account and keep your conversations synced.'}
          </p>

          <button
            type="button"
            onClick={signInWithGoogle}
            disabled={busy}
            className="mt-6 site-button site-quiet"
          >
            Continue with Google
          </button>

          <div className="my-5 flex items-center gap-3 text-xs site-account-muted">
            <span className="site-account-divider" />
            or
            <span className="site-account-divider" />
          </div>

          <form onSubmit={submit} className="space-y-4">
            <label className="block text-sm text-slate-300">
              Email
              <input
                type="email"
                autoComplete="email"
                autoCapitalize="none"
                spellCheck={false}
                inputMode="email"
                required
                value={email}
                onChange={(event) => setEmail(event.target.value)}
                className="mt-2"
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
                className="mt-2"
              />
            </label>

            {mode === 'signin' && (
              <div className="text-right">
                <Link href="/auth/forgot-password" className="site-account-link">
                  Forgot password?
                </Link>
              </div>
            )}

            {status && <p role="status" className="site-form-status">{status}</p>}
            {error && <p role="alert" className="site-form-error">{error}</p>}
            {(Boolean(authErrorCode) || confirmationPending) && (
              <button
                type="button"
                disabled={busy}
                onClick={() => void resendConfirmation()}
                className="site-button site-quiet"
              >
                Resend confirmation email
              </button>
            )}

            <button
              type="submit"
              disabled={busy}
              className="site-button site-primary"
            >
              {busy && <Loader2 size={17} className="animate-spin" />}
              {mode === 'signin' ? 'Sign in' : 'Create account'}
            </button>
          </form>

          <button
            type="button"
            onClick={() => {
              setMode(mode === 'signin' ? 'signup' : 'signin');
              setConfirmationPending(false);
              setStatus(null);
              setError(null);
            }}
            className="site-account-mode-switch mt-4 w-full text-center text-sm site-account-link"
            disabled={busy}
          >
            {mode === 'signin' ? 'No account yet? Create one' : 'Already have an account? Sign in'}
          </button>
          <p className="mt-5 text-center text-xs leading-5 site-account-muted">
            By using ChatOTL, you agree to the <Link href="/terms" className="site-account-link">Terms of Service</Link>.
            {' '}Read our <Link href="/privacy" className="site-account-link">Privacy Policy</Link>.
          </p>
          </>}
        </section>
      </div>
    </main>
  );
}
