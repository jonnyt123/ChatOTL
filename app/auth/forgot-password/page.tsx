'use client';

import { FormEvent, useMemo, useState } from 'react';
import Link from 'next/link';
import { Loader2 } from 'lucide-react';
import { createClient } from '@/lib/supabase/client';

export default function ForgotPasswordPage() {
  const supabase = useMemo(() => createClient(), []);
  const [email, setEmail] = useState('');
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (busy) return;
    setBusy(true);
    setStatus(null);
    setError(null);

    const redirectTo = `${window.location.origin}/auth/callback?next=${encodeURIComponent('/auth/reset-password')}`;
    const { error: resetError } = await supabase.auth.resetPasswordForEmail(email, { redirectTo });

    if (resetError) setError(resetError.message);
    else setStatus('Check your email for a ChatOTL password-reset link.');
    setBusy(false);
  }

  return (
    <main className="flex min-h-screen items-center justify-center bg-[#080b12] px-4 text-white">
      <section className="w-full max-w-md rounded-3xl border border-white/10 bg-white/[.045] p-6">
        <Link href="/auth" className="text-sm text-cyan-200 hover:text-cyan-100">← Back to sign in</Link>
        <h1 className="mt-6 text-2xl font-semibold">Reset your password</h1>
        <p className="mt-2 text-sm text-slate-400">Enter the email address attached to your ChatOTL account.</p>

        <form onSubmit={submit} className="mt-6 space-y-4">
          <input
            type="email"
            autoComplete="email"
            required
            value={email}
            onChange={(event) => setEmail(event.target.value)}
            placeholder="you@example.com"
            className="w-full rounded-2xl border border-white/10 bg-black/20 px-4 py-3 outline-none focus:border-cyan-300/50"
          />
          {status && <p className="rounded-2xl border border-emerald-300/20 bg-emerald-300/10 p-3 text-sm text-emerald-100">{status}</p>}
          {error && <p className="rounded-2xl border border-red-300/20 bg-red-300/10 p-3 text-sm text-red-100">{error}</p>}
          <button type="submit" disabled={busy} className="flex w-full items-center justify-center gap-2 rounded-2xl bg-cyan-200 px-4 py-3 font-semibold text-slate-950 disabled:opacity-50">
            {busy && <Loader2 size={17} className="animate-spin" />}
            Send reset link
          </button>
        </form>
      </section>
    </main>
  );
}
