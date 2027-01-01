'use client';

import { FormEvent, useMemo, useState } from 'react';
import Link from 'next/link';
import { Loader2 } from 'lucide-react';
import { createClient } from '@/lib/supabase/client';
import { requestPasswordRecovery } from '@/lib/auth/password-recovery';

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

    try {
      const result = await requestPasswordRecovery(supabase.auth, email, window.location.origin);
      if (!result.ok) {
        setError(result.error);
        return;
      }
      setStatus('If an account matches that email, a ChatOTL password-reset link will arrive shortly. Check your inbox and spam folder.');
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="site-paper site-account">
      <section className="site-account-card">
        <Link href="/auth" className="site-account-link">← Back to sign in</Link>
        <h1 className="mt-6 text-2xl font-semibold">Reset your password</h1>
        <p className="mt-2 text-sm site-account-muted">Enter the email address attached to your ChatOTL account.</p>

        <form onSubmit={submit} className="mt-6 space-y-4">
          <input
            type="email"
            autoComplete="email"
            required
            value={email}
            onChange={(event) => setEmail(event.target.value)}
            aria-label="Email address"
            placeholder="you@example.com"
          />
          {status && <p role="status" className="site-form-status">{status}</p>}
          {error && <p role="alert" className="site-form-error">{error}</p>}
          <button type="submit" disabled={busy || !email.trim()} className="site-button site-primary">
            {busy && <Loader2 size={17} className="animate-spin" />}
            Send reset link
          </button>
        </form>
      </section>
    </main>
  );
}
