'use client';

import { FormEvent, useMemo, useState } from 'react';
import { useRouter } from 'next/navigation';
import { Loader2 } from 'lucide-react';
import { createClient } from '@/lib/supabase/client';
import { saveRecoveredPassword } from '@/lib/auth/password-recovery';

export default function ResetPasswordPage() {
  const router = useRouter();
  const supabase = useMemo(() => createClient(), []);
  const [password, setPassword] = useState('');
  const [confirm, setConfirm] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (busy) return;
    if (password !== confirm) {
      setError('Passwords do not match.');
      return;
    }

    setBusy(true);
    setError(null);
    try {
      const result = await saveRecoveredPassword(supabase.auth, password);
      if (!result.ok) {
        setError(result.error);
        return;
      }

      router.replace('/chat');
      router.refresh();
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="site-paper site-account">
      <section className="site-account-card">
        <h1 className="text-2xl font-semibold">Choose a new password</h1>
        <p className="mt-2 text-sm site-account-muted">Use at least 8 characters.</p>
        <form onSubmit={submit} className="mt-6 space-y-4">
          <input
            type="password"
            autoComplete="new-password"
            minLength={8}
            required
            value={password}
            onChange={(event) => setPassword(event.target.value)}
            aria-label="New password"
            placeholder="New password"
          />
          <input
            type="password"
            autoComplete="new-password"
            minLength={8}
            required
            value={confirm}
            onChange={(event) => setConfirm(event.target.value)}
            aria-label="Confirm new password"
            placeholder="Confirm new password"
          />
          {error && <p role="alert" className="site-form-error">{error}</p>}
          <button type="submit" disabled={busy} className="site-button site-primary">
            {busy && <Loader2 size={17} className="animate-spin" />}
            Update password
          </button>
        </form>
      </section>
    </main>
  );
}
