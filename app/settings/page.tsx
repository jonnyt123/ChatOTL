'use client';

import { useEffect, useMemo, useState } from 'react';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { Loader2, LogOut } from 'lucide-react';
import { createClient } from '@/lib/supabase/client';

export default function SettingsPage() {
  const router = useRouter();
  const supabase = useMemo(() => createClient(), []);
  const [email, setEmail] = useState<string>('');
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    supabase.auth.getUser().then(({ data }) => {
      setEmail(data.user?.email ?? '');
      setLoading(false);
    });
  }, [supabase]);

  async function signOut() {
    setBusy(true);
    await supabase.auth.signOut();
    router.replace('/auth');
    router.refresh();
  }

  return (
    <main className="min-h-screen bg-[#080b12] px-4 py-10 text-white">
      <div className="mx-auto max-w-2xl">
        <Link href="/chat" className="text-sm text-cyan-200 hover:text-cyan-100">← Back to chat</Link>
        <h1 className="mt-6 text-3xl font-semibold tracking-tight">Settings</h1>
        <p className="mt-2 text-slate-400">Manage your ChatOTL account.</p>

        <section className="mt-8 rounded-3xl border border-white/10 bg-white/[.045] p-6">
          <p className="text-xs uppercase tracking-wider text-slate-500">Signed in as</p>
          <p className="mt-2 text-sm text-slate-200">{loading ? 'Loading…' : email || 'Unknown account'}</p>

          <button
            type="button"
            disabled={busy}
            onClick={() => void signOut()}
            className="mt-6 flex items-center gap-2 rounded-2xl border border-white/10 bg-white/10 px-4 py-3 text-sm font-medium hover:bg-white/15 disabled:opacity-50"
          >
            {busy ? <Loader2 size={17} className="animate-spin" /> : <LogOut size={17} />}
            Sign out
          </button>
        </section>
      </div>
    </main>
  );
}
