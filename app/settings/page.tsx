'use client';

import { useEffect, useMemo, useState } from 'react';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { ArrowLeft, CreditCard, Loader2, LogOut } from 'lucide-react';
import styles from './settings.module.css';
import { createClient } from '@/lib/supabase/client';
import { MAX_PERSONAL_INSTRUCTIONS } from '@/lib/chat/personal-instructions';
import { readChatPreferences } from '@/lib/chat/preferences';
import { DEBUG_ENABLE_EVENT } from '@/lib/debug/events';

type Subscription = {
  plan: 'free' | 'pro' | 'unlimited';
  status: string;
  stripe_customer_id: string | null;
  current_period_end: string | null;
  cancel_at_period_end: boolean;
};

function effectivePlan(subscription: Subscription | null) {
  if (
    subscription &&
    (subscription.status === 'active' || subscription.status === 'trialing') &&
    (subscription.plan === 'pro' || subscription.plan === 'unlimited')
  ) {
    return subscription.plan;
  }
  return 'free' as const;
}

function messageLimit(plan: 'free' | 'pro' | 'unlimited') {
  if (plan === 'pro') return 1000;
  if (plan === 'unlimited') return 100000;
  return 10;
}

export default function SettingsPage() {
  const router = useRouter();
  const supabase = useMemo(() => createClient(), []);
  const [userId, setUserId] = useState<string | null>(null);
  const [instructions, setInstructions] = useState('');
  const [ideaButtons, setIdeaButtons] = useState(true);
  const [ideaButtonsAvailable, setIdeaButtonsAvailable] = useState(true);
  const [autoReadResponses, setAutoReadResponses] = useState(false);
  const [autoReadResponsesAvailable, setAutoReadResponsesAvailable] = useState(true);
  const [savingPreferences, setSavingPreferences] = useState(false);
  const [preferencesStatus, setPreferencesStatus] = useState('');
  const [preferencesUnavailable, setPreferencesUnavailable] = useState(false);
  const [email, setEmail] = useState<string>('');
  const [subscription, setSubscription] = useState<Subscription | null>(null);
  const [messagesUsed, setMessagesUsed] = useState(0);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [billingBusy, setBillingBusy] = useState(false);
  const [checkoutReturn, setCheckoutReturn] = useState<'checking' | 'active' | 'pending' | null>(null);
  const [error, setError] = useState<string | null>(null);

  const plan = effectivePlan(subscription);
  const limit = messageLimit(plan);
  const usagePercent = Math.min(100, Math.round((messagesUsed / limit) * 100));

  useEffect(() => {
    let cancelled = false;
    let planTimer: ReturnType<typeof setTimeout> | undefined;
    const returnedFromCheckout = new URLSearchParams(window.location.search).get('billing') === 'success';

    function loadSubscription(userId: string) {
      return supabase.from('subscriptions')
        .select('plan,status,stripe_customer_id,current_period_end,cancel_at_period_end')
        .eq('user_id', userId)
        .maybeSingle();
    }

    function checkPlan(userId: string, remaining: number) {
      planTimer = setTimeout(async () => {
        const { data, error } = await loadSubscription(userId);
        if (cancelled) return;
        const current = (data as Subscription | null) ?? null;
        if (!error) setSubscription(current);
        if (!error && effectivePlan(current) !== 'free') setCheckoutReturn('active');
        else if (remaining > 1) checkPlan(userId, remaining - 1);
        else setCheckoutReturn('pending');
      }, 2_000);
    }

    async function loadAccount() {
      const { data, error: userError } = await supabase.auth.getUser();
      if (cancelled) return;
      if (userError || !data.user) {
        const next = returnedFromCheckout ? '/settings?billing=success' : '/settings';
        router.replace('/auth?next=' + encodeURIComponent(next));
        return;
      }

      const monthStart = `${new Date().toISOString().slice(0, 7)}-01`;
      const [subscriptionResult, usageResult, preferencesResult] = await Promise.all([
        loadSubscription(data.user.id),
        supabase
          .from('usage_monthly')
          .select('messages_used')
          .eq('user_id', data.user.id)
          .eq('month_start', monthStart)
          .maybeSingle(),
        readChatPreferences(supabase, data.user.id),
      ]);

      if (cancelled) return;
      setUserId(data.user.id);
      if (preferencesResult.error) {
        setPreferencesUnavailable(true);
        setPreferencesStatus('Chat preferences could not be loaded. Reload before editing.');
      } else {
        setInstructions(preferencesResult.data?.system_instructions ?? '');
        setIdeaButtons(preferencesResult.data?.chat_idea_buttons !== false);
        setIdeaButtonsAvailable(preferencesResult.ideaButtonsAvailable);
        setAutoReadResponses(preferencesResult.data?.auto_read_responses === true);
        setAutoReadResponsesAvailable(preferencesResult.autoReadResponsesAvailable);
      }
      setEmail(data.user.email ?? '');
      const current = (subscriptionResult.data as Subscription | null) ?? null;
      if (subscriptionResult.error) setError(subscriptionResult.error.message);
      else setSubscription(current);
      if (returnedFromCheckout) {
        const active = !subscriptionResult.error && effectivePlan(current) !== 'free';
        setCheckoutReturn(active ? 'active' : 'checking');
        if (!active) checkPlan(data.user.id, 10);
      }
      if (usageResult.error) setError(usageResult.error.message);
      else setMessagesUsed(Number(usageResult.data?.messages_used ?? 0));
      setLoading(false);
    }

    void loadAccount();
    return () => {
      cancelled = true;
      clearTimeout(planTimer);
    };
  }, [router, supabase]);

  async function savePreferences(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!userId || savingPreferences || preferencesUnavailable) return;
    setSavingPreferences(true);
    setPreferencesStatus('');
    try {
      const { error: saveError } = await supabase.from('user_settings').upsert({
        user_id: userId,
        system_instructions: instructions.trim().slice(0, MAX_PERSONAL_INSTRUCTIONS),
        ...(ideaButtonsAvailable ? { chat_idea_buttons: ideaButtons } : {}),
        ...(autoReadResponsesAvailable ? { auto_read_responses: autoReadResponses } : {}),
      }, { onConflict: 'user_id' });
      setPreferencesStatus(saveError ? 'Could not save preferences. Please try again.' : 'Preferences saved.');
    } catch {
      setPreferencesStatus('Could not save preferences. Please try again.');
    } finally {
      setSavingPreferences(false);
    }
  }

  async function signOut() {
    setBusy(true);
    await supabase.auth.signOut();
    router.replace('/auth');
    router.refresh();
  }

  async function manageBilling() {
    setBillingBusy(true);
    setError(null);
    try {
      const response = await fetch('/api/billing/portal', { method: 'POST' });
      const data = await response.json();
      if (!response.ok || !data.url) throw new Error(data.error ?? 'Could not open billing portal.');
      window.open(data.url, '_self');
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Could not open billing portal.');
      setBillingBusy(false);
    }
  }

  return (
    <main className={`site-paper ${styles.page}`}>
      <div className={styles.content}>
        <Link href="/chat" className={styles.back}><ArrowLeft size={18} aria-hidden="true" /> Back to chat</Link>
        <header className={styles.heading}>
          <h1>Settings</h1>
          <p>Manage your account, plan, and chat preferences.</p>
        </header>

        {checkoutReturn && (
          <p role="status" className="mt-5 rounded-2xl border border-teal-300/20 bg-teal-300/10 p-3 text-sm text-teal-100">
            {checkoutReturn === 'active'
              ? 'Your paid plan is active.'
              : checkoutReturn === 'checking'
                ? 'Checking whether your paid plan is active…'
                : 'Your plan is still pending. If you completed checkout, refresh Settings in a moment.'}
          </p>
        )}
        {error && <p className="mt-5 rounded-2xl border border-red-300/20 bg-red-300/10 p-3 text-sm text-red-100">{error}</p>}

        <section className={styles.section}>
          <h2 className={styles.sectionLabel}>Signed in as</h2>
          <p className={styles.email}>{loading ? 'Loading…' : email || 'Unknown account'}</p>
        </section>

        <section className={styles.section}>
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <p className={styles.sectionLabel}>Current plan</p>
              <h2 className="mt-2 text-2xl font-semibold capitalize">{loading ? 'Loading…' : plan}</h2>
              <p className="mt-1 text-sm text-slate-400">
                {loading ? 'Checking your subscription…' : plan === 'free'
                  ? '10 AI messages per month.'
                  : plan === 'pro'
                    ? '1,000 AI messages per month.'
                    : 'Up to 100,000 AI messages per month under the fair-use limit.'}
              </p>
            </div>
            <Link href="/pricing" className={styles.primary}>
              Compare plans
            </Link>
          </div>

          <div className="mt-7">
            <div className="mb-2 flex justify-between text-xs text-slate-400">
              <span>This month</span>
              <span>{loading ? 'Checking usage…' : `${messagesUsed.toLocaleString()} / ${limit.toLocaleString()}`}</span>
            </div>
            <div className={styles.usageTrack} role="progressbar" aria-label="Monthly message usage"
              aria-valuemin={0} aria-valuemax={100} aria-valuenow={loading ? undefined : usagePercent}
              aria-valuetext={loading ? 'Checking usage' : `${messagesUsed.toLocaleString()} of ${limit.toLocaleString()} messages used`}>
              <div className={styles.usageFill} style={{ width: loading ? '0%' : `${usagePercent}%` }} />
            </div>
          </div>

          {subscription?.current_period_end && plan !== 'free' && (
            <p className="mt-4 text-xs text-slate-400">
              Current billing period ends {new Date(subscription.current_period_end).toLocaleDateString()}.
              {subscription.cancel_at_period_end ? ' Your subscription is set to cancel at the end of the period.' : ''}
            </p>
          )}

          {subscription?.stripe_customer_id && (
            <button
              type="button"
              disabled={billingBusy}
              onClick={() => void manageBilling()}
              className={`mt-5 ${styles.secondary}`}
            >
              {billingBusy ? <Loader2 size={17} className="animate-spin" /> : <CreditCard size={17} />}
              Manage billing
            </button>
          )}
        </section>

        <section className={styles.section} aria-labelledby="chat-preferences-heading">
          <h2 id="chat-preferences-heading" className="font-semibold">Chat preferences</h2>
          <form onSubmit={savePreferences} className="mt-3 space-y-3">
            <label className="block text-sm text-slate-300" htmlFor="personal-instructions">How should ChatOTL respond?</label>
            <p id="instructions-hint" className="text-sm text-slate-400">
              Set a default tone, level of detail, or answer format. You can ask for something different in any chat.
            </p>
            <textarea id="personal-instructions" aria-describedby="instructions-hint instructions-count" rows={5}
              maxLength={MAX_PERSONAL_INSTRUCTIONS} value={instructions}
              disabled={loading || savingPreferences || preferencesUnavailable}
              onChange={(event) => { setInstructions(event.target.value); setPreferencesStatus(''); }}
              className={styles.instructions} />
            <p id="instructions-count" className={styles.count}>{instructions.length.toLocaleString()} / {MAX_PERSONAL_INSTRUCTIONS.toLocaleString()} characters</p>
            <label className={styles.preferenceToggle}>
              <input type="checkbox" checked={ideaButtons}
                disabled={loading || savingPreferences || preferencesUnavailable || !ideaButtonsAvailable}
                aria-describedby={ideaButtonsAvailable ? undefined : 'idea-buttons-status'}
                onChange={(event) => { setIdeaButtons(event.target.checked); setPreferencesStatus(''); }}
                className="h-5 w-5 shrink-0 accent-teal-200" />
              Offer idea buttons in new chat replies
            </label>
            {!ideaButtonsAvailable && (
              <p id="idea-buttons-status" className="text-sm text-slate-400">The idea button setting is temporarily unavailable.</p>
            )}
            <label className={styles.preferenceToggle}>
              <input type="checkbox" checked={autoReadResponses}
                disabled={loading || savingPreferences || preferencesUnavailable || !autoReadResponsesAvailable}
                aria-describedby={autoReadResponsesAvailable ? 'auto-read-hint' : 'auto-read-status'}
                onChange={(event) => { setAutoReadResponses(event.target.checked); setPreferencesStatus(''); }}
                className="h-5 w-5 shrink-0 accent-teal-200" />
              Automatically read AI responses aloud
            </label>
            <p id="auto-read-hint" className="text-sm text-slate-400">
              ChatOTL will speak each new reply after it finishes generating, using the speech voice provided by your browser. On iPhone and iPad, tap or type in the chat once after opening it to enable speech for that page.
            </p>
            {!autoReadResponsesAvailable && (
              <p id="auto-read-status" className="text-sm text-slate-400">Automatic read-aloud is unavailable until the latest settings migration is applied.</p>
            )}
            <div className="flex flex-wrap items-center gap-3">
              <button type="submit" disabled={loading || savingPreferences || preferencesUnavailable || !userId}
                className={styles.primary}>
                {savingPreferences ? 'Saving…' : 'Save preferences'}
              </button>
              <p role="status" className="text-sm text-slate-300">{preferencesStatus}</p>
            </div>
          </form>
        </section>
        <section className={styles.section}>
          <h2 className="font-semibold">Account</h2>
          <button
            type="button"
            disabled={busy}
            onClick={() => void signOut()}
            className={`mt-4 ${styles.secondary}`}
          >
            {busy ? <Loader2 size={17} className="animate-spin" /> : <LogOut size={17} />}
            Sign out
          </button>
        </section>
        <section className={styles.section} aria-labelledby="diagnostics-heading">
          <h2 id="diagnostics-heading" className="font-semibold">Diagnostics</h2>
          <p className="mt-2 text-sm text-slate-400">Optional troubleshooting tools for reporting issues.</p>
          <button type="button" onClick={() => window.dispatchEvent(new Event(DEBUG_ENABLE_EVENT))}
            className={`mt-3 ${styles.secondary}`}>Enable temporary developer console</button>
        </section>
      </div>
    </main>
  );
}
