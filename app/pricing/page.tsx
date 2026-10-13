'use client';

import { useEffect, useState } from 'react';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { Check, Loader2, Sparkles } from 'lucide-react';

type PaidPlan = 'pro' | 'unlimited';

const plans = [
  {
    id: 'free',
    name: 'Free',
    price: '$0',
    suffix: '/month',
    yearlyPrice: '$0',
    description: 'A private AI workspace for light everyday use.',
    features: ['10 AI messages per month', 'Conversation history', 'Context Fusion', 'File-grounded chat'],
    cta: 'Start free',
  },
  {
    id: 'pro',
    name: 'Pro',
    price: '$9.99',
    yearlyPrice: '$99',
    suffix: '/month',
    description: 'For people who use ChatOTL as a regular assistant.',
    features: ['1,000 AI messages per month', 'Everything in Free', 'FLUX.2 image generation', 'Private file storage and RAG'],
    cta: 'Choose Pro',
    featured: true,
  },
  {
    id: 'unlimited',
    name: 'Unlimited',
    price: '$24.99',
    yearlyPrice: '$249',
    suffix: '/month',
    description: 'For heavy daily use with the highest practical allowance.',
    features: ['Fair-use unlimited AI messaging', 'Everything in Pro', 'FLUX.2 image generation', 'Highest usage allowance'],
    cta: 'Choose Unlimited',
  },
] as const;

export default function PricingPage() {
  const router = useRouter();
  const [interval, setInterval] = useState<'month' | 'year'>('month');
  const [busyPlan, setBusyPlan] = useState<PaidPlan | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [checkoutAvailable, setCheckoutAvailable] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    void fetch('/api/billing/checkout', { cache: 'no-store', signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) return;
        const status = (await response.json()) as { enabled?: boolean };
        setCheckoutAvailable(status.enabled === true);
      })
      .catch(() => { /* Fail closed if checkout availability cannot be verified. */ });
    return () => controller.abort();
  }, []);

  async function checkout(plan: PaidPlan) {
    setBusyPlan(plan);
    setError(null);

    try {
      const response = await fetch('/api/billing/checkout', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ plan, interval }),
      });
      const data = await response.json();

      if (response.status === 401) {
        router.push(`/auth?next=${encodeURIComponent('/pricing')}`);
        return;
      }
      if (!response.ok || !data.url) throw new Error(data.error ?? 'Could not start checkout.');
      window.open(data.url, '_self');
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Could not start checkout.');
      setBusyPlan(null);
    }
  }

  return (
    <main className="min-h-screen bg-[#080b12] px-5 py-10 text-white sm:px-8">
      <div className="mx-auto max-w-6xl">
        <nav className="flex items-center justify-between">
          <Link href="/" className="flex items-center gap-3 font-semibold">
            <span className="grid h-9 w-9 place-items-center rounded-2xl border border-cyan-300/30 bg-cyan-300/10 text-cyan-200">OTL</span>
            ChatOTL
          </Link>
          <Link href="/chat" className="rounded-full border border-white/10 px-4 py-2 text-sm text-slate-200 hover:bg-white/5">
            Back to chat
          </Link>
        </nav>

        <header className="mx-auto max-w-3xl py-16 text-center">
          <p className="mx-auto inline-flex items-center gap-2 rounded-full border border-cyan-300/20 bg-cyan-300/10 px-4 py-2 text-sm text-cyan-100">
            <Sparkles size={15} /> Simple plans. Monthly or yearly.
          </p>
          <h1 className="mt-6 text-4xl font-semibold tracking-tight sm:text-6xl">Use ChatOTL as much as you actually need.</h1>
          <p className="mt-5 text-lg leading-8 text-slate-300">Your plan controls monthly AI-message limits. Pro and Unlimited also unlock FLUX.2 image generation.</p>
        </header>

        <div className="mb-8 flex justify-center">
          <div aria-label="Billing frequency" className="inline-flex rounded-2xl border border-white/10 bg-white/5 p-1">
            <button type="button" aria-pressed={interval === 'month'} onClick={() => setInterval('month')}
              className={`rounded-xl px-5 py-2 text-sm ${interval === 'month' ? 'bg-cyan-200 font-semibold text-slate-950' : 'text-slate-200'}`}>Monthly</button>
            <button type="button" aria-pressed={interval === 'year'} onClick={() => setInterval('year')}
              className={`rounded-xl px-5 py-2 text-sm ${interval === 'year' ? 'bg-cyan-200 font-semibold text-slate-950' : 'text-slate-200'}`}>Yearly · save 17%</button>
          </div>
        </div>

        {!checkoutAvailable && (
          <p role="status" className="mx-auto mb-5 max-w-2xl text-center text-sm text-slate-300">
            Paid upgrades are temporarily paused on the new ChatOTL app while we verify billing for the new site. No payments are being accepted here yet.
          </p>
        )}

        {error && <p className="mx-auto mb-5 max-w-2xl rounded-2xl border border-red-300/20 bg-red-300/10 p-3 text-center text-sm text-red-100">{error}</p>}

        <section className="grid gap-5 lg:grid-cols-3">
          {plans.map((plan) => (
            <article
              key={plan.id}
              className={`relative rounded-[2rem] border p-7 ${
                'featured' in plan && plan.featured
                  ? 'border-cyan-300/30 bg-cyan-300/[.07] shadow-2xl shadow-cyan-950/30'
                  : 'border-white/10 bg-white/[.035]'
              }`}
            >
              {'featured' in plan && plan.featured && (
                <span className="absolute right-6 top-6 rounded-full bg-cyan-200 px-3 py-1 text-xs font-semibold text-slate-950">Most popular</span>
              )}
              <h2 className="text-2xl font-semibold">{plan.name}</h2>
              <p className="mt-5 text-4xl font-semibold">{interval === 'year' ? plan.yearlyPrice : plan.price}<span className="text-base font-normal text-slate-400">{plan.id === 'free' ? '/month' : interval === 'year' ? '/year' : '/month'}</span></p>
              <p className="mt-3 min-h-14 text-sm leading-6 text-slate-300">{plan.description}</p>
              <ul className="mt-7 space-y-3 text-sm text-slate-200">
                {plan.features.map((feature) => (
                  <li key={feature} className="flex gap-2"><Check size={16} className="mt-0.5 flex-none text-cyan-200" /> {feature}</li>
                ))}
              </ul>

              {plan.id === 'free' ? (
                <Link href="/chat" className="mt-8 flex w-full items-center justify-center rounded-2xl border border-white/10 bg-white/10 px-4 py-3 font-semibold hover:bg-white/15">
                  {plan.cta}
                </Link>
              ) : (
                <button
                  type="button"
                  disabled={busyPlan !== null || !checkoutAvailable}
                  onClick={() => void checkout(plan.id)}
                  className={`mt-8 flex w-full items-center justify-center gap-2 rounded-2xl px-4 py-3 font-semibold disabled:opacity-50 ${
                    'featured' in plan && plan.featured ? 'bg-cyan-200 text-slate-950' : 'bg-white text-slate-950'
                  }`}
                >
                  {busyPlan === plan.id && <Loader2 size={16} className="animate-spin" />}
                  {checkoutAvailable ? plan.cta : 'Upgrades temporarily paused'}
                </button>
              )}
            </article>
          ))}
        </section>

        <section aria-labelledby="plan-comparison-heading" className="mt-10">
          <h2 id="plan-comparison-heading" className="mb-5 text-center text-2xl font-semibold">Compare plans</h2>
          <div className="grid gap-3 sm:grid-cols-3">
            {plans.map((plan) => (
              <article key={plan.id} className="rounded-2xl border border-white/10 bg-white/[.035] p-5">
                <h3 className="mb-3 font-semibold text-cyan-100">{plan.name}</h3>
                <ul className="space-y-2 text-sm text-slate-300">
                  {plan.features.map((feature) => (
                    <li key={feature} className="flex items-start gap-2">
                      <Check size={15} className="mt-0.5 shrink-0 text-cyan-200" />
                      <span>{feature}</span>
                    </li>
                  ))}
                </ul>
              </article>
            ))}
          </div>
        </section>

        <p className="mx-auto mt-8 max-w-3xl text-center text-xs leading-6 text-slate-500">
          Unlimited is subject to fair-use controls designed to protect service reliability. Subscription state and limits are enforced server-side rather than trusted from the browser.
        </p>
      </div>
    </main>
  );
}
