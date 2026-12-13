'use client';

import { useEffect, useState } from 'react';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { ArrowRight, Check, Loader2 } from 'lucide-react';
import { PAID_PRICE_USD_CENTS } from '@/lib/billing/plan-prices';
import { PublicFooter, PublicHeader } from '../site-chrome';

type PaidPlan = 'pro' | 'unlimited';
type CheckoutReadiness = 'checking' | 'available' | 'paused' | 'unavailable';

const plans = [
  {
    id: 'free',
    name: 'Free',
    description: 'A private AI workspace for light everyday use.',
    features: ['10 AI messages per month', 'Conversation history', 'Context Fusion', 'File-grounded chat'],
    cta: 'Start free',
  },
  {
    id: 'pro',
    name: 'Pro',
    description: 'For people who use ChatOTL as a regular assistant.',
    features: ['1,000 AI messages per month', 'Everything in Free'],
    cta: 'Choose Pro',
    featured: true,
  },
  {
    id: 'unlimited',
    name: 'Unlimited',
    description: 'For heavy daily use with the highest practical allowance.',
    features: ['Up to 100,000 AI messages per month', 'Everything in Pro'],
    cta: 'Choose Unlimited',
  },
] as const;

export default function PricingPage() {
  const router = useRouter();
  const [interval, setInterval] = useState<'month' | 'year'>('month');
  const [busyPlan, setBusyPlan] = useState<PaidPlan | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [checkoutReadiness, setCheckoutReadiness] = useState<CheckoutReadiness>('checking');
  const [readinessAttempt, setReadinessAttempt] = useState(0);
  const checkoutAvailable = checkoutReadiness === 'available';
  const [imageGeneration, setImageGeneration] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    let disposed = false;
    const timeout = setTimeout(() => {
      if (!disposed) setCheckoutReadiness('unavailable');
      controller.abort();
    }, 8000);

    void fetch('/api/billing/checkout', { cache: 'no-store', signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) throw new Error('Availability check failed');
        const status: unknown = await response.json();
        if (disposed || controller.signal.aborted) return;
        if (typeof status !== 'object' || status === null || !('enabled' in status) || typeof status.enabled !== 'boolean') {
          throw new Error('Unexpected checkout availability');
        }
        setCheckoutReadiness(status.enabled ? 'available' : 'paused');
      })
      .catch(() => {
        if (!disposed) setCheckoutReadiness('unavailable');
      })
      .finally(() => clearTimeout(timeout));

    return () => {
      disposed = true;
      clearTimeout(timeout);
      controller.abort();
    };
  }, [readinessAttempt]);

  function retryReadiness() {
    setCheckoutReadiness('checking');
    setReadinessAttempt(attempt => attempt + 1);
  }

  useEffect(() => {
    const controller = new AbortController();
    void fetch('/api/plugins', { cache: 'no-store', signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) return;
        const status = (await response.json()) as { imageGeneration?: boolean };
        if (!controller.signal.aborted) setImageGeneration(status.imageGeneration === true);
      }).catch(() => undefined);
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
    <div className="site-paper">
      <a className="site-skip" href="#main-content">Skip to content</a>
      <PublicHeader current="pricing" />
      <main id="main-content" className="site-wrap site-pricing-body">
        <header className="site-pricing-head">
          <h1>A plan for how you use AI.</h1>
          <p>Start with a free workspace. Paid plans have higher monthly message limits.</p>
        </header>
        <div role="group" aria-label="Billing frequency" className="site-billing-toggle">
          <button type="button" className="site-button" aria-pressed={interval === 'month'} onClick={() => setInterval('month')}>Monthly</button>
          <button type="button" className="site-button" aria-pressed={interval === 'year'} onClick={() => setInterval('year')}>Yearly · save 17%</button>
        </div>

        <div className="site-pricing-note" role="status" aria-atomic="true">
          {checkoutReadiness === 'checking' && <span className="inline-flex items-center justify-center gap-2"><Loader2 size={16} className="motion-safe:animate-spin" aria-hidden="true" /> Checking paid plan availability…</span>}
          {checkoutReadiness === 'paused' && 'Paid upgrades are temporarily paused. You can still start with Free.'}
          {checkoutReadiness === 'unavailable' && 'Could not verify paid plan availability. You can still start with Free.'}
          {checkoutReadiness === 'available' && 'Start free or choose a paid plan when you’re ready.'}
        </div>
        {checkoutReadiness === 'unavailable' && (
          <div className="mb-5 flex justify-center">
            <button type="button" className="site-button site-quiet" onClick={retryReadiness}>Retry availability check</button>
          </div>
        )}
        {error && <p role="alert" className="site-pricing-note site-form-error">{error}</p>}

        <section className="site-plan-grid" aria-label="Available plans">
          {plans.map((plan) => {
            const featured = 'featured' in plan && plan.featured;
            return (
              <article key={plan.id} className={`site-plan${featured ? ' site-plan-highlight' : ''}`}>
                <h2>{plan.name}</h2>
                <p className="site-plan-price">
                  ${(plan.id === 'free' ? 0 : PAID_PRICE_USD_CENTS[plan.id][interval] / 100).toLocaleString('en-US')}
                  <small>{plan.id === 'free' || interval === 'month' ? '/month' : '/year'}</small>
                </p>
                <p>{plan.description}</p>
                <ul>
                  {(plan.id !== 'free' && imageGeneration ? [...plan.features, 'Image generation'] : plan.features).map((feature) => (
                    <li key={feature}><Check size={17} aria-hidden="true" /> {feature}</li>
                  ))}
                </ul>
                {plan.id === 'free' ? (
                  <Link href="/chat" className="site-button site-quiet">
                    {plan.cta} <ArrowRight size={17} aria-hidden="true" />
                  </Link>
                ) : (
                  <button type="button" disabled={busyPlan !== null || !checkoutAvailable}
                    onClick={() => void checkout(plan.id)}
                    className={`site-button ${featured ? 'site-primary' : 'site-quiet'}`}>
                    {busyPlan === plan.id && <Loader2 size={16} className="animate-spin" aria-hidden="true" />}
                    {checkoutReadiness === 'available' ? plan.cta :
                      checkoutReadiness === 'checking' ? 'Checking availability…' :
                      checkoutReadiness === 'paused' ? 'Upgrades temporarily paused' : 'Availability unverified'}
                  </button>
                )}
              </article>
            );
          })}
        </section>
        <p className="site-pricing-note">Live chat uses DeepSeek. Our independently developed models are experimental, not included as selectable plan features. <Link href="/research" className="site-account-link">Read about our research.</Link></p>
        <p className="site-pricing-note">Prices are in USD. Unlimited is subject to fair-use limits.</p>
      </main>
      <PublicFooter />
    </div>
  );
}
