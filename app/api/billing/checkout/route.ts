import { NextResponse } from 'next/server';
import { getSiteUrl } from '@/lib/site-url';
import { createAdminClient } from '@/lib/supabase/admin';
import { createClient } from '@/lib/supabase/server';
import { getStripe, priceIdForPlan, type PaidPlan } from '@/lib/stripe';

export async function POST(request: Request) {
  try {
    const supabase = await createClient();
    const {
      data: { user },
    } = await supabase.auth.getUser();

    if (!user) return NextResponse.json({ error: 'Unauthorized.' }, { status: 401 });

    const body = await request.json();
    const plan = body.plan === 'pro' || body.plan === 'unlimited' ? (body.plan as PaidPlan) : null;
    if (!plan) return NextResponse.json({ error: 'Choose Pro or Unlimited.' }, { status: 400 });

    const interval = body.interval === 'year' ? 'year' : 'month';
    const stripe = getStripe();
    const admin = createAdminClient();
    const priceId = priceIdForPlan(plan, interval);
    const siteUrl = getSiteUrl();

    const { data: subscriptionRow } = await admin
      .from('subscriptions')
      .select('stripe_customer_id')
      .eq('user_id', user.id)
      .maybeSingle();

    let customerId = subscriptionRow?.stripe_customer_id as string | null | undefined;
    if (!customerId) {
      const customer = await stripe.customers.create({
        email: user.email ?? undefined,
        metadata: { supabase_user_id: user.id },
      });
      customerId = customer.id;

      const { error: customerSaveError } = await admin.from('subscriptions').upsert(
        {
          user_id: user.id,
          plan: 'free',
          status: 'inactive',
          stripe_customer_id: customerId,
          updated_at: new Date().toISOString(),
        },
        { onConflict: 'user_id' },
      );
      if (customerSaveError) throw customerSaveError;
    }

    const session = await stripe.checkout.sessions.create({
      mode: 'subscription',
      customer: customerId,
      line_items: [{ price: priceId, quantity: 1 }],
      allow_promotion_codes: true,
      success_url: `${siteUrl}/settings?billing=success`,
      cancel_url: `${siteUrl}/pricing?billing=cancelled`,
      metadata: {
        userId: user.id,
        plan,
      },
      subscription_data: {
        metadata: {
          userId: user.id,
          plan,
        },
      },
    });

    if (!session.url) throw new Error('Stripe did not return a checkout URL.');
    return NextResponse.json({ url: session.url });
  } catch (error) {
    console.error('[ChatOTL] Checkout failed:', error);
    return NextResponse.json(
      { error: 'Could not start checkout.' },
      { status: 500 },
    );
  }
}
