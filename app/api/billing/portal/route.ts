import { NextResponse } from 'next/server';
import { getSiteUrl } from '@/lib/site-url';
import { createAdminClient } from '@/lib/supabase/admin';
import { createClient } from '@/lib/supabase/server';
import { getStripe } from '@/lib/stripe';

export async function POST() {
  try {
    const supabase = await createClient();
    const {
      data: { user },
    } = await supabase.auth.getUser();

    if (!user) return NextResponse.json({ error: 'Unauthorized.' }, { status: 401 });

    const admin = createAdminClient();
    const { data: subscription, error } = await admin
      .from('subscriptions')
      .select('stripe_customer_id')
      .eq('user_id', user.id)
      .maybeSingle();

    if (error) throw error;
    if (!subscription?.stripe_customer_id) {
      return NextResponse.json({ error: 'No Stripe customer exists for this account.' }, { status: 404 });
    }

    const stripe = getStripe();
    const session = await stripe.billingPortal.sessions.create({
      customer: subscription.stripe_customer_id,
      return_url: `${getSiteUrl()}/settings`,
    });

    return NextResponse.json({ url: session.url });
  } catch (error) {
    console.error('[ChatOTL] Billing portal failed:', error);
    return NextResponse.json(
      { error: 'Could not open billing portal.' },
      { status: 500 },
    );
  }
}
