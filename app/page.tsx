import type { Metadata } from 'next';
import Link from 'next/link';
import { ArrowRight } from 'lucide-react';
import { Brand, PublicHeader, PublicFooter } from './site-chrome';
import HomeDemo from './home-demo';
import { getPluginAvailability } from '@/lib/chat/plugin-availability';

export const dynamic = 'force-dynamic';

export const metadata: Metadata = {
  title: 'ChatOTL — Private AI for everyday life',
  description: 'Ask questions, work with files and build on conversations in your own private AI workspace. Start free.',
  openGraph: {
    title: 'ChatOTL — Your AI. Your space.',
    description: 'Ask questions, work with files and build on conversations in your own private AI workspace. Start free.',
    url: '/',
    siteName: 'ChatOTL',
    type: 'website',
  },
  alternates: { canonical: '/' },
};

export default function Home() {
  const plugins = getPluginAvailability();
  return (
    <div className="site-paper site-home">
      <a className="site-skip" href="#main-content">Skip to content</a>
      <PublicHeader home />
      <main id="main-content" className="site-wrap site-home-main">
        <section className="site-home-hero" aria-labelledby="home-heading">
          <Brand markOnly />
          <h1 id="home-heading">Your AI. <em>Your space.</em></h1>
          <p>Ask questions, work with files and build on your conversations in one private AI workspace. Start free.</p>
          <Link href="/auth?mode=signup&next=%2Fchat" prefetch={false} className="site-button site-primary" aria-describedby="home-free-allowance">Start chatting free <ArrowRight size={18} aria-hidden="true" /></Link>
          <div id="home-free-allowance" className="mt-2 text-xs text-[var(--brand-muted)]">10 AI messages per month on Free</div>
        </section>
        <HomeDemo />
        <section id="features" className="site-home-features" aria-label="What you can do with ChatOTL">
          <p>Ask questions · Upload files · Explore new directions without losing your original chat{plugins.webSearch && ' · Search the web'}{plugins.imageGeneration && ' · Create images on paid plans'}</p>
        </section>
      </main>
      <PublicFooter compact />
    </div>
  );
}
