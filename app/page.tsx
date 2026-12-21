import type { Metadata } from 'next';
import Link from 'next/link';
import { ArrowRight } from 'lucide-react';
import { Brand, PublicHeader, PublicFooter } from './site-chrome';
import HomeDemo from './home-demo';
import { getSiteUrl } from '@/lib/site-url';
import { getPluginAvailability } from '@/lib/chat/plugin-availability';

export const dynamic = 'force-dynamic';

export const metadata: Metadata = {
  title: 'ChatOTL — Private AI workspace',
  description: 'ChatOTL is an independently built AI workspace for conversations, files and projects, with ongoing in-house language model development.',
  openGraph: {
    title: 'ChatOTL — Your AI. Your space.',
    description: 'ChatOTL is an independently built AI workspace for conversations, files and projects, with ongoing in-house language model development.',
    url: '/',
    siteName: 'ChatOTL',
    type: 'website',
  },
  twitter: { card: 'summary', title: 'ChatOTL — Your AI. Your space.', description: 'ChatOTL is an independently built AI workspace for conversations, files and projects, with ongoing in-house language model development.' },
  alternates: { canonical: '/' },
};

export default function Home() {
  const plugins = getPluginAvailability();
  return (
    <div className="site-paper site-home">
      <a className="site-skip" href="#main-content">Skip to content</a>
      <PublicHeader home />
      <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: JSON.stringify({ '@context': 'https://schema.org', '@type': 'Organization', name: 'ChatOTL', url: getSiteUrl(), description: 'Independently built AI workspace with in-house language model development.', sameAs: ['https://github.com/jonnyt123/ChatOTL'] }).replace(/</g, '\\u003c') }} />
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
        <p className="site-home-technology">Independently built, with our own AI technology in development. <Link href="/research">Our technology</Link></p>
      </main>
      <PublicFooter compact />
    </div>
  );
}
