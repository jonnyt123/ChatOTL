import type { Metadata } from 'next';
import Link from 'next/link';
import { ArrowRight } from 'lucide-react';
import { Brand, PublicHeader, PublicFooter } from './site-chrome';
import HomeDemo from './home-demo';
import { productionDisclosure, researchModels } from '@/lib/model-research';
import { getSiteUrl } from '@/lib/site-url';
import { getPluginAvailability } from '@/lib/chat/plugin-availability';

export const dynamic = 'force-dynamic';

export const metadata: Metadata = {
  title: 'ChatOTL — Private AI workspace & independent model research',
  description: 'ChatOTL is a private AI workspace backed by DeepSeek today, with independently developed language models and neural architectures in research.',
  openGraph: {
    title: 'ChatOTL — Private AI & independent model research',
    description: 'ChatOTL is a private AI workspace backed by DeepSeek today, with independently developed language models and neural architectures in research.',
    url: '/',
    siteName: 'ChatOTL',
    type: 'website',
  },
  twitter: { card: 'summary', title: 'ChatOTL — Independent AI research', description: 'A private AI workspace today. Our own language models in research.' },
  alternates: { canonical: '/' },
};

export default function Home() {
  const plugins = getPluginAvailability();
  return (
    <div className="site-paper site-home">
      <a className="site-skip" href="#main-content">Skip to content</a>
      <PublicHeader home />
      <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: JSON.stringify({ '@context': 'https://schema.org', '@type': 'Organization', name: 'ChatOTL', url: getSiteUrl(), description: 'Independent AI workspace and language-model research project.', sameAs: ['https://github.com/jonnyt123/ChatOTL'] }).replace(/</g, '\\u003c') }} />
      <main id="main-content" className="site-wrap site-home-main">
        <section className="site-home-hero" aria-labelledby="home-heading">
          <Brand markOnly />
          <h1 id="home-heading">Your AI. <em>Your space.</em></h1>
          <p>A private AI workspace today. Our own language models in development.</p>
          <Link href="/auth?mode=signup&next=%2Fchat" prefetch={false} className="site-button site-primary" aria-describedby="home-free-allowance">Start chatting free <ArrowRight size={18} aria-hidden="true" /></Link>
          <div id="home-free-allowance" className="mt-2 text-xs text-[var(--brand-muted)]">10 AI messages per month on Free</div>
        </section>
        <HomeDemo />
        <section id="features" className="site-home-features" aria-label="What you can do with ChatOTL">
          <p>Ask questions · Upload files · Connect conversations{plugins.webSearch && ' · Search the web'}{plugins.imageGeneration && ' · Create images on paid plans'}</p>
        </section>
        <section className="site-research-teaser" aria-labelledby="research-teaser-heading">
          <p className="site-research-kicker">Independent AI research</p>
          <h2 id="research-teaser-heading">Building our own AI from the ground up.</h2>
          <p>ChatOTL trains its own experimental language models and develops neural architectures, inference technology and evaluation tools.</p>
          <div className="site-research-teaser-metrics"><span><strong>1.397B</strong> training corpus tokens</span><span><strong>{researchModels[0].perplexity.toFixed(4)}</strong> fixed-panel research perplexity</span></div>
          <p className="site-research-disclosure">{productionDisclosure}</p>
          <Link href="/research" className="site-button site-quiet">Explore our model research <ArrowRight size={17} aria-hidden="true" /></Link>
        </section>
      </main>
      <PublicFooter compact />
    </div>
  );
}
