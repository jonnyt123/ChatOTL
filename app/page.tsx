import type { Metadata } from 'next';
import Link from 'next/link';
import { ArrowRight, ChevronDown } from 'lucide-react';
import { PublicHeader, PublicFooter } from './site-chrome';
import ExamplePreview from './example-preview';
import { getPluginAvailability } from '@/lib/chat/plugin-availability';

export const dynamic = 'force-dynamic';

export const metadata: Metadata = {
  title: 'ChatOTL — Private AI for everyday life',
  description: 'Chat, work with files and explore ideas in your own AI workspace.',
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
          <h1 id="home-heading">Your AI. <em>Your space.</em></h1>
          <p>Private AI chat for your questions, files and ideas. Start free with your own account.</p>
          <Link href="/auth?mode=signup&next=%2Fchat" prefetch={false} className="site-button site-primary">Start chatting free <ArrowRight size={18} aria-hidden="true" /></Link>
        </section>
        <details className="site-home-demo" id="examples">
          <summary>See an example <ChevronDown size={16} aria-hidden="true" /></summary>
          <ExamplePreview />
        </details>
        <section id="features" className="site-home-features" aria-label="What you can do with ChatOTL">
          <p>Ask questions · Upload files · Connect conversations{plugins.webSearch && ' · Search the web'}{plugins.imageGeneration && ' · Create images on paid plans'}</p>
        </section>
      </main>
      <PublicFooter compact />
    </div>
  );
}
