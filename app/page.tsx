import type { Metadata } from 'next';
import Link from 'next/link';
import { ArrowDown, ArrowRight, ArrowUpRight, Files, GitBranch, Image, Lock, Search, Sparkles } from 'lucide-react';
import { Brand, PublicHeader, PublicFooter } from './site-chrome';
import ExamplePreview from './example-preview';

export const metadata: Metadata = {
  title: 'ChatOTL — Private AI for everyday life',
  description: 'Make sense of files, find answers on the web, create visuals, and pick up ideas where you left off.',
  alternates: { canonical: '/' },
};

const features = [
  { title: 'Make sense of files', copy: 'Drop in a PDF or document and ask for the key points, an explanation, or a next step.', icon: Files, tone: 'peach' },
  { title: 'Find current answers', copy: 'Search the web when a question needs up-to-date information and sources you can check.', icon: Search, tone: 'mint' },
  { title: 'Create something visual', copy: 'Turn a written idea into an image without leaving the conversation. Available on paid plans.', icon: Image, tone: 'lilac' },
  { title: 'Bring chats together', copy: 'Use Context Fusion to pull ideas from separate conversations into one new chat.', icon: Sparkles, tone: 'lilac' },
  { title: 'Try a different direction', copy: 'Branch from an earlier reply to explore an alternative and keep the original thread.', icon: GitBranch, tone: 'peach' },
  { title: 'Keep a private workspace', copy: 'Your conversations, files, and saved instructions stay tied to your account.', icon: Lock, tone: 'mint' },
] as const;

export default function Home() {
  return (
    <div className="site-paper">
      <a className="site-skip" href="#main-content">Skip to content</a>
      <PublicHeader home />
      <main id="main-content">
        <section className="site-wrap site-hero" aria-labelledby="home-heading">
          <div className="site-hero-copy">
            <h1 id="home-heading">Make more of <em>what’s on your mind.</em></h1>
            <p>Get unstuck, learn something new, or make something from scratch. ChatOTL brings your AI chats, files, and ideas together in one private workspace.</p>
            <div className="site-actions">
              <Link href="/chat" className="site-button site-primary">Start chatting free <ArrowRight size={19} aria-hidden="true" /></Link>
              <a href="#examples" className="site-button site-quiet">See examples <ArrowDown size={17} aria-hidden="true" /></a>
            </div>
          </div>
          <ExamplePreview />
        </section>

        <section id="features" className="site-wrap site-features" aria-labelledby="features-heading">
          <div className="site-section-head">
            <h2 id="features-heading">From first question to finished idea.</h2>
            <p>Start with a simple question. Keep going with the tools you need as the idea takes shape.</p>
          </div>
          <div className="site-feature-grid">
            {features.map(({ title, copy, icon: Icon, tone }) => (
              <article key={title} className="site-feature">
                <span className={`site-feature-icon site-${tone}`}><Icon size={23} strokeWidth={1.7} aria-hidden="true" /></span>
                <h3>{title}</h3>
                <p>{copy}</p>
              </article>
            ))}
          </div>
        </section>

        <section className="site-wrap site-bottom" aria-labelledby="start-heading">
          <div className="site-cta">
            <Brand markOnly />
            <h2 id="start-heading">What’s on your mind today?</h2>
            <div className="site-actions">
              <Link href="/chat" className="site-button site-dark">Start chatting free <ArrowRight size={18} aria-hidden="true" /></Link>
              <Link href="/pricing" className="site-button site-quiet">See plans <ArrowUpRight size={17} aria-hidden="true" /></Link>
            </div>
          </div>
        </section>
      </main>
      <PublicFooter />
    </div>
  );
}
