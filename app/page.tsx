import type { Metadata } from 'next';
import Link from 'next/link';
import { ArrowDown, ArrowRight, ArrowUpRight, Files, GitBranch, Image, Lock, Plug, Sparkles } from 'lucide-react';
import { Brand, PublicHeader, PublicFooter } from './site-chrome';
import ExamplePreview from './example-preview';

export const metadata: Metadata = {
  title: 'ChatOTL — Private AI for everyday life',
  description: 'A private AI workspace for conversations, files, and ideas.',
  alternates: { canonical: '/' },
};

const features = [
  { title: 'Make sense of files', copy: 'Drop in a PDF or document and ask for the key points, an explanation, or a next step.', icon: Files, tone: 'aqua' },
  { title: 'Choose your tools', copy: 'Open Plugins in the composer to attach a file, create an image, or return to regular chat.', icon: Plug, tone: 'green' },
  { title: 'Create something visual', copy: 'Turn a written idea into an image without leaving the conversation. Available on paid plans.', icon: Image, tone: 'periwinkle' },
  { title: 'Bring chats together', copy: 'Use Context Fusion to pull ideas from separate conversations into one new chat.', icon: Sparkles, tone: 'periwinkle' },
  { title: 'Try a different direction', copy: 'Branch from an earlier reply to explore an alternative and keep the original thread.', icon: GitBranch, tone: 'aqua' },
  { title: 'Keep a private workspace', copy: 'Your conversations, files, and saved instructions stay tied to your account.', icon: Lock, tone: 'green' },
] as const;

export default function Home() {
  return (
    <div className="site-paper">
      <a className="site-skip" href="#main-content">Skip to content</a>
      <PublicHeader home />
      <main id="main-content">
        <section className="site-wrap site-hero" aria-labelledby="home-heading">
          <div className="site-hero-copy">
            <div className="site-privacy-note"><Lock size={16} aria-hidden="true" /> Private AI workspace</div>
            <h1 id="home-heading">A space for <em>your ideas.</em></h1>
            <p>Chat, work through a file, or create an image. Pick the tool you need and keep the conversation in your workspace.</p>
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
