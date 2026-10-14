import Link from 'next/link';
import type { Metadata } from 'next';

export const metadata: Metadata = {
  alternates: { canonical: '/' },
};
import { ArrowRight, Brain, Files, GitBranch, Image, Lock, Search, Sparkles, type LucideIcon } from 'lucide-react';

type Feature = [title: string, body: string, icon: LucideIcon];
type Plan = [name: string, price: string, tagline: string, bullets: string[]];

const features: Feature[] = [
  ['Combine your chats', 'Pick past conversations and continue in one new chat that already knows the useful context.', Brain],
  ['Ask about files', 'Upload documents, PDFs, images, and supported text files, then ask natural questions.', Files],
  ['Search the web', 'Get current answers with sources when the answer should not come from memory alone.', Search],
  ['Generate images', 'Create visuals from prompts without leaving your workspace.', Image],
  ['Branch replies', 'Try a different direction from an earlier message without losing the original path.', GitBranch],
  ['Private workspace', 'Chats, files, and saved instructions stay tied to your account.', Lock],
];

const plans: Plan[] = [
  ['Free', '$0', '10 messages per month', ['Private AI chat', 'Full conversation history', 'Standard AI access']],
  ['Pro', '$9.99', '1,000 messages per month', ['Everything in Free', 'Priority access where supported', 'More generous limits']],
  ['Unlimited', '$24.99', 'Fair-use unlimited messaging', ['Everything in Pro', 'Highest usage allowance', 'Unlimited badge']],
];

export default function Home() {
  return (
    <main className="min-h-screen overflow-hidden">
      <section className="mx-auto flex w-full max-w-6xl flex-col gap-14 px-5 py-8 sm:px-8 lg:py-12">
        <nav className="flex items-center justify-between">
          <Link href="/" className="flex items-center gap-3 font-semibold tracking-tight">
            <span className="grid h-9 w-9 place-items-center rounded-2xl border border-cyan-300/30 bg-cyan-300/10 text-cyan-200">OTL</span>
            <span>ChatOTL</span>
          </Link>
          <div className="flex items-center gap-3 text-sm text-slate-300">
            <Link href="/pricing" className="hidden hover:text-white sm:inline">Pricing</Link>
            <Link href="/chat" className="rounded-full bg-white px-4 py-2 font-medium text-slate-950">Start chatting</Link>
          </div>
        </nav>

        <div className="grid items-center gap-10 lg:grid-cols-[1.05fr_.95fr]">
          <div className="space-y-7">
            <p className="inline-flex items-center gap-2 rounded-full border border-cyan-300/20 bg-cyan-300/10 px-4 py-2 text-sm text-cyan-100">
              <Sparkles size={16} /> Private AI chat
            </p>
            <h1 className="max-w-3xl text-5xl font-semibold tracking-tight text-white sm:text-6xl lg:text-7xl">
              Ask anything. Then keep the good parts.
            </h1>
            <p className="max-w-2xl text-lg leading-8 text-slate-300">
              ChatOTL is a private AI assistant for everyday questions — search the web, ask about your files, make images, and combine past chats into one conversation.
            </p>
            <div className="flex flex-col gap-3 sm:flex-row">
              <Link href="/chat" className="inline-flex items-center justify-center gap-2 rounded-full bg-cyan-200 px-6 py-3 font-semibold text-slate-950">
                Start chatting free <ArrowRight size={18} />
              </Link>
              <a href="#how-it-works" className="inline-flex items-center justify-center rounded-full border border-white/15 px-6 py-3 font-semibold text-white">
                See how it works
              </a>
            </div>
          </div>

          <div className="rounded-[2rem] border border-white/10 bg-white/[.04] p-4 shadow-2xl shadow-cyan-950/40 backdrop-blur">
            <div className="rounded-[1.5rem] border border-white/10 bg-[#0d1220] p-4">
              <div className="mb-4 flex items-center justify-between border-b border-white/10 pb-3 text-sm text-slate-400">
                <span>Context Fusion</span><span>deepseek-chat</span>
              </div>
              <div className="space-y-3">
                {['Vacation planning', 'Hotel research', 'Budget talk'].map((item) => (
                  <div key={item} className="rounded-2xl border border-cyan-300/10 bg-cyan-300/5 p-4 text-sm text-slate-200">{item}</div>
                ))}
                <div className="rounded-2xl bg-cyan-200 p-4 text-sm font-medium text-slate-950">Combine → one chat that remembers all three.</div>
              </div>
            </div>
          </div>
        </div>

        <section id="how-it-works" className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
          {features.map(([title, body, Icon]) => (
            <article key={title} className="rounded-3xl border border-white/10 bg-white/[.035] p-6">
              <Icon className="mb-5 text-cyan-200" size={24} />
              <h2 className="mb-2 text-xl font-semibold text-white">{title}</h2>
              <p className="leading-7 text-slate-300">{body}</p>
            </article>
          ))}
        </section>

        <section className="grid gap-4 lg:grid-cols-3">
          {plans.map(([name, price, tagline, bullets]) => (
            <article key={name} className="rounded-3xl border border-white/10 bg-white/[.035] p-6">
              <h3 className="text-2xl font-semibold text-white">{name}</h3>
              <p className="mt-4 text-4xl font-semibold">{price}<span className="text-base text-slate-400">/month</span></p>
              <p className="mt-2 text-slate-300">{tagline}</p>
              <ul className="mt-6 space-y-3 text-sm text-slate-300">
                {bullets.map((bullet) => <li key={bullet}>• {bullet}</li>)}
              </ul>
            </article>
          ))}
        </section>
        <footer className="flex flex-wrap items-center justify-between gap-4 border-t border-white/10 pt-6 text-sm text-slate-400">
          <span>ChatOTL · Operated by Jonathan Thompson</span>
          <nav aria-label="Legal" className="flex flex-wrap gap-5">
            <Link href="/privacy" className="hover:text-white">Privacy Policy</Link>
            <Link href="/terms" className="hover:text-white">Terms of Service</Link>
            <a href="mailto:bottinoaks6@gmail.com" className="hover:text-white">Contact</a>
          </nav>
        </footer>
      </section>
    </main>
  );
}
