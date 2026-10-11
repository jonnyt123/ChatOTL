import Link from 'next/link';
import type { ReactNode } from 'react';

export default function LegalLayout({ children }: { children: ReactNode }) {
  return (
    <main className="mx-auto min-h-screen max-w-3xl px-5 py-10 sm:px-8">
      <Link href="/" className="font-semibold text-cyan-200 hover:text-cyan-100">← ChatOTL home</Link>
      <article className="mt-8 space-y-8 text-slate-300 [&_h1]:text-4xl [&_h1]:font-semibold [&_h1]:text-white [&_h2]:mb-3 [&_h2]:text-xl [&_h2]:font-semibold [&_h2]:text-white [&_p]:leading-7 [&_a]:text-cyan-200 [&_a]:underline [&_ul]:list-disc [&_ul]:space-y-2 [&_ul]:pl-6">
        {children}
      </article>
      <nav aria-label="Legal" className="mt-12 flex flex-wrap gap-5 border-t border-white/10 pt-6 text-sm text-cyan-200">
        <Link href="/privacy">Privacy Policy</Link>
        <Link href="/terms">Terms of Service</Link>
        <a href="mailto:bottinoaks6@gmail.com">Contact</a>
      </nav>
    </main>
  );
}
