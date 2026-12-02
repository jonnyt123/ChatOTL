import Link from 'next/link';
import type { ReactNode } from 'react';
import { Brand, PublicFooter } from '../site-chrome';

export default function LegalLayout({ children }: { children: ReactNode }) {
  return (
    <div className="site-paper">
      <header className="site-wrap site-header">
        <Link href="/" aria-label="ChatOTL home"><Brand /></Link>
      </header>
      <main className="site-wrap site-legal">
        <article>{children}</article>
      </main>
      <PublicFooter />
    </div>
  );
}
