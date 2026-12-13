import Link from 'next/link';
import Image from 'next/image';

export function Brand({ markOnly = false }: { markOnly?: boolean }) {
  return (
    <span className="site-brand" aria-hidden={markOnly || undefined}>
      <Image src="/chatotl-icon-white.webp" className="site-mark" width={36} height={36} alt="" aria-hidden="true" unoptimized />
      {!markOnly && <span>ChatOTL</span>}
    </span>
  );
}

export function PublicHeader({ home = false, current }: { home?: boolean; current?: 'pricing' | 'research' }) {
  return (
    <header className="site-wrap site-header">
      <Link href="/" aria-label="ChatOTL home"><Brand /></Link>
      <nav aria-label="Main navigation" className="site-nav">
        {!home && <Link href="/#features" className="site-nav-features">Features</Link>}
        <Link href="/research" aria-current={current === 'research' ? 'page' : undefined}>Research</Link>
        <Link href="/pricing" aria-current={current === 'pricing' ? 'page' : undefined}>Pricing</Link>
        <Link href="/auth" className="site-button site-nav-signin">Sign in</Link>
      </nav>
    </header>
  );
}

export function PublicFooter({ compact = false }: { compact?: boolean }) {
  return (
    <footer className="site-wrap site-footer">
      <div>{!compact && <Link href="/" aria-label="ChatOTL home"><Brand /></Link>}<p>Operated by Jonathan Thompson</p></div>
      <nav aria-label="Site links">
        <Link href="/research">Model research</Link>
        <Link href="/privacy">Privacy</Link>
        <Link href="/terms">Terms</Link>
        <a href="mailto:bottinoaks6@gmail.com">Contact</a>
      </nav>
    </footer>
  );
}
