import Link from 'next/link';

export function Brand({ markOnly = false }: { markOnly?: boolean }) {
  return (
    <span className="site-brand" aria-hidden={markOnly || undefined}>
      <span className="site-mark" aria-hidden="true"><i /><i /><i /></span>
      {!markOnly && <span>ChatOTL</span>}
    </span>
  );
}

export function PublicHeader({ home = false }: { home?: boolean }) {
  return (
    <header className="site-wrap site-header">
      <Link href="/" aria-label="ChatOTL home"><Brand /></Link>
      <nav aria-label="Main navigation" className="site-nav">
        <Link href="/#features" className="site-nav-features">Features</Link>
        <Link href="/pricing" aria-current={home ? undefined : 'page'}>Pricing</Link>
        <Link href="/auth" className="site-button site-nav-signin">Sign in</Link>
      </nav>
    </header>
  );
}

export function PublicFooter() {
  return (
    <footer className="site-wrap site-footer">
      <div><Link href="/" aria-label="ChatOTL home"><Brand /></Link><p>Operated by Jonathan Thompson</p></div>
      <nav aria-label="Legal">
        <Link href="/privacy">Privacy</Link>
        <Link href="/terms">Terms</Link>
        <a href="mailto:bottinoaks6@gmail.com">Contact</a>
      </nav>
    </footer>
  );
}
