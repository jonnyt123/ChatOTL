import type { Metadata } from 'next';
import { getSiteUrl } from '@/lib/site-url';
import './globals.css';
import './site.css';

const siteUrl = getSiteUrl();

export const metadata: Metadata = {
  title: 'ChatOTL — Private AI for everyday life',
  description: 'Private AI chat for everyday questions, files, web search, image generation, branching, saved instructions, and context fusion.',
  metadataBase: new URL(siteUrl),
  openGraph: {
    title: 'ChatOTL — Private AI chat',
    description: 'Make sense of files, find answers, and pick up ideas where you left off.',
    url: siteUrl,
    siteName: 'ChatOTL',
    type: 'website',
  },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
