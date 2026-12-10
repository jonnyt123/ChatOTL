import type { Metadata } from 'next';
import { getSiteUrl } from '@/lib/site-url';
import './globals.css';
import './site.css';
import DeveloperConsole from './developer-console';

const siteUrl = getSiteUrl();

export const metadata: Metadata = {
  title: 'ChatOTL — Private AI for everyday life',
  description: 'A private AI workspace for conversations, files, and ideas.',
  metadataBase: new URL(siteUrl),
  icons: {
    icon: [{ url: '/chatotl-icon-white.webp', type: 'image/webp', sizes: '256x256' }, { url: '/chatotl-touch-white.png', type: 'image/png', sizes: '180x180' }],
    apple: [{ url: '/chatotl-touch-white.png', sizes: '180x180', type: 'image/png' }],
  },
  openGraph: {
    title: 'ChatOTL — Private AI chat',
    description: 'Make sense of files and pick up ideas where you left off.',
    url: siteUrl,
    siteName: 'ChatOTL',
    type: 'website',
  },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}<DeveloperConsole /></body>
    </html>
  );
}
