import type { MetadataRoute } from 'next';
import { getSiteUrl } from '@/lib/site-url';
import { publicSitemapEntries } from '@/lib/site-indexing';

export default function sitemap(): MetadataRoute.Sitemap {
  return publicSitemapEntries(getSiteUrl());
}
