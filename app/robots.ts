import type { MetadataRoute } from 'next';
import { getSiteUrl } from '@/lib/site-url';
import { siteCrawlerRules } from '@/lib/site-indexing';

export default function robots(): MetadataRoute.Robots {
  const siteUrl = getSiteUrl();

  return {
    rules: siteCrawlerRules(),
    sitemap: `${siteUrl}/sitemap.xml`,
    host: siteUrl,
  };
}
