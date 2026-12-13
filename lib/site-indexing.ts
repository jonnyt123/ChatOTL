/** Public discovery policy; robots.txt is not an authentication boundary. */
export function siteCrawlerRules() {
  return {
    userAgent: '*',
    allow: '/',
    disallow: ['/api/', '/auth', '/chat', '/workspaces', '/settings', '/admin', '/forgot-password'],
  };
}

export function publicSitemapEntries(baseUrl: string) {
  return [
    { url: `${baseUrl}/`, changeFrequency: 'weekly' as const, priority: 1 },
    { url: `${baseUrl}/research`, changeFrequency: 'weekly' as const, priority: 0.8 },
    { url: `${baseUrl}/pricing`, changeFrequency: 'monthly' as const, priority: 0.8 },
    { url: `${baseUrl}/privacy`, changeFrequency: 'yearly' as const, priority: 0.3 },
    { url: `${baseUrl}/terms`, changeFrequency: 'yearly' as const, priority: 0.3 },
  ];
}
