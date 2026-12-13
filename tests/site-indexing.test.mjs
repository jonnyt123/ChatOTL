import assert from 'node:assert/strict';
import test from 'node:test';
import { publicSitemapEntries, siteCrawlerRules } from '../lib/site-indexing.ts';

test('crawler excludes private workspaces, account recovery, and protected route descendants', () => {
  const { disallow } = siteCrawlerRules();
  for (const path of ['/workspaces', '/workspaces/project', '/chat', '/chat/123', '/settings', '/auth', '/auth/reset-password', '/forgot-password', '/api/workspaces']) {
    assert.ok(disallow.some(prefix => path.startsWith(prefix)), path);
  }
});

test('public sitemap contains only indexable marketing and legal routes', () => {
  const origin = 'https://www.chatotl.com';
  const entries = publicSitemapEntries(origin);
  assert.deepEqual(entries.map(entry => entry.url), ['/', '/research', '/pricing', '/privacy', '/terms'].map(path => origin + path));
  for (const { url } of entries) {
    assert.ok(!siteCrawlerRules().disallow.some(prefix => new URL(url).pathname.startsWith(prefix)), url);
  }
});
