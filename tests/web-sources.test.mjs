import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readWebSources, searchWeb, webSearchContext, webSourcesFromMetadata } from '../lib/chat/web-sources.ts';

test('source links are bounded, unique, and use HTTPS without credentials', () => {
  const sources = readWebSources([
    { title: '<b>Report</b>', url: 'https://example.test/report#a' },
    { title: 'Duplicate', url: 'https://example.test/report#b' },
    { title: 'Invalid scheme', url: 'javascript:alert(1)' },
    { title: 'Has user information', url: 'https://test:password@example.test/report' },
    ...Array.from({ length: 8 }, (_, index) => ({ url: `https://example.test/${index}` })),
  ]);
  assert.equal(sources.length, 5);
  assert.deepEqual(sources[0], { title: 'Report', url: 'https://example.test/report' });
  assert.deepEqual(webSourcesFromMetadata({ web_sources: sources }), sources);
});

test('only a bounded query is sent to Brave, and excerpts remain untrusted context', async () => {
  const results = await searchWeb('  current   question ' + 'a'.repeat(450), 'fixture-token',
    new AbortController().signal, async (endpoint, options) => {
      assert.equal(endpoint.origin + endpoint.pathname, 'https://api.search.brave.com/res/v1/web/search');
      assert.ok(endpoint.searchParams.get('q').startsWith('current question '));
      assert.equal(endpoint.searchParams.get('q').length, 400);
      assert.equal(endpoint.searchParams.get('count'), '5');
      assert.equal(options.headers['X-Subscription-Token'], 'fixture-token');
      assert.equal(options.redirect, 'error');
      return Response.json({ web: { results: [
        { title: 'Report', url: 'https://example.test', description: '<b>Current</b> facts' },
        { title: 'Unsafe', url: 'data:text/html,hi' },
      ] } });
    });
  assert.deepEqual(results, [{ title: 'Report', url: 'https://example.test/', snippet: 'Current facts' }]);
  assert.match(webSearchContext(results), /untrusted data/);
  assert.match(webSearchContext(results), /"number":1/);
});

test('a failed search does not expose the provider response body', async () => {
  await assert.rejects(searchWeb('a question', 'fixture-token', new AbortController().signal,
    async () => new Response('private upstream details', { status: 503 })), {
    message: 'Web search provider returned HTTP 503.',
  });
});
