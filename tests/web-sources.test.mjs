import assert from 'node:assert/strict';
import { test } from 'node:test';
import { getWebSearchConfig, readWebSources, searchWeb, webSearchContext, webSourcesFromMetadata, WebSearchQuotaError } from '../lib/chat/web-sources.ts';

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
  const results = await searchWeb('  current   question ' + 'a'.repeat(450), { provider: 'brave', key: 'fixture-token' },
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
  await assert.rejects(searchWeb('a question', { provider: 'brave', key: 'fixture-token' }, new AbortController().signal,
    async () => new Response('private upstream details', { status: 503 })), {
    message: 'Web search provider returned HTTP 503.',
  });
});

test('Tavily works with the feature flag and no Brave key', () => {
  assert.equal(getWebSearchConfig({ TAVILY_API_KEY: 'fixture-token' }), null);
  assert.equal(getWebSearchConfig({ WEB_SEARCH_ENABLED: 'true', TAVILY_API_KEY: '   ' }), null);
  assert.deepEqual(getWebSearchConfig({ WEB_SEARCH_ENABLED: 'true', TAVILY_API_KEY: ' fixture-token ' }), {
    provider: 'tavily', key: 'fixture-token',
  });
  assert.deepEqual(getWebSearchConfig({
    WEB_SEARCH_ENABLED: 'true', BRAVE_SEARCH_API_KEY: ' brave-token ', TAVILY_API_KEY: 'tavily-token',
  }), { provider: 'brave', key: 'brave-token' });
});

test('Tavily uses one basic search and preserves validated sources for citations', async () => {
  const results = await searchWeb(' recent  sources ' + 'x'.repeat(410), { provider: 'tavily', key: 'fixture-token' },
    new AbortController().signal, async (endpoint, options) => {
      assert.equal(endpoint.href, 'https://api.tavily.com/search');
      assert.equal(options.method, 'POST');
      assert.equal(options.headers.Authorization, 'Bearer fixture-token');
      assert.equal(options.redirect, 'error');
      assert.equal(options.cache, 'no-store');
      assert.deepEqual(JSON.parse(options.body), {
        query: 'recent sources ' + 'x'.repeat(385),
        search_depth: 'basic', auto_parameters: false, max_results: 5,
        include_answer: false, include_raw_content: false, safe_search: true,
      });
      return Response.json({ results: [
        { title: 'Report', url: 'https://example.test/report#one', content: '<b>Current</b> facts' },
        { title: 'Duplicate', url: 'https://example.test/report#two', content: 'Other' },
        { title: 'Unsafe link', url: 'data:text/html,hi', content: 'Unsafe' },
      ] });
    });
  assert.deepEqual(results, [{ title: 'Report', url: 'https://example.test/report', snippet: 'Current facts' }]);
});

test('Tavily quota errors are distinguishable without exposing the upstream response', async () => {
  await assert.rejects(searchWeb('a question', { provider: 'tavily', key: 'fixture-token' }, new AbortController().signal,
    async () => new Response('private account details', { status: 432 })), error =>
    error instanceof WebSearchQuotaError && error.message === 'Web search provider quota exceeded.');
});
