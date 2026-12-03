// Browser smoke tests send provider requests to a loopback fixture.
const realFetch = globalThis.fetch;
globalThis.fetch = function fixtureFetch(input, init) {
  const url = new URL(typeof input === 'string' ? input : input instanceof URL ? input.href : input.url);
  if (url.origin === 'https://api.search.brave.com' && url.pathname === '/res/v1/web/search') {
    const fixture = new URL('/fixture/web-search', 'http://127.0.0.1:3101');
    fixture.search = url.search;
    return realFetch(fixture, init);
  }
  if (url.origin === 'https://api.bfl.ai' && url.pathname === '/v1/flux-2-pro') {
    return realFetch('http://127.0.0.1:3101/fixture/bfl-submit', init);
  }
  if (url.origin === 'https://api.deepseek.com' && url.pathname === '/v1/chat/completions') {
    return realFetch('http://127.0.0.1:3101/fixture/deepseek-workspace', init);
  }
  return realFetch(input, init);
};
