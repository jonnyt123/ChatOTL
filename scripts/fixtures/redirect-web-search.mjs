// Browser smoke tests use a local provider fixture and never call Brave.
const realFetch = globalThis.fetch;
globalThis.fetch = function fixtureFetch(input, init) {
  const url = new URL(typeof input === 'string' ? input : input instanceof URL ? input.href : input.url);
  if (url.origin === 'https://api.search.brave.com' && url.pathname === '/res/v1/web/search') {
    const fixture = new URL('/fixture/web-search', 'http://127.0.0.1:3101');
    fixture.search = url.search;
    return realFetch(fixture, init);
  }
  return realFetch(input, init);
};
