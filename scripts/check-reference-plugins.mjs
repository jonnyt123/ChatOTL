import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';

const root = new URL('../', import.meta.url);
const aliases = registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.startsWith('@/')) return nextResolve(new URL(specifier.slice(2) + '.ts', root).href, context);
    return nextResolve(specifier, context);
  },
});

try {
  const { readReferenceLookup } = await import('../lib/chat/reference-plugins.ts');
  const { lookupReference } = await import('../lib/chat/reference-lookup.ts');
  const probes = [
    { id: 'wikipedia', input: 'Toronto', host: 'en.wikipedia.org', matches: /Toronto/i },
    { id: 'github', input: 'vercel/next.js', host: 'github.com', matches: /README excerpt/ },
    { id: 'currency', input: '100 USD to CAD', host: 'api.frankfurter.dev', matches: /100 USD = .+ CAD/ },
  ];
  const checks = await Promise.allSettled(probes.map(async ({ id, input, host, matches }) => {
    const lookup = readReferenceLookup(id, input);
    assert.ok(lookup);
    const results = await lookupReference(lookup, AbortSignal.timeout(10_000));
    assert.ok(results.some((result) => new URL(result.url).hostname === host && matches.test(result.snippet)), id + ' returned no usable result.');
    console.log('Chat reference plugin live check passed: ' + id);
  }));
  const failures = checks.flatMap((result, index) =>
    result.status === 'rejected' ? [probes[index].id + ': ' + result.reason.message] : []);
  if (failures.length) throw new Error(failures.join('\n'));
} finally {
  aliases.deregister();
}
