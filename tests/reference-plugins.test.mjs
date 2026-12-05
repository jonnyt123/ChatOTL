import assert from 'node:assert/strict';
import test from 'node:test';
import { isReferencePlugin, readReferenceLookup, referencePluginFromMetadata } from '../lib/chat/reference-plugins.ts';

test('GitHub lookups accept public repository identifiers and reject unrelated URLs and path segments', () => {
  assert.deepEqual(readReferenceLookup('github', 'https://github.com/vercel/next.js/'), {
    id: 'github', repository: 'vercel/next.js',
  });
  assert.deepEqual(readReferenceLookup('github', 'openai/openai-node'), { id: 'github', repository: 'openai/openai-node' });
  for (const input of ['https://example.test/vercel/next.js', 'vercel/..', 'vercel/.', 'vercel/next.js/issues', 'github.com/vercel/next.js?x=y']) {
    assert.equal(readReferenceLookup('github', input), null);
  }
});

test('currency lookups require an explicit bounded amount and two different currency codes', () => {
  assert.deepEqual(readReferenceLookup('currency', '12.25 usd to cad'), { id: 'currency', amount: 12.25, base: 'USD', quote: 'CAD' });
  for (const input of ['USD to CAD', '2 US to CAD', '1 USD to USD', '9999999999999 USD to CAD', '-10 USD to CAD']) {
    assert.equal(readReferenceLookup('currency', input), null);
  }
});

test('Wikipedia topics and saved plugin identifiers have bounded formats', () => {
  assert.deepEqual(readReferenceLookup('wikipedia', '  Toronto   history  '), { id: 'wikipedia', topic: 'Toronto history' });
  assert.equal(readReferenceLookup('wikipedia', 'x'.repeat(121)), null);
  assert.equal(readReferenceLookup('wikipedia', 'Toronto\nCanada'), null);
  assert.equal(isReferencePlugin('constructor'), false);
  assert.equal(referencePluginFromMetadata({ reference_plugin: 'wikipedia' }), 'wikipedia');
  assert.equal(referencePluginFromMetadata({ reference_plugin: 'unknown' }), undefined);
});
