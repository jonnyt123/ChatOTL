import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const packageJson = JSON.parse(
  readFileSync(new URL('../package.json', import.meta.url), 'utf8'),
);
const packageLock = JSON.parse(
  readFileSync(new URL('../package-lock.json', import.meta.url), 'utf8'),
);

test('sharp resolves its nested semver dependency to the patched release', () => {
  const sharp = packageLock.packages['node_modules/sharp'];
  const nestedSemver = packageLock.packages['node_modules/sharp/node_modules/semver'];

  assert.equal(sharp.dependencies.semver, '^7.8.5');
  assert.equal(packageJson.overrides.sharp.semver, '7.8.6');
  assert.equal(nestedSemver.version, '7.8.6');
  assert.equal(
    nestedSemver.resolved,
    'https://registry.npmjs.org/semver/-/semver-7.8.6.tgz',
  );
  assert.equal(
    nestedSemver.integrity,
    'sha512-9lpSSU4Mly3mrtruwLs1eLK6+gzbzqeBFwRNjIjE+9LuDpWdYctrQlQ3ej1Ilgi7gknpsTRnPoLP8DpCHqHIJw==',
  );
});


test('ws resolves to the patched release that closes production WebSocket DoS advisories', () => {
  const websocket = packageLock.packages['node_modules/ws'];

  assert.equal(packageJson.overrides.ws, '8.23.4');
  assert.equal(websocket.version, '8.23.4');
  assert.equal(
    websocket.resolved,
    'https://registry.npmjs.org/ws/-/ws-8.23.4.tgz',
  );
  assert.equal(
    websocket.integrity,
    'sha512-fCvBW950sCPQdxt9hnxMvBNfEuoVX+yoX47AfFV1lrNkH2UVa51ek9M44MbNYqJ8yL6akB3JNdzSYGjeDv3DMw==',
  );
});
