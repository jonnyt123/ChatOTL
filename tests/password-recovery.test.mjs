import assert from 'node:assert/strict';
import test from 'node:test';
import { requestPasswordRecovery, saveRecoveredPassword } from '../lib/auth/password-recovery.ts';

test('password recovery trims email and pins the callback to the reset-password route', async () => {
  let received;
  const result = await requestPasswordRecovery({
    async resetPasswordForEmail(email, options) {
      received = { email, options };
      return { error: null };
    },
  }, '  user@example.com  ', 'https://www.chatotl.com');
  assert.deepEqual(result, { ok: true });
  assert.equal(received.email, 'user@example.com');
  const redirect = new URL(received.options.redirectTo);
  assert.equal(redirect.origin, 'https://www.chatotl.com');
  assert.equal(redirect.pathname, '/auth/callback');
  assert.equal(redirect.searchParams.get('next'), '/auth/reset-password');
});

test('password recovery does not send blank email addresses', async () => {
  let calls = 0;
  const result = await requestPasswordRecovery({
    async resetPasswordForEmail() { calls++; return { error: null }; },
  }, '  ', 'https://www.chatotl.com');
  assert.equal(result.ok, false);
  assert.equal(calls, 0);
});

test('provider and transport errors become recoverable password-reset form errors', async () => {
  const provider = await requestPasswordRecovery({
    async resetPasswordForEmail() { return { error: { message: 'Rate limit exceeded' } }; },
  }, 'user@example.com', 'https://www.chatotl.com');
  assert.deepEqual(provider, { ok: false, error: 'Rate limit exceeded' });

  const network = await requestPasswordRecovery({
    async resetPasswordForEmail() { throw new Error('Network unavailable'); },
  }, 'user@example.com', 'https://www.chatotl.com');
  assert.deepEqual(network, { ok: false, error: 'Network unavailable' });
});

test('password update handles provider errors and rejected requests without throwing', async () => {
  assert.deepEqual(await saveRecoveredPassword({
    async updateUser() { return { error: null }; },
  }, 'long-enough-password'), { ok: true });

  assert.deepEqual(await saveRecoveredPassword({
    async updateUser() { return { error: { message: 'Password reuse not allowed' } }; },
  }, 'long-enough-password'), { ok: false, error: 'Password reuse not allowed' });

  assert.deepEqual(await saveRecoveredPassword({
    async updateUser() { throw new Error('Connection dropped'); },
  }, 'long-enough-password'), { ok: false, error: 'Connection dropped' });
});
