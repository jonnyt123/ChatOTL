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
  }, '  user@example.com  ', 'https://www.chatotl.com/account/recovery?source=fixture');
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


test('invalid application origins fail closed without contacting the auth provider', async () => {
  let calls = 0;
  const result = await requestPasswordRecovery({
    async resetPasswordForEmail() {
      calls += 1;
      return { error: null };
    },
  }, 'user@example.com', 'not a valid origin');

  assert.deepEqual(result, {
    ok: false,
    error: 'Could not request a password-reset link. Check your connection and try again.',
  });
  assert.equal(calls, 0);

  const nonHttp = await requestPasswordRecovery({
    async resetPasswordForEmail() {
      calls += 1;
      return { error: null };
    },
  }, 'user@example.com', 'javascript:alert(1)');
  assert.deepEqual(nonHttp, {
    ok: false,
    error: 'Could not request a password-reset link. Check your connection and try again.',
  });
  assert.equal(calls, 0, 'Non-HTTP application origins must never reach the auth provider.');
});

test('provider errors without a usable message receive a safe fallback', async () => {
  const request = await requestPasswordRecovery({
    async resetPasswordForEmail() { return { error: { message: '  ' } }; },
  }, 'user@example.com', 'https://www.chatotl.com');
  assert.deepEqual(request, { ok: false, error: 'Could not request a password-reset link.' });

  const update = await saveRecoveredPassword({
    async updateUser() { return { error: {} }; },
  }, 'long-enough-password');
  assert.deepEqual(update, { ok: false, error: 'Could not update your password.' });
});

test('password update uses a safe fallback for non-Error transport failures', async () => {
  const result = await saveRecoveredPassword({
    async updateUser() { throw 'transport failure'; },
  }, 'long-enough-password');
  assert.deepEqual(result, {
    ok: false,
    error: 'Could not update your password. Check your connection and try again.',
  });
});
