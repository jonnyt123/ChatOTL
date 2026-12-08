import assert from 'node:assert/strict';
import { test } from 'node:test';
import { isCookieFreeAccountEntry } from '../lib/auth/anonymous-entry.ts';

test('anonymous sign-in and campaign signup require no remote session lookup', () => {
  for (const search of ['', '?mode=signup&next=%2Fchat', '?utm_source=kickstarter&utm_campaign=launch&mode=signup']) {
    assert.equal(isCookieFreeAccountEntry('', search, ''), true);
  }
});

test('all cookie-bearing requests retain the verified session path', () => {
  for (const cookie of ['sb-project-auth-token=fixture', 'sb-project-auth-token.0=fixture', 'preferences=fixture']) {
    assert.equal(isCookieFreeAccountEntry(cookie, '?mode=signup', ''), false);
  }
});

test('callback and unknown query parameters retain normal handling', () => {
  for (const search of ['?code=fixture', '?error=access_denied', '?token_hash=fixture', '?type=recovery', '?access_token=fixture', '?unknown=1']) {
    assert.equal(isCookieFreeAccountEntry('', search, ''), false);
  }
  for (const hash of ['#access_token=fixture', '#error=access_denied', '#anything']) {
    assert.equal(isCookieFreeAccountEntry('', '?mode=signup', hash), false);
  }
});
