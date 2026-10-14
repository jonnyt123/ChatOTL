import assert from 'node:assert/strict';
import test from 'node:test';
import { safeAuthNext } from '../lib/auth/safe-next.ts';

test('auth returns to safe internal ChatOTL routes with query and hash intact', () => {
  assert.equal(safeAuthNext('/chat'), '/chat');
  assert.equal(safeAuthNext('/settings?billing=success'), '/settings?billing=success');
  assert.equal(safeAuthNext('/auth/reset-password'), '/auth/reset-password');
  assert.equal(safeAuthNext('/chat?next=%2Fsettings#messages'), '/chat?next=%2Fsettings#messages');
  assert.equal(safeAuthNext('/'), '/');
  assert.equal(safeAuthNext('/chat/../settings'), '/settings');
});

test('auth rejects external, protocol-relative and special-scheme URLs', () => {
  const unsafe = [
    null,
    undefined,
    '',
    'https://evil.example',
    'http://evil.example',
    'javascript:alert(1)',
    'data:text/html,evil',
    '//evil.example',
    '///evil.example',
    '/\\evil.example',
    '/\\\\evil.example',
    '/\t/evil.example',
    '/\n/evil.example',
    '/\revil.example',
    '/\u0000evil.example',
    '/\u007fevil.example',
    ' /chat',
    '/chat\nLocation: https://evil.example',
    '/%2e%2e//evil.example',
    '/%2e%2e/%2e%2e//evil.example',
  ];
  for (const value of unsafe) {
    assert.equal(safeAuthNext(value), '/chat', String(value));
  }
});

test('auth next validation is safe to resolve against the production origin', () => {
  const values = [
    '/chat',
    '/settings',
    '/auth/reset-password',
    '/chat?next=%2Fsettings',
    '/%2e%2e//evil.example',
    '/\\evil.example',
    '//evil.example',
  ];
  for (const value of values) {
    const safe = safeAuthNext(value);
    const resolved = new URL(safe, 'https://www.chatotl.com');
    assert.equal(resolved.origin, 'https://www.chatotl.com', value);
  }
});
