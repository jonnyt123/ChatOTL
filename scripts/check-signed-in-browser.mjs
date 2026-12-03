import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createServer } from 'node:http';
import { createHmac, randomBytes, randomUUID } from 'node:crypto';
import { mkdir } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';

const appOrigin = 'http://127.0.0.1:3100';
const fixtureOrigin = 'http://127.0.0.1:3101';
assert.equal(process.env.NEXT_PUBLIC_SUPABASE_URL, fixtureOrigin, 'Use the local smoke-test backend.');
const require = createRequire(join(process.env.CHATOTL_BROWSER_DIR, 'package.json'));
const { chromium } = require('playwright-core');
const screenshotDir = process.env.CHATOTL_SCREENSHOTS ?? 'browser-screenshots';

const user = {
  id: randomUUID(), aud: 'authenticated', role: 'authenticated', email: 'test@example.test',
  app_metadata: {}, user_metadata: {}, created_at: new Date().toISOString(),
};
const now = Math.floor(Date.now() / 1000);
const claims = { sub: user.id, role: 'authenticated', aud: 'authenticated', iat: now, exp: now + 3600 };
const jwtHeader = Buffer.from(JSON.stringify({ alg: 'HS256', typ: 'JWT' })).toString('base64url');
const jwtBody = Buffer.from(JSON.stringify(claims)).toString('base64url');
const signature = createHmac('sha256', randomBytes(32)).update(jwtHeader + '.' + jwtBody).digest('base64url');
const session = { access_token: [jwtHeader, jwtBody, signature].join('.'), refresh_token: 'fixture-refresh',
  expires_in: 3600, expires_at: claims.exp, token_type: 'bearer', user };
let conversation;
let messages = [];

async function readBody(request) {
  let body = '';
  for await (const chunk of request) body += chunk;
  return body ? JSON.parse(body) : null;
}

const fixture = createServer(async (request, response) => {
  try {
    const url = new URL(request.url, fixtureOrigin);
    const { pathname } = url;
    response.setHeader('access-control-allow-origin', appOrigin);
    response.setHeader('access-control-allow-methods', 'GET, POST, PATCH, OPTIONS');
    response.setHeader('access-control-allow-headers', request.headers['access-control-request-headers'] ?? '*');
    if (request.method === 'OPTIONS') { response.writeHead(204).end(); return; }
    const json = (data, code = 200) => response.writeHead(code, { 'content-type': 'application/json' }).end(JSON.stringify(data));
    if (pathname === '/auth/v1/token' && request.method === 'POST') {
      const body = await readBody(request);
      if (body?.email !== user.email || body.password !== 'fixture-only-password') {
        json({ message: 'Invalid credentials' }, 400);
      } else json(session);
      return;
    }
    if (pathname === '/v1/chat/completions') {
      if (request.headers.authorization !== 'Bearer ci-placeholder') { json({ error: 'Unauthorized' }, 401); return; }
      const body = await readBody(request);
      const question = body.messages.at(-1)?.content;
      const lines = (content) => 'data: ' + JSON.stringify({ choices: [{ delta: { content } }] }) + '\n\n';
      response.writeHead(200, { 'content-type': 'text/event-stream' });
      if (question === 'Interrupt the fixture reply') response.end(lines('Unfinished fixture text'));
      else response.end(lines('A saved ') + lines('fixture reply.') + 'data: [DONE]\n\n');
      return;
    }
    if (request.headers.authorization !== 'Bearer ' + session.access_token) { json({ message: 'Unauthorized' }, 401); return; }
    if (pathname === '/auth/v1/user') { json(user); return; }
    if (pathname === '/rest/v1/rpc/consume_message_quota') { json({ allowed: true, plan: 'free' }); return; }
    if (pathname === '/rest/v1/conversations' && request.method === 'GET') {
      json(url.searchParams.has('id') ? conversation : conversation ? [conversation] : []); return;
    }
    if (pathname === '/rest/v1/conversations' && request.method === 'POST') {
      const data = await readBody(request);
      conversation = { ...data, id: randomUUID(), updated_at: new Date().toISOString() };
      json(conversation, 201); return;
    }
    if (pathname === '/rest/v1/conversations' && request.method === 'PATCH') {
      conversation = { ...conversation, ...await readBody(request) }; response.writeHead(204).end(); return;
    }
    if (pathname === '/rest/v1/messages' && request.method === 'GET') { json(messages); return; }
    if (pathname === '/rest/v1/messages' && request.method === 'POST') {
      const data = await readBody(request);
      if (data.content === 'Preserve my unsaved draft') { json({ message: 'Fixture database write failed' }, 500); return; }
      const message = { ...data, id: randomUUID(), created_at: new Date().toISOString() };
      messages.push(message);
      json(message, 201); return;
    }
    if (['documents', 'generated_images', 'conversation_documents', 'subscriptions'].some(
      (table) => pathname === '/rest/v1/' + table,
    )) { json([]); return; }
    json({ message: 'Unexpected fixture request' }, 404);
  } catch (error) {
    console.error(error);
    if (!response.headersSent) response.writeHead(500);
    response.end();
  }
});

await new Promise((resolve, reject) => {
  fixture.once('error', reject);
  fixture.listen(3101, '127.0.0.1', resolve);
});
const app = spawn(process.execPath, [
  'node_modules/next/dist/bin/next', 'start', '--hostname', '127.0.0.1', '--port', '3100',
], { stdio: 'inherit', env: { ...process.env, AI_BASE_URL: fixtureOrigin } });

let browser;
try {
  for (let attempt = 0; ; attempt++) {
    assert.equal(app.exitCode, null);
    const response = await fetch(appOrigin, { signal: AbortSignal.timeout(1000) }).catch(() => null);
    if (response?.ok) break;
    assert.ok(attempt < 80, 'Next.js did not start.');
    await delay(250);
  }
  await mkdir(screenshotDir, { recursive: true });
  browser = await chromium.launch({ executablePath: process.env.CHROME_PATH, headless: true });
  for (const viewport of [{ width: 1440, height: 900 }, { width: 320, height: 720 }]) {
    conversation = undefined;
    messages = [];
    const context = await browser.newContext({ viewport, permissions: ['clipboard-read', 'clipboard-write'] });
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', (error) => errors.push(error.message));
    await page.goto(appOrigin + '/chat');
    await page.waitForURL(appOrigin + '/auth?next=%2Fchat');
    await page.getByLabel('Email', { exact: true }).fill(user.email);
    await page.getByLabel('Password', { exact: true }).fill('fixture-only-password');
    await page.getByRole('button', { name: 'Sign in', exact: true }).click();
    await page.waitForURL(appOrigin + '/chat');
    const plugins = page.getByRole('button', { name: 'Plugins', exact: true });
    const picker = page.getByRole('dialog', { name: 'Plugins' });
    await plugins.and(page.locator('button:enabled')).waitFor();
    await plugins.focus();
    await page.keyboard.press('Enter');
    await picker.waitFor();
    await page.screenshot({ path: join(screenshotDir, `plugin-picker-${viewport.width}.png`) });
    await page.keyboard.press('Escape');
    await picker.waitFor({ state: 'hidden' });
    assert.ok(await plugins.evaluate((button) => button === document.activeElement), 'Escape restores focus.');
    await plugins.click();
    await picker.getByRole('button', { name: /image generation/i }).click();
    await page.getByRole('textbox', { name: 'Image prompt' }).waitFor();
    await plugins.click();
    const fileChooser = page.waitForEvent('filechooser');
    await picker.getByRole('button', { name: /attach a file/i }).click();
    await fileChooser;
    await plugins.click();
    await picker.getByRole('button', { name: /regular chat/i, pressed: true }).click();
    const composer = page.getByRole('textbox', { name: 'Chat message' });
    const send = page.getByRole('button', { name: 'Send message' });
    const sendText = async (text) => {
      await composer.fill(text);
      await send.click();
    };
    await sendText('My first fixture message');
    await page.getByText('A saved fixture reply.', { exact: true }).waitFor();
    await page.getByRole('button', { name: 'Copy reply' }).click();
    await page.getByRole('button', { name: 'Copied' }).waitFor();
    assert.equal(await page.evaluate(() => navigator.clipboard.readText()), 'A saved fixture reply.');
    const downloadPromise = page.waitForEvent('download');
    await page.getByRole('button', { name: 'Download conversation' }).click();
    const download = await downloadPromise;
    const reader = await download.createReadStream();
    let transcript = '';
    for await (const chunk of reader) transcript += chunk.toString();
    assert.match(transcript, /You:\nMy first fixture message/);
    assert.match(transcript, /ChatOTL:\nA saved fixture reply\./);

    await sendText('Preserve my unsaved draft');
    await page.getByText('Could not send your message. Please try again.', { exact: true }).waitFor();
    assert.equal(await composer.inputValue(), 'Preserve my unsaved draft');
    await sendText('Interrupt the fixture reply');
    await page.getByText('Response failed. Please retry.', { exact: true }).waitFor();
    assert.equal(await page.getByText('Unfinished fixture text', { exact: true }).count(), 0);
    assert.ok(messages.some(({ content }) => content === 'Interrupt the fixture reply'));
    assert.deepEqual(messages.filter(({ role }) => role === 'assistant').map(({ content }) => content),
      ['A saved fixture reply.']);

    await page.reload();
    if (viewport.width < 768) await page.getByRole('button', { name: 'Open conversations' }).click();
    await page.getByRole('button', { name: 'My first fixture message' }).click();
    await page.getByText('A saved fixture reply.', { exact: true }).waitFor();
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
    assert.equal(overflow, false, 'Chat should fit the viewport.');
    assert.deepEqual(errors, []);
    console.log(`Signed-in chat passed at ${viewport.width}px: plugins, send, copy, download, recover, reload.`);
    await context.close();
  }
} finally {
  try {
    await browser?.close();
  } finally {
    app.kill();
    fixture.closeAllConnections();
    fixture.close();
  }
}
