import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createServer } from 'node:http';
import { createHash, createHmac, randomBytes, randomUUID } from 'node:crypto';
import { mkdir } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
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
let conversations = [];
let messages = [];
let personalInstructions = '';
let searchQueries = [];
let providerStopped = false;
let stoppedReplyRequests = 0;
let lostReplyRequests = 0;
const oauthCodes = new Map();
let documents = [];
let chunks = [];
let linkedDocs = [];
let fusionSources = [];
const storage = new Map();
const imageStorage = new Map();
let imageGenerations = [];
let imageRequests = [];
let subscription = null;
const imageBytes = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAAD0lEQVR4AQEEAPv/ACiglgJSAV+JsaD+AAAAAElFTkSuQmCC', 'base64');
const fixtureFileText = 'The tide pool schedule starts at 8 a.m.';
const fixtureInstructions = 'Always give a one-sentence summary first.';
const fixtureSource = 'https://example.test/today';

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
    response.setHeader('access-control-allow-methods', 'GET, POST, PATCH, DELETE, OPTIONS');
    response.setHeader('access-control-allow-headers', request.headers['access-control-request-headers'] ?? '*');
    if (request.method === 'OPTIONS') { response.writeHead(204).end(); return; }
    const json = (data, code = 200) => response.writeHead(code, { 'content-type': 'application/json' }).end(JSON.stringify(data));
    if (pathname === '/auth/v1/token' && request.method === 'POST') {
      const body = await readBody(request);
      if (url.searchParams.get('grant_type') === 'pkce') {
        const hash = createHash('sha256').update(body?.code_verifier ?? '').digest('base64url');
        if (!oauthCodes.has(body?.auth_code) || oauthCodes.get(body.auth_code) !== hash) {
          json({ message: 'code challenge does not match previously saved code verifier' }, 400);
        } else {
          oauthCodes.delete(body.auth_code);
          json(session);
        }
        return;
      }
      if (body?.email !== user.email || body.password !== 'fixture-only-password') {
        json({ message: 'Invalid credentials' }, 400);
      } else json(session);
      return;
    }
    if (pathname === '/fixture/web-search') {
      if (request.headers['x-subscription-token'] !== 'fixture-search-token') {
        json({ error: 'Missing fixture token' }, 401); return;
      }
      const query = url.searchParams.get('q');
      searchQueries.push(query);
      if (query === 'Search outage') { json({ error: 'Unavailable' }, 503); return; }
      json({ web: { results: [{ title: 'Fixture News', description: 'A source excerpt', url: fixtureSource }] } });
      return;
    }
    if (pathname === '/v1/chat/completions') {
      if (request.headers.authorization !== 'Bearer ci-placeholder') { json({ error: 'Unauthorized' }, 401); return; }
      const body = await readBody(request);
      const question = body.messages.at(-1)?.content;
      if (body.stream !== true) {
        json({ choices: [{ message: { content: 'Fixture combined context.' } }] }); return;
      }
      if (question === 'What does my file say?' && !body.messages.some(({ content }) => content.includes(fixtureFileText))) {
        json({ error: 'Missing uploaded file context' }, 400); return;
      }
      if (question === 'Find today’s fixture news' && !body.messages.some(({ content }) => content.includes('A source excerpt'))) {
        json({ error: 'Missing search context' }, 400); return;
      }
      if (question === 'Find today’s fixture news' && !body.messages.some(({ content }) => content.includes(fixtureInstructions))) {
        json({ error: 'Missing personal instructions' }, 400); return;
      }
      const lines = (content) => 'data: ' + JSON.stringify({ choices: [{ delta: { content } }] }) + '\n\n';
      response.writeHead(200, { 'content-type': 'text/event-stream' });
      if (question === 'Stop the fixture reply') {
        stoppedReplyRequests += 1;
        if (stoppedReplyRequests === 1) {
          response.write(lines('Partial reply to discard.'));
          response.once('close', () => { providerStopped = true; });
        } else response.end(lines('Recovered fixture reply.') + 'data: [DONE]\n\n');
      } else if (question === 'Lose response after saving') {
        lostReplyRequests += 1;
        response.end(lines('Reply already saved by the server.') + 'data: [DONE]\n\n');
      } else if (question === 'Interrupt the fixture reply') response.end(lines('Unfinished fixture text'));
      else if (question === 'What does my file say?') response.end(lines('The file provides a tide pool schedule. [file:fixture.txt chunk:1]') + 'data: [DONE]\n\n');
      else if (question === 'Find today’s fixture news') response.end(lines('Fixture news [1].') + 'data: [DONE]\n\n');
      else response.end(lines('A saved ') + lines('fixture reply.') + 'data: [DONE]\n\n');
      return;
    }
    if (pathname === '/fixture/bfl-submit' || pathname === '/fixture/bfl-poll') {
      if (request.headers['x-key'] !== 'fixture-image-token') { json({ message: 'Invalid fixture token' }, 401); return; }
      if (pathname === '/fixture/bfl-submit') {
        imageRequests.push(await readBody(request));
        json({ id: 'fixture-generation', polling_url: fixtureOrigin + '/fixture/bfl-poll' });
      } else {
        json({ status: 'Ready', result: { sample: fixtureOrigin + '/fixture/bfl-image' } });
      }
      return;
    }
    if (pathname === '/fixture/bfl-image') {
      response.writeHead(200, { 'content-type': 'image/png' }).end(imageBytes);
      return;
    }
    const signedImage = '/storage/v1/object/sign/generated-images/';
    if (pathname.startsWith(signedImage) && request.method === 'GET') {
      const bytes = imageStorage.get(pathname.slice(signedImage.length));
      if (url.searchParams.get('token') !== 'fixture-image-read' || !bytes) {
        json({ message: 'Image unavailable' }, 404); return;
      }
      response.writeHead(200, { 'content-type': 'image/png' }).end(bytes);
      return;
    }
    const userAuthorized = request.headers.authorization === 'Bearer ' + session.access_token;
    const adminAuthorized = request.headers.authorization === 'Bearer fixture-service-role';
    const imageUpload = '/storage/v1/object/generated-images/';
    if (pathname.startsWith(imageUpload) && request.method === 'POST' && adminAuthorized) {
      const parts = [];
      for await (const part of request) parts.push(part);
      const path = pathname.slice(imageUpload.length);
      imageStorage.set(path, Buffer.concat(parts));
      json({ Key: 'generated-images/' + path }, 201); return;
    }
    if (pathname.startsWith(signedImage) && request.method === 'POST' && (userAuthorized || adminAuthorized)) {
      json({ signedURL: pathname.slice('/storage/v1'.length) + '?token=fixture-image-read' }); return;
    }
    if (pathname === '/rest/v1/image_generations' && request.method === 'PATCH' && (userAuthorized || adminAuthorized)) {
      const image = imageGenerations.find(({ id }) => url.searchParams.get('id') === 'eq.' + id);
      if (image) Object.assign(image, await readBody(request));
      response.writeHead(204).end(); return;
    }
    if (!userAuthorized) { json({ message: 'Unauthorized' }, 401); return; }
    if (pathname === '/auth/v1/user') { json(user); return; }
    if (pathname === '/rest/v1/rpc/consume_message_quota') { json({ allowed: true, plan: 'free' }); return; }
    const object = pathname.match(/^\/storage\/v1\/object\/(?:authenticated\/)?chatotl-files\/(.+)$/);
    if (object && request.method === 'POST') {
      const buffers = [];
      for await (const chunk of request) buffers.push(Buffer.from(chunk));
      let value = Buffer.concat(buffers);
      const type = request.headers['content-type'];
      if (type?.startsWith('multipart/form-data')) {
        const data = await new Response(value, { headers: { 'content-type': type } }).formData();
        const file = [...data.values()].find((item) => typeof item !== 'string');
        if (!file) { json({ message: 'Missing attachment' }, 400); return; }
        value = Buffer.from(await file.arrayBuffer());
      }
      storage.set(decodeURIComponent(object[1]), value);
      json({ Key: object[1] }, 201); return;
    }
    if (object && request.method === 'GET') {
      const file = storage.get(decodeURIComponent(object[1]));
      if (!file) { json({ message: 'Missing attachment' }, 404); return; }
      response.writeHead(200, { 'content-type': 'text/plain' }).end(file);
      return;
    }
    if (pathname === '/storage/v1/object/chatotl-files' && request.method === 'DELETE') {
      const body = await readBody(request);
      for (const name of body.prefixes) storage.delete(name);
      json([]); return;
    }
    const filter = (field) => url.searchParams.get(field)?.replace(/^eq\./, '');
    const matches = (field, value) => {
      const condition = filter(field);
      if (!condition) return true;
      if (condition.startsWith('in.(')) return condition.slice(4, -1).split(',').includes(value);
      return condition === value;
    };
    const select = (rows) => json(request.headers.accept?.includes('vnd.pgrst.object') ? (rows[0] ?? null) : rows);
    if (pathname === '/rest/v1/user_settings') {
      if (request.method === 'GET') select([{ user_id: user.id, system_instructions: personalInstructions }]);
      else {
        const body = await readBody(request);
        personalInstructions = body.system_instructions;
        response.writeHead(204).end();
      }
      return;
    }
    if (pathname === '/rest/v1/usage_monthly') { select([]); return; }
    if (pathname === '/rest/v1/conversations' && request.method === 'GET') {
      select(conversations.filter(({ id }) => matches('id', id))); return;
    }
    if (pathname === '/rest/v1/conversations' && request.method === 'POST') {
      const data = await readBody(request);
      const conversation = { ...data, id: randomUUID(), updated_at: new Date().toISOString() };
      conversations.unshift(conversation);
      json(conversation, 201); return;
    }
    if (pathname === '/rest/v1/conversations' && request.method === 'PATCH') {
      const conversation = conversations.find(({ id }) => id === filter('id'));
      if (conversation) Object.assign(conversation, await readBody(request));
      response.writeHead(204).end(); return;
    }
    if (pathname === '/rest/v1/conversations' && request.method === 'DELETE') {
      conversations = conversations.filter(({ id }) => id !== filter('id'));
      messages = messages.filter(({ conversation_id }) => conversation_id !== filter('id'));
      response.writeHead(204).end(); return;
    }
    if (pathname === '/rest/v1/messages' && request.method === 'GET') {
      const latest = url.searchParams.get('created_at')?.replace(/^lte\./, '');
      select(messages.filter((row) => matches('conversation_id', row.conversation_id) &&
        matches('id', row.id) && matches('role', row.role) && matches('user_id', row.user_id) &&
        (!latest || Date.parse(row.created_at) <= Date.parse(latest))));
      return;
    }
    if (pathname === '/rest/v1/messages' && request.method === 'POST') {
      const data = await readBody(request);
      if (data.content === 'Preserve my unsaved draft') { json({ message: 'Fixture database write failed' }, 500); return; }
      const rows = (Array.isArray(data) ? data : [data]).map((record) => ({
        id: randomUUID(), created_at: new Date().toISOString(), ...record,
      }));
      if (rows.some(({ id }) => messages.some((message) => message.id === id))) {
        json({ code: '23505', message: 'Duplicate message ID.' }, 409); return;
      }
      messages.push(...rows);
      if (Array.isArray(data)) response.writeHead(201).end();
      else json(rows[0], 201);
      return;
    }
    if (pathname === '/rest/v1/documents') {
      if (request.method === 'POST') {
        const row = { ...await readBody(request), created_at: new Date().toISOString() };
        documents.push(row);
        json(row, 201);
      } else if (request.method === 'DELETE') {
        documents = documents.filter(({ id }) => id !== filter('id'));
        chunks = chunks.filter(({ document_id }) => document_id !== filter('id'));
        linkedDocs = linkedDocs.filter(({ document_id }) => document_id !== filter('id'));
        response.writeHead(204).end();
      } else select(documents.filter(({ id }) => matches('id', id)));
      return;
    }
    if (pathname === '/rest/v1/document_chunks') {
      if (request.method === 'POST') {
        chunks.push(...await readBody(request)); response.writeHead(201).end();
      } else select(chunks.filter(({ document_id }) => matches('document_id', document_id)));
      return;
    }
    if (pathname === '/rest/v1/conversation_documents') {
      if (request.method === 'POST') {
        const data = await readBody(request);
        linkedDocs.push(...(Array.isArray(data) ? data : [data])); response.writeHead(201).end();
      } else select(linkedDocs.filter(({ conversation_id }) => matches('conversation_id', conversation_id)));
      return;
    }
    if (pathname === '/rest/v1/context_fusions' && request.method === 'POST') {
      await readBody(request); json({ id: randomUUID() }, 201); return;
    }
    if (pathname === '/rest/v1/context_fusion_sources' && request.method === 'POST') {
      fusionSources.push(...await readBody(request)); response.writeHead(201).end(); return;
    }
    if (pathname === '/rest/v1/subscriptions') { select(subscription ? [subscription] : []); return; }
    if (pathname === '/rest/v1/image_generations') {
      if (request.method === 'POST') {
        imageGenerations.push(await readBody(request));
        response.writeHead(201).end();
      } else select(imageGenerations.filter(({ conversation_id, status }) =>
        matches('conversation_id', conversation_id) && matches('status', status)));
      return;
    }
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
  '--import', fileURLToPath(new URL('./fixtures/redirect-web-search.mjs', import.meta.url)),
  'node_modules/next/dist/bin/next', 'start', '--hostname', '127.0.0.1', '--port', '3100',
], { stdio: 'inherit', env: {
  ...process.env, AI_BASE_URL: fixtureOrigin, WEB_SEARCH_ENABLED: 'true',
  BRAVE_SEARCH_API_KEY: 'fixture-search-token', IMAGE_GENERATION_ENABLED: 'true', BFL_API_KEY: 'fixture-image-token', BFL_IMAGE_MODEL: 'flux-2-pro',
  SUPABASE_SERVICE_ROLE_KEY: 'fixture-service-role',
} });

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
  // Next normalizes the local route-handler origin to localhost.
  const oauthOrigin = 'http://localhost:3100';
  const oauthContext = await browser.newContext();
  try {
    const start = async (next) => {
      const login = await oauthContext.request.get(oauthOrigin + '/auth/google?next=' + encodeURIComponent(next), { maxRedirects: 0 });
      assert.equal(login.status(), 307);
      const provider = new URL(login.headers().location);
      assert.equal(provider.origin, fixtureOrigin);
      assert.equal(provider.searchParams.get('provider'), 'google');
      const callback = new URL(provider.searchParams.get('redirect_to'));
      assert.equal(callback.origin, oauthOrigin);
      assert.equal(callback.searchParams.get('next'), next);
      const code = randomUUID();
      const challenge = provider.searchParams.get('code_challenge');
      assert.ok(challenge);
      oauthCodes.set(code, challenge);
      callback.searchParams.set('code', code);
      return callback.href;
    };
    const older = await start('/chat');
    const newer = await start('/settings');
    for (const [link, next] of [[older, '/chat'], [newer, '/settings']]) {
      const finish = await oauthContext.request.get(link, { maxRedirects: 0 });
      assert.equal(finish.status(), 307);
      assert.equal(finish.headers().location, oauthOrigin + next);
    }
    const replay = await oauthContext.request.get(older, { maxRedirects: 0 });
    assert.equal(replay.status(), 307);
    const retry = new URL(replay.headers().location);
    assert.equal(retry.pathname, '/auth');
    assert.equal(retry.searchParams.get('next'), '/chat');
    assert.match(retry.searchParams.get('error'), /Start a new Google sign-in/);
    console.log('Google callback passed for two overlapping PKCE attempts and an expired code.');
  } finally {
    await oauthContext.close();
  }

  for (const viewport of [{ width: 1440, height: 900 }, { width: 320, height: 720 }]) {
    conversations = [];
    messages = [];
    personalInstructions = '';
    searchQueries = [];
    providerStopped = false;
    stoppedReplyRequests = 0;
    lostReplyRequests = 0;
    documents = [];
    chunks = [];
    linkedDocs = [];
    fusionSources = [];
    storage.clear();
    imageStorage.clear();
    imageGenerations = [];
    imageRequests = [];
    subscription = null;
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
    await page.goto(appOrigin + '/settings');
    const instructions = page.getByRole('textbox', { name: 'How should ChatOTL respond?' });
    await instructions.fill(fixtureInstructions);
    await page.getByRole('button', { name: 'Save instructions' }).click();
    await page.getByText('Instructions saved.', { exact: true }).waitFor();
    assert.equal(personalInstructions, fixtureInstructions);
    await page.reload();
    await page.locator('#personal-instructions:enabled').waitFor();
    assert.equal(await instructions.inputValue(), fixtureInstructions);
    await page.getByRole('link', { name: /back to chat/i }).click();
    await page.waitForURL(appOrigin + '/chat');
    const plugins = page.getByRole('button', { name: 'Plugins', exact: true });
    const picker = page.getByRole('dialog', { name: 'Plugins' });
    await plugins.and(page.locator('button:enabled')).waitFor();
    await plugins.focus();
    await page.keyboard.press('Enter');
    await picker.getByRole('button', { name: /web search/i }).waitFor();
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
    assert.deepEqual(searchQueries, [], 'Regular chat must never call the search provider.');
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

    await sendText('Stop the fixture reply');
    const partialReply = page.getByText('Partial reply to discard.', { exact: true });
    await partialReply.waitFor();
    const pendingDownload = page.waitForEvent('download');
    await page.getByRole('button', { name: 'Download conversation' }).click();
    const pendingTranscript = await (await pendingDownload).createReadStream();
    let exported = '';
    for await (const chunk of pendingTranscript) exported += chunk.toString();
    assert.match(exported, /Stop the fixture reply/);
    assert.doesNotMatch(exported, /Partial reply to discard/);

    await composer.fill('A draft typed during generation');
    await page.getByRole('button', { name: 'Stop reply', exact: true }).click();
    await page.getByText('Reply stopped. Your message was saved.', { exact: true }).waitFor({ timeout: 8_000 });
    await partialReply.waitFor({ state: 'hidden' });
    assert.equal(await composer.inputValue(), 'A draft typed during generation');
    assert.ok(await composer.evaluate((element) => element === document.activeElement));
    await send.and(page.locator('button:enabled')).waitFor();
    for (let attempt = 0; !providerStopped && attempt < 40; attempt += 1) await delay(100);
    assert.equal(providerStopped, true, 'Stopping the reply must close the provider connection.');
    assert.deepEqual(await page.getByRole('main').getByRole('alert').allTextContents(), []);
    assert.ok(messages.some(({ content }) => content === 'Stop the fixture reply'));
    assert.ok(!messages.some(({ content }) => content === 'Partial reply to discard.'));
    assert.ok(!messages.some(({ content }) => content === 'A draft typed during generation'));

    const retryReply = page.getByRole('button', { name: 'Retry reply', exact: true });
    await retryReply.click();
    await page.getByText('Recovered fixture reply.', { exact: true }).waitFor();
    assert.equal(stoppedReplyRequests, 2);
    assert.equal(messages.filter(({ content }) => content === 'Stop the fixture reply').length, 1);
    assert.equal(await composer.inputValue(), 'A draft typed during generation');

    const dropConfirmedReply = async (route) => {
      const response = await route.fetch();
      assert.ok(response.ok(), 'The app must save the reply before losing its delivery.');
      const ndjson = (await response.text()).trim().split('\n');
      assert.equal(JSON.parse(ndjson.at(-1)).type, 'done');
      await route.abort('failed');
    };
    await page.route('**/api/chat', dropConfirmedReply, { times: 1 });
    await sendText('Lose response after saving');
    await retryReply.waitFor();
    const recorded = messages.find(({ content }) => content === 'Reply already saved by the server.');
    assert.ok(recorded, 'The assistant reply should already be durable.');
    await retryReply.click();
    await page.getByText('Reply already saved by the server.', { exact: true }).waitFor();
    assert.equal(lostReplyRequests, 1, 'Recovery must reuse the saved reply before calling the provider.');
    assert.deepEqual(messages.filter(({ content }) => content === 'Reply already saved by the server.').map(({ id }) => id), [recorded.id]);
    assert.equal(messages.filter(({ content }) => content === 'Lose response after saving').length, 1);

    await plugins.click();
    await picker.getByRole('button', { name: /web search/i }).click();
    await page.getByText('Web Search is on. Your current message is sent to Brave Search.', { exact: true }).waitFor();
    await sendText('Find today’s fixture news');
    await page.getByText('Fixture news [1].', { exact: true }).waitFor();
    const sourceLink = page.getByRole('link', { name: 'Fixture News', exact: true });
    assert.equal(await sourceLink.getAttribute('href'), fixtureSource);
    assert.deepEqual(searchQueries, ['Find today’s fixture news']);

    await sendText('Search outage');
    await page.getByText('Web Search is temporarily unavailable. Turn it off to send a regular chat.', { exact: true }).waitFor();
    assert.deepEqual(searchQueries, ['Find today’s fixture news', 'Search outage']);

    await page.reload();
    if (viewport.width < 768) await page.getByRole('button', { name: 'Open conversations' }).click();
    await page.getByRole('button', { name: 'My first fixture message' }).click();
    await page.getByText('A saved fixture reply.', { exact: true }).waitFor();
    await sourceLink.waitFor();
    const sourceConversation = conversations[0].id;
    const firstReply = page.getByText('A saved fixture reply.', { exact: true }).locator('..');
    await firstReply.getByRole('button', { name: 'Branch text from here' }).click();
    await page.getByRole('heading', { name: 'Branch: My first fixture message' }).waitFor();
    const branch = conversations.find(({ id }) => id !== sourceConversation);
    assert.ok(branch, 'Expected a second conversation');
    assert.deepEqual(messages.filter(({ conversation_id }) => conversation_id === branch.id).map(({ content }) => content),
      ['My first fixture message', 'A saved fixture reply.']);
    assert.ok(messages.some(({ content, conversation_id }) => conversation_id === sourceConversation && content === 'Fixture news [1].'));
    if (viewport.width < 768) await page.getByRole('button', { name: 'Open conversations' }).click();
    await page.getByRole('link', { name: 'Plans & pricing', exact: true }).waitFor();
    await page.getByRole('button', { name: 'Combine conversations', exact: true }).click();
    await page.getByRole('button', { name: 'My first fixture message', exact: true }).click();
    await page.getByRole('button', { name: 'Branch: My first fixture message', exact: true }).click();
    await page.getByRole('button', { name: 'Combine (2)', exact: true }).click();
    await page.getByText(/Context Fusion is ready/).waitFor();
    assert.equal(fusionSources.length, 2);

    await plugins.click();
    const uploadPicker = page.waitForEvent('filechooser');
    await picker.getByRole('button', { name: /attach a file/i }).click();
    const upload = await uploadPicker;
    await upload.setFiles({ name: 'fixture.txt', mimeType: 'text/plain', buffer: Buffer.from(fixtureFileText) });
    await page.getByRole('button', { name: /fixture\.txt/ }).first().waitFor();
    assert.equal(storage.size, 1);
    assert.ok(chunks.some(({ content }) => content === fixtureFileText));
    await sendText('What does my file say?');
    await page.getByText('The file provides a tide pool schedule. [file:fixture.txt chunk:1]', { exact: true }).waitFor();
    const fusionTitle = conversations[0].title;
    await plugins.click();
    await picker.getByRole('button', { name: 'Image generation', exact: false }).click();
    const imagePrompt = page.getByRole('textbox', { name: 'Image prompt' });
    const generate = page.getByRole('button', { name: 'Generate image' });
    await imagePrompt.fill('A fixture postcard');
    await generate.click();
    await page.getByText('Image generation is available on Pro and Unlimited plans.', { exact: false }).waitFor();
    assert.deepEqual(imageRequests, [], 'A free request must stop before contacting the image provider.');

    subscription = { plan: 'pro', status: 'active' };
    await imagePrompt.fill('A fixture postcard');
    await generate.click();
    const image = page.getByRole('img', { name: 'Generated image: A fixture postcard', exact: true });
    await image.waitFor();
    await image.evaluate((element) => element.decode());
    assert.deepEqual(imageRequests, [{ prompt: 'A fixture postcard', width: 1024, height: 1024 }]);
    assert.equal(imageGenerations[0].status, 'ready');
    assert.deepEqual([...imageStorage.values()], [imageBytes]);
    await page.reload();
    if (viewport.width < 768) await page.getByRole('button', { name: 'Open conversations' }).click();
    await page.getByRole('button', { name: fusionTitle, exact: true }).click();
    await image.waitFor();
    await image.evaluate((element) => element.decode());

    const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
    assert.equal(overflow, false, 'Chat should fit the viewport.');
    assert.deepEqual(errors, []);
    console.log(`Signed-in chat passed at ${viewport.width}px: instructions, plugins, search, sources, branch, fusion, file grounding, image generation, cancellation, retry, and recovery of previously saved replies.`);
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
