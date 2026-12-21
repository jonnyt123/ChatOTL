import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createHmac, randomUUID } from 'node:crypto';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { createServerClient } from '@supabase/ssr';
import { createClient } from '@supabase/supabase-js';
import { strFromU8, unzipSync } from 'fflate';
import { readChatPreferences } from '../lib/chat/preferences.ts';
import { rankFileChunks, RETRIEVAL_CANDIDATES } from '../lib/files/retrieval-ranking.ts';

const appOrigin = 'http://127.0.0.1:3100';
const gatewayOrigin = 'http://127.0.0.1:3101';
const requiredFiles = ['README.md', 'src/checklist.md'];
const secret = process.env.CHATOTL_POSTGREST_JWT_SECRET;
assert.ok(secret?.startsWith('chatotl-disposable-'), 'Use the disposable Supabase fixture.');

function fixtureKey(role) {
  const encode = (value) => Buffer.from(JSON.stringify(value)).toString('base64url');
  const claims = encode({ role, exp: Math.floor(Date.now() / 1000) + 1800 });
  const unsigned = encode({ alg: 'HS256', typ: 'JWT' }) + '.' + claims;
  return unsigned + '.' + createHmac('sha256', secret).update(unsigned).digest('base64url');
}

const anonKey = fixtureKey('anon');
const serviceKey = fixtureKey('service_role');
const providerRequests = [];
const privateFixtureFiles = new Map();
const teamRequests = [];
const planPhases = ['interpret', 'suggest', 'propose', 'agree'];
const agreedChecks = ['The welcome guide and launch checklist are saved.'];
let recoveryBuilderGate;
const cronSecret = 'chatotl-disposable-team-runner';
const gateway = createServer(async (request, response) => {
  try {
    const incoming = new URL(request.url, gatewayOrigin);
    const chunks = [];
    for await (const chunk of request) chunks.push(chunk);
    const body = chunks.length ? Buffer.concat(chunks) : undefined;
    if (incoming.pathname === '/fixture/deepseek-workspace') {
      assert.equal(request.headers.authorization, 'Bearer fixture-deepseek');
      const completion = JSON.parse(body.toString());
      assert.equal(completion.model, 'deepseek-flash');
      const task = JSON.parse(completion.messages.at(-1).content);
      if (task.brief.collaborative) {
        if (task.phase) {
          const index = planPhases.indexOf(task.phase);
          assert.ok(index >= 0);
          assert.deepEqual(task.planning.map(({ phase }) => phase), planPhases.slice(0, index));
          if (index > 0) assert.equal(task.planning.at(-1).summary, 'Planning note for ' + planPhases[index - 1]);
          teamRequests.push(task.phase);
          const output = {
            status: 'ready', summary: 'Planning note for ' + task.phase,
            points: ['Prepare the guide and checklist.'], checks: task.phase === 'agree' ? agreedChecks : [],
          };
          response.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify({
            choices: [{ finish_reason: 'stop', message: { content: JSON.stringify(output) } }],
          }));
          return;
        }
        assert.equal(task.agreedPlan.phase, 'agree');
        assert.deepEqual(task.agreedPlan.checks, agreedChecks);
        const reviewing = Boolean(task.draft);
        const snapshotFiles = reviewing ? task.draft.files : task.previous?.files ?? [];
        const snapshotBytes = snapshotFiles.reduce((sum, file) => sum + Buffer.byteLength(file.content, 'utf8'), 0);
        assert.deepEqual(task.archiveCapacity, { filesUsed: snapshotFiles.length, bytesUsed: snapshotBytes,
          maxFiles: 24, maxFileBytes: 24000, maxTotalBytes: 60000,
          remainingFiles: 24 - snapshotFiles.length, remainingBytes: 60000 - snapshotBytes });
        assert.match(completion.messages[0].content, /24000 bytes per file/);
        teamRequests.push(reviewing ? 'reviewer' : 'builder');
        if (!reviewing && teamRequests.filter((role) => role === 'builder').length === 1) {
          // Simulate a real provider completing transport but returning truncated JSON.
          response.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify({
            choices: [{ finish_reason: 'length', message: { content: '{"summary":"' } }],
          }));
          return;
        }
        if (!reviewing && teamRequests.filter((role) => role === 'builder').length === 2) assert.match(completion.messages[0].content, /previous response exceeded its output budget/);
        if (reviewing && teamRequests.filter((role) => role === 'reviewer').length === 1) {
          response.writeHead(429, { 'Retry-After': '1' }).end();
          return;
        }
        if (reviewing) {
          assert.match(completion.messages[0].content, /independent reviewer/);
          assert.equal(task.attachedFileExcerpts, undefined);
          const guide = task.draft.files.find(({ path }) => path === 'README.md');
          assert.ok(guide);
          assert.equal(guide.content, '# Team project\n' + 'Detailed project section. '.repeat(120) + '\nEND OF COMPLETE GUIDE');
          assert.ok(guide.content.length > 2400);
          assert.equal(guide.truncated, undefined);
        } else if (task.previous) {
          assert.deepEqual(task.previous.reviewerChanges, ['Add or fill src/checklist.md.']);
          await recoveryBuilderGate;
        }
        const missingChecklist = reviewing && !task.draft.files.some(({ path }) => path === 'src/checklist.md');
        const needsRevision = missingChecklist && !task.brief.requiredFiles?.length;
        const output = reviewing
          ? needsRevision
            ? { status: 'changes_requested', summary: 'The launch checklist is still missing.', changes: ['Add or fill src/checklist.md.'] }
            : { status: 'ready', summary: 'The reviewed guide meets the brief.', changes: [] }
          : {
              summary: task.previous ? 'Added the missing checklist' : 'Wrote the first guide',
              artifact: task.previous ? 'Updated guide with a checklist' : 'First guide',
              nextStep: '',
              readyForReview: true,
              files: task.previous ? [{ path: 'src/checklist.md', content: '# Checklist' }] : [{ path: 'README.md', content: '# Team project\n' + 'Detailed project section. '.repeat(120) + '\nEND OF COMPLETE GUIDE' }],
            };
        response.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify({
          choices: [{ finish_reason: 'stop', message: { content: JSON.stringify(output) } }],
        }));
        return;
      }

      assert.deepEqual(task.brief.requiredFiles, requiredFiles);
      assert.deepEqual(task.attachedFileExcerpts, task.feedback ? [] : [
        { document_name: 'workspace-notes.txt', chunk_index: 0, excerpt: 'A disposable project reference.' },
      ]);
      providerRequests.push(task);
      const content = JSON.stringify({
        summary: 'Saved the fixture draft',
        artifact: task.previous ? 'Draft with a checklist' : 'First draft',
        nextStep: '',
        readyForReview: true,
        files: task.previous ? [{ path: 'src/checklist.md', content: '# Checklist' }] : [{ path: 'README.md', content: '# Fixture' }],
      });
      response.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify({
        choices: [{ finish_reason: 'stop', message: { content } }],
      }));
      return;
    }

    // Only the binary Storage download is simulated. Auth and all database
    // requests below use disposable GoTrue and real PostgREST/PostgreSQL.
    const object = incoming.pathname.match(/^\/storage\/v1\/object\/(?:authenticated\/)?chatotl-files\/(.+)$/);
    if (object && request.method === 'GET') {
      const path = decodeURIComponent(object[1]);
      const identity = await fetch('http://127.0.0.1:3103/user', {
        headers: { authorization: request.headers.authorization ?? '' },
      });
      const actor = identity.ok ? await identity.json() : null;
      const file = privateFixtureFiles.get(path);
      if (!actor?.id || !path.startsWith(actor.id + '/') || !file) {
        response.writeHead(404).end(); return;
      }
      response.writeHead(200, { 'content-type': 'text/plain' }).end(file); return;
    }
    const [, service, version] = incoming.pathname.split('/');
    if (version !== 'v1' || (service !== 'auth' && service !== 'rest')) {
      response.writeHead(404).end();
      return;
    }
    const upstream = new URL(service === 'auth' ? 'http://127.0.0.1:3103' : 'http://127.0.0.1:3102');
    upstream.pathname = incoming.pathname.slice(`/${service}/v1`.length) || '/';
    upstream.search = incoming.search;
    const headers = new Headers();
    for (const name of ['accept', 'accept-profile', 'authorization', 'content-profile', 'content-type', 'prefer']) {
      if (request.headers[name]) headers.set(name, request.headers[name]);
    }
    const data = await fetch(upstream, { method: request.method, headers, body, redirect: 'manual' });
    const outgoing = {};
    for (const name of ['content-type', 'content-range', 'preference-applied']) {
      const value = data.headers.get(name);
      if (value) outgoing[name] = value;
    }
    response.writeHead(data.status, outgoing).end(Buffer.from(await data.arrayBuffer()));
  } catch (error) {
    console.error('Local Supabase gateway request failed:', error.message);
    if (!response.headersSent) response.writeHead(500);
    response.end();
  }
});

const appEnv = {
  ...process.env,
  NEXT_PUBLIC_SUPABASE_URL: gatewayOrigin,
  NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY: anonKey,
  NEXT_PUBLIC_SITE_URL: appOrigin,
  SUPABASE_SERVICE_ROLE_KEY: serviceKey,
  DEEPSEEK_API_KEY: 'ci-placeholder',
  PROJECT_WORKSPACES_ENABLED: 'true',
  PROJECT_RUNNER_ENABLED: 'true',
  DEEPSEEK_WORKSPACE_API_KEY: 'fixture-deepseek',
  CRON_SECRET: cronSecret,
};
const admin = createClient(gatewayOrigin, serviceKey, {
  auth: { persistSession: false, autoRefreshToken: false },
});

async function dataFrom(request) {
  const { data, error } = await request;
  assert.equal(error, null, error?.message);
  return data;
}

async function signIn(role) {
  const email = `${role}-${randomUUID()}@example.test`;
  const password = 'fixture-' + randomUUID();
  const { user } = await dataFrom(admin.auth.admin.createUser({ email, password, email_confirm: true }));
  const cookies = new Map();
  const supabase = createServerClient(gatewayOrigin, anonKey, {
    cookies: {
      getAll: () => [...cookies].map(([name, value]) => ({ name, value })),
      setAll(values) {
        for (const { name, value } of values) {
          if (value) cookies.set(name, value);
          else cookies.delete(name);
        }
      },
    },
  });
  const session = await dataFrom(supabase.auth.signInWithPassword({ email, password }));
  assert.equal(session.user.id, user.id);
  assert.ok(cookies.size > 0, 'A native sign-in should supply session cookies.');
  return {
    id: user.id,
    supabase,
    headers: { Cookie: [...cookies].map(([name, value]) => `${name}=${encodeURIComponent(value)}`).join('; ') },
  };
}

function request(path, { actor, method = 'GET', body } = {}) {
  const headers = new Headers(actor?.headers);
  if (body !== undefined) headers.set('Content-Type', 'application/json');
  return fetch(appOrigin + path, { method, headers, body: JSON.stringify(body), redirect: 'manual' });
}

async function json(request, status = 200) {
  const response = await request;
  const data = await response.json();
  assert.equal(response.status, status, data.error ?? `Unexpected HTTP response from ${response.url}`);
  return data;
}

gateway.listen(3101, '127.0.0.1');
await once(gateway, 'listening');
let app;
async function startApp(env) {
  app = spawn(process.execPath, [
    '--import', fileURLToPath(new URL('./fixtures/redirect-web-search.mjs', import.meta.url)),
    'node_modules/next/dist/bin/next', 'start', '--hostname', '127.0.0.1', '--port', '3100',
  ], { env, stdio: 'inherit' });
  for (let attempt = 0; ; attempt++) {
    assert.equal(app.exitCode, null);
    const response = await fetch(appOrigin, { signal: AbortSignal.timeout(1000) }).catch(() => null);
    if (response?.ok) break;
    assert.ok(attempt < 80, 'Next.js did not start.');
    await delay(250);
  }
}

try {
  const owner = await signIn('owner');
  const other = await signIn('free');

  const settings = owner.supabase.from('user_settings');
  const savedInstructions = 'Use plain language.';
  await dataFrom(settings.upsert({ user_id: owner.id, system_instructions: savedInstructions }, { onConflict: 'user_id' }));
  const firstRead = await readChatPreferences(owner.supabase, owner.id);
  assert.equal(firstRead.error, null);
  assert.equal(firstRead.ideaButtonsAvailable, true);
  assert.equal(firstRead.autoReadResponsesAvailable, true);
  assert.deepEqual(firstRead.data, { system_instructions: savedInstructions, chat_idea_buttons: true, auto_read_responses: false });
  await dataFrom(settings.upsert({ user_id: owner.id, chat_idea_buttons: false, auto_read_responses: true }, { onConflict: 'user_id' }));

  const isolatedRead = await readChatPreferences(other.supabase, owner.id);
  assert.equal(isolatedRead.error, null);
  assert.equal(isolatedRead.data, null);
  const foreignWrite = await other.supabase.from('user_settings').upsert({
    user_id: owner.id, chat_idea_buttons: true, auto_read_responses: false,
  }, { onConflict: 'user_id' });
  assert.equal(foreignWrite.error?.code, '42501');

  const afterWrite = await readChatPreferences(owner.supabase, owner.id);
  assert.equal(afterWrite.error, null);
  assert.equal(afterWrite.autoReadResponsesAvailable, true);
  assert.deepEqual(afterWrite.data, { system_instructions: savedInstructions, chat_idea_buttons: false, auto_read_responses: true });
  console.log('Signed-in chat preferences passed with Supabase Auth and PostgREST, including owner isolation.');

  await dataFrom(admin.from('subscriptions').insert({ user_id: owner.id, plan: 'pro', status: 'active' }));

  // Exercise the actual RPC via signed-in PostgREST, not a mocked response.
  const anonymous = createClient(gatewayOrigin, anonKey, { auth: { persistSession: false, autoRefreshToken: false } });
  const deniedQuota = await anonymous.rpc('consume_message_quota');
  assert.ok(deniedQuota.error, 'Anonymous quota consumption must fail.');
  const proQuota = await dataFrom(owner.supabase.rpc('consume_message_quota'));
  assert.deepEqual(proQuota, { allowed: true, plan: 'pro', used: 1, limit: 1000 });
  for (let used = 1; used <= 10; used++) {
    assert.deepEqual(await dataFrom(other.supabase.rpc('consume_message_quota')),
      { allowed: true, plan: 'free', used, limit: 10 });
  }
  assert.deepEqual(await dataFrom(other.supabase.rpc('consume_message_quota')),
    { allowed: false, plan: 'free', used: 10, limit: 10 });
  assert.deepEqual(await dataFrom(other.supabase.from('usage_monthly').select('messages_used').eq('user_id', owner.id)), []);
  assert.deepEqual(await dataFrom(owner.supabase.from('usage_monthly').select('messages_used').eq('user_id', owner.id)),
    [{ messages_used: 1 }]);
  const privateRpc = await other.supabase.schema('private').rpc('consume_message_quota');
  assert.ok(privateRpc.error, 'Private schema must not be exposed through PostgREST.');
  const directWrite = await other.supabase.from('usage_monthly').update({ messages_used: 0 }).eq('user_id', other.id);
  assert.ok(!directWrite.error || directWrite.error.code === '42501');
  assert.deepEqual(await dataFrom(other.supabase.from('usage_monthly').select('messages_used').eq('user_id', other.id)),
    [{ messages_used: 10 }]);
  console.log('Quota RPC passed: anonymous and private API denied, plan limits enforced, owner isolation and direct-write protection.');


  const build = spawn(process.execPath, ['node_modules/next/dist/bin/next', 'build'], { env: appEnv, stdio: 'inherit' });
  const [buildExit] = await once(build, 'exit');
  assert.equal(buildExit, 0, 'Next.js build failed.');
  await startApp(appEnv);

  // Real authenticated PostgREST and API ownership checks for conversation revisions.
  {
  const sourceId = randomUUID(), promptId = randomUUID(), readyId = randomUUID(), foreignId = randomUUID(), pendingId = randomUUID();
  await dataFrom(owner.supabase.from('conversations').insert({id:sourceId,user_id:owner.id,title:'Original ownership fixture',model:'deepseek-chat'}));
  await dataFrom(owner.supabase.from('messages').insert({id:promptId,user_id:owner.id,conversation_id:sourceId,role:'user',content:'Original text'}));
  await dataFrom(admin.from('documents').insert([
    {id:readyId,user_id:owner.id,name:'Owned ready file',status:'ready'},
    {id:foreignId,user_id:other.id,name:'Foreign ready file',status:'ready'},
    {id:pendingId,user_id:owner.id,name:'Pending file',status:'processing'},
  ]));
  const foreignRename = await other.supabase.from('conversations').update({title:'Forbidden'}).eq('id',sourceId).select('id');
  assert.ok(foreignRename.error || foreignRename.data.length === 0);
  const renamed = await dataFrom(owner.supabase.from('conversations').update({title:'Owner renamed'}).eq('id',sourceId).eq('user_id',owner.id).select('title'));
  assert.deepEqual(renamed,[{title:'Owner renamed'}]);
  const revision = {conversationId:sourceId,messageId:promptId,revisionMode:'edit',revisionText:'Revised text',revisionDocumentIds:[readyId]};
  await json(request('/api/chat/branch',{actor:other,method:'POST',body:revision}),404);
  const beforeBranches = await dataFrom(owner.supabase.from('conversations').select('id').order('id'));
  for (const id of [foreignId,pendingId,randomUUID()]) {
    await json(request('/api/chat/branch',{actor:owner,method:'POST',body:{...revision,revisionDocumentIds:[id]}}),422);
  }
  await json(request('/api/chat/branch',{actor:owner,method:'POST',body:{...revision,revisionDocumentIds:[readyId,readyId]}}),400);
  assert.deepEqual(await dataFrom(owner.supabase.from('conversations').select('id').order('id')),beforeBranches);
  const revised = await json(request('/api/chat/branch',{actor:owner,method:'POST',body:revision}),201);
  assert.deepEqual(revised.documentIds,[readyId]);
  assert.deepEqual(revised.messages.map(row=>row.content),['Revised text']);
  const regenerated = await json(request('/api/chat/branch',{actor:owner,method:'POST',body:{conversationId:sourceId,messageId:promptId,revisionMode:'regenerate',revisionDocumentIds:[readyId]}}),201);
  assert.deepEqual(regenerated.documentIds,[readyId]);
  assert.deepEqual(regenerated.messages.map(row=>row.content),['Original text']);
  assert.deepEqual(await dataFrom(owner.supabase.from('conversation_documents').select('document_id').eq('conversation_id',regenerated.conversation.id)),[{document_id:readyId}]);
  assert.deepEqual(await dataFrom(owner.supabase.from('conversation_documents').select('document_id').eq('conversation_id',revised.conversation.id)),[{document_id:readyId}]);
  assert.deepEqual(await dataFrom(other.supabase.from('conversation_documents').select('document_id').eq('conversation_id',revised.conversation.id)),[]);
  assert.deepEqual(await dataFrom(owner.supabase.from('messages').select('content').eq('conversation_id',sourceId)),[{content:'Original text'}]);
  console.log('Real PostgreSQL conversation rename and revision ownership, attachment readiness and original-history preservation passed.');
  }

  const signedOut = await request('/workspaces');
  assert.equal(signedOut.status, 307);
  const redirect = new URL(signedOut.headers.get('location'), appOrigin);
  assert.equal(redirect.pathname, '/auth');
  assert.equal(redirect.searchParams.get('next'), '/workspaces');
  assert.equal((await request('/workspaces', { actor: owner })).status, 200);

  const draft = { title: 'Native Supabase workspace', goal: 'Write documentation',
    completion_criteria: 'Include a checklist', web_search_enabled: false, required_files: requiredFiles,
    run_web_search_default: true, run_files_default: true };
  await json(request('/api/workspaces', { actor: other, method: 'POST', body: draft }), 403);
  const { workspace } = await json(request('/api/workspaces', { actor: owner, method: 'POST', body: draft }), 201);
  assert.deepEqual(workspace.required_files, requiredFiles);
  assert.equal(workspace.run_web_search_default, false);
  assert.equal(workspace.run_files_default, true);
  assert.deepEqual((await json(request('/api/workspaces', { actor: other }))).workspaces, []);

  // Recover two incomplete registrations concurrently through the real Next
  // API, owner-authenticated PostgREST and unique PostgreSQL index constraints.
  for (const status of ['processing', 'failed']) {
    const id = randomUUID();
    const name = 'recovery-fixture.txt';
    const storagePath = owner.id + '/' + id + '/' + name;
    const content = 'Recover this disposable document exactly.';
    const sizeBytes = Buffer.byteLength(content);
    const payload = { id, name, mimeType: 'text/plain', sizeBytes, storagePath, conversationId: workspace.conversation_id };
    privateFixtureFiles.set(storagePath, Buffer.from(content));
    await dataFrom(admin.from('documents').insert({ id, user_id: owner.id, name, status, mime_type: 'text/plain', storage_path: storagePath, size_bytes: sizeBytes }));
    if (status === 'failed') await dataFrom(admin.from('document_chunks').insert({ document_id: id, user_id: owner.id, chunk_index: 0, content }));
    await json(request('/api/files', { actor: other, method: 'POST', body: payload }), 400);
    const recovered = await Promise.all([1, 2].map(() => json(request('/api/files', { actor: owner, method: 'POST', body: payload }))));
    assert.ok(recovered.every(value => value.document.id === id && value.document.status === 'ready'));
    assert.deepEqual(await dataFrom(owner.supabase.from('document_chunks').select('chunk_index,content').eq('document_id', id)), [{ chunk_index: 0, content }]);
    assert.equal((await dataFrom(owner.supabase.from('conversation_documents').select('document_id').eq('document_id', id))).length, 1);
    assert.deepEqual(await dataFrom(other.supabase.from('documents').select('id').eq('id', id)), []);
    assert.equal(privateFixtureFiles.get(storagePath).toString(), content);
    // Remove only the disposable fixture row, never real production data.
    await dataFrom(admin.from('documents').delete().eq('id', id));
    privateFixtureFiles.delete(storagePath);
  }
  const mismatchId = randomUUID();
  const mismatchPath = owner.id + '/' + mismatchId + '/mismatch.txt';
  privateFixtureFiles.set(mismatchPath, Buffer.from('correct'));
  await dataFrom(admin.from('documents').insert({ id: mismatchId, user_id: owner.id, name: 'mismatch.txt', status: 'processing', mime_type: 'text/plain', storage_path: mismatchPath, size_bytes: 7 }));
  await dataFrom(admin.from('document_chunks').insert({ document_id: mismatchId, user_id: owner.id, chunk_index: 0, content: 'wrong' }));
  await json(request('/api/files', { actor: owner, method: 'POST', body: {
    id: mismatchId, name: 'mismatch.txt', mimeType: 'text/plain', sizeBytes: 7, storagePath: mismatchPath, conversationId: workspace.conversation_id,
  } }), 409);
  assert.deepEqual(await dataFrom(owner.supabase.from('documents').select('status').eq('id', mismatchId)), [{ status: 'processing' }]);
  assert.deepEqual(await dataFrom(owner.supabase.from('document_chunks').select('content').eq('document_id', mismatchId)), [{ content: 'wrong' }]);
  await dataFrom(admin.from('documents').delete().eq('id', mismatchId));
  privateFixtureFiles.delete(mismatchPath);
  console.log('Concurrent registration recovery passed with actual PostgreSQL uniqueness, exact-index validation and owner isolation.');

  // Actual PostgreSQL English FTS, PostgREST ordering/limits and owner RLS.
  const retrievalId = randomUUID(), foreignId = randomUUID();
  await dataFrom(admin.from('documents').insert([
    { id: retrievalId, user_id: owner.id, name: 'ranking.txt', status: 'ready' },
    { id: foreignId, user_id: other.id, name: 'foreign-ranking.txt', status: 'ready' },
  ]));
  await dataFrom(admin.from('document_chunks').insert([
    ...Array.from({ length: 60 }, (_, i) => ({ document_id: retrievalId, user_id: owner.id, chunk_index: i,
      content: i === 59 ? 'delivery invoice reference delivery invoice reference delivery invoice reference' : i === 17 ? 'delivery invoice exact reference alpha' : 'delivery invoice references archive' })),
    { document_id: foreignId, user_id: other.id, chunk_index: 0, content: 'delivery invoice reference foreign secret' },
  ]));
  const candidates = await dataFrom(owner.supabase.from('document_chunks').select('document_id,chunk_index,content')
    .in('document_id', [retrievalId, foreignId]).textSearch('search_vector', 'delivery invoice reference', { type: 'websearch', config: 'english' })
    .order('chunk_index', { ascending: true }).order('document_id', { ascending: true }).limit(RETRIEVAL_CANDIDATES));
  assert.equal(candidates.length, 48);
  assert.ok(candidates.every(row => row.document_id === retrievalId));
  assert.equal(candidates[47].chunk_index, 47);
  assert.equal(rankFileChunks(candidates, 'delivery invoice reference', [retrievalId])[0].chunk_index, 17);
  const ranked = await dataFrom(owner.supabase.rpc('rank_document_chunks_v1', {
    p_document_ids: [retrievalId, foreignId], p_question: 'delivery invoice reference',
  }));
  assert.equal(ranked.length, 10);
  assert.equal(ranked[0].chunk_index, 59, 'best match beyond candidate 48');
  assert.ok(ranked.every(row => row.document_id === retrievalId));
  assert.deepEqual(await dataFrom(other.supabase.rpc('rank_document_chunks_v1', {
    p_document_ids: [retrievalId], p_question: 'delivery invoice reference',
  })), []);
  assert.deepEqual(await dataFrom(owner.supabase.rpc('rank_document_chunks_v1', {
    p_document_ids: [retrievalId], p_question: 'the and',
  })), []);
  assert.deepEqual(await dataFrom(owner.supabase.rpc('rank_document_chunks_v1', {
    p_document_ids: Array(9).fill(retrievalId), p_question: 'delivery invoice reference',
  })), []);
  await dataFrom(admin.from('documents').delete().in('id', [retrievalId, foreignId]));
  console.log('Retrieval candidate coverage, real English full-text search and database owner isolation passed.');

  const readRuns = (actor) => json(request('/api/workspaces/runs?workspace=' + workspace.id, { actor }));
  assert.equal((await readRuns(owner)).hasProjectFiles, false);
  const documentId = randomUUID();
  await dataFrom(admin.from('documents').insert({ id: documentId, user_id: owner.id, name: 'workspace-notes.txt', status: 'ready' }));
  await dataFrom(admin.from('conversation_documents').insert({
    document_id: documentId, conversation_id: workspace.conversation_id, user_id: owner.id,
  }));
  await dataFrom(admin.from('document_chunks').insert({
    document_id: documentId, user_id: owner.id, chunk_index: 0, content: 'A disposable project reference.',
  }));
  assert.equal((await readRuns(owner)).hasProjectFiles, true);
  assert.equal((await readRuns(other)).hasProjectFiles, false);

  const queue = { workspace: workspace.id, useWebSearch: false, useProjectFiles: true };
  const { run } = await json(request('/api/workspaces/runs', { actor: owner, method: 'POST', body: queue }), 201);
  const approve = (actor, step, status) => json(request('/api/workspaces', {
    actor, method: 'PATCH', body: { id: workspace.id, action: 'approve', runId: run.id, step },
  }), status);
  await approve(owner, 1, 404);
  const denied = await owner.supabase.rpc('claim_project_workspace_run_scoped', { p_run_id: run.id, p_user_id: owner.id });
  assert.equal(denied.error?.code, '42501');
  const advance = (id, actor, status) => json(request('/api/workspaces/runs', {
    actor, method: 'PATCH', body: { id, action: 'advance' },
  }), status);
  await advance(run.id, other, 409);
  assert.equal(providerRequests.length, 0);

  assert.equal((await advance(run.id, owner)).processed, true);
  const { runs: [first] } = await readRuns(owner);
  assert.equal(first.state, 'queued');
  assert.equal(first.steps[0].readyForReview, false);
  const requiredChecks = [{ path: 'README.md', status: 'present' }, { path: 'src/checklist.md', status: 'missing' }];
  assert.deepEqual(first.steps[0].requiredFileChecks, requiredChecks);

  assert.equal((await advance(run.id, owner)).processed, true);
  const { runs: [current] } = await readRuns(owner);
  assert.equal(current.state, 'review');
  assert.deepEqual(providerRequests[1].previous.requiredFileChecks, requiredChecks);
  assert.deepEqual((await readRuns(other)).runs, []);

  const archive = '/api/workspaces/runs/' + run.id + '/archive?step=1';
  assert.equal((await request(archive)).status, 401);
  assert.equal((await request(archive, { actor: other })).status, 404);
  const download = await request(archive, { actor: owner });
  assert.equal(download.status, 200);
  const contents = unzipSync(new Uint8Array(await download.arrayBuffer()));
  assert.equal(strFromU8(contents['project/README.md']), '# Fixture');
  assert.match(strFromU8(contents['WORKSPACE-REVIEW.md']), /First draft/);

  await approve(other, 2, 403);
  await dataFrom(admin.from('subscriptions').insert({ user_id: other.id, plan: 'pro', status: 'active' }));
  await approve(other, 2, 404);
  await approve(owner, 1, 409);
  const updateRequirements = (paths) => json(request('/api/workspaces', {
    actor: owner, method: 'PATCH', body: { ...draft, id: workspace.id, required_files: paths },
  }));
  await updateRequirements([...requiredFiles, 'extra.md']);
  await approve(owner, 2, 409);
  await updateRequirements(requiredFiles);
  const { workspace: approved } = await approve(owner, 2);
  assert.equal(approved.status, 'complete');
  assert.equal(approved.approved_run_id, run.id);
  assert.equal(approved.approved_step, 2);

  const { run: branch } = await json(request('/api/workspaces/runs', {
    actor: owner, method: 'POST', body: { ...queue, useProjectFiles: false, parentRunId: run.id, parentStep: 1, feedback: 'Resume first draft' },
  }), 201);
  assert.equal(branch.parent_step, 1);
  assert.equal((await advance(branch.id, owner)).processed, true);
  assert.equal(providerRequests[2].previous.artifact, 'First draft');
  assert.deepEqual((await readRuns(owner)).runs.find(({ id }) => id === run.id).steps, current.steps);
  const { workspaces: [latestWorkspace] } = await json(request('/api/workspaces', { actor: owner }));
  assert.equal(latestWorkspace.approved_run_id, run.id);
  assert.equal(latestWorkspace.approved_step, 2);
  const pinned = await request('/api/workspaces/runs/' + latestWorkspace.approved_run_id + '/archive?step=' + latestWorkspace.approved_step, { actor: owner });
  assert.equal(pinned.status, 200);
  const pinnedFiles = unzipSync(new Uint8Array(await pinned.arrayBuffer()));
  assert.equal(strFromU8(pinnedFiles['project/src/checklist.md']), '# Checklist');
  console.log('Native Supabase workspace flow passed: password sign-in, Next.js routes, owner isolation, saved plugin defaults, file review, pinned approval, ZIP export, saved-step recovery.');

  const { workspace: teamProject } = await json(request('/api/workspaces', {
    actor: other, method: 'POST', body: { ...draft, title: 'Two-AI fixture project' },
  }), 201);
  const teamQueue = { workspace: teamProject.id, useWebSearch: false, collaborative: true };
  await json(request('/api/workspaces/runs', { actor: owner, method: 'POST', body: teamQueue }), 404);
  const { run: team } = await json(request('/api/workspaces/runs', { actor: other, method: 'POST', body: teamQueue }), 201);
  assert.equal(team.collaborative, true);
  assert.equal(team.max_steps, 6);

  const tick = () => json(fetch(appOrigin + '/api/workspace-runner', {
    headers: { Authorization: 'Bearer ' + cronSecret },
  }));
  const readTeamRun = async (actor = other) => (await json(request('/api/workspaces/runs?workspace=' + teamProject.id, { actor }))).runs[0];
  assert.equal(await readTeamRun(owner), undefined);
  const overview = (actor) => json(request('/api/workspaces/runs?overview=true', { actor }));
  assert.deepEqual((await overview(owner)).projects, []);

  for (const [index, phase] of planPhases.entries()) {
    assert.equal((await tick()).processed, true);
    const planning = await readTeamRun();
    assert.equal(planning.max_steps, 10);
    assert.equal(planning.attempts, index + 1);
    assert.deepEqual(planning.planning.map((note) => note.phase), planPhases.slice(0, index + 1));
    assert.equal(planning.planning.at(-1).phase, phase);
    assert.deepEqual(planning.steps, []);
    assert.equal(planning.state, 'queued');
    assert.equal((await overview(other)).projects[0].planningPhase, planPhases[index + 1]);
  }

  assert.equal((await tick()).processed, true);
  const truncatedDraft = await readTeamRun();
  assert.equal(truncatedDraft.state, 'queued');
  assert.equal(truncatedDraft.attempts, 5);
  assert.match(truncatedDraft.last_error, /reached the response limit/);
  assert.deepEqual(truncatedDraft.steps, []);
  assert.deepEqual(truncatedDraft.planning.map(note => note.phase), planPhases);
  const builderRetryDelay = Date.parse(truncatedDraft.retry_at) - Date.now();
  assert.ok(builderRetryDelay >= 55_000 && builderRetryDelay <= 65_000,
    'The first failure should wait about one minute after four saved planning turns.');
  assert.equal((await tick()).processed, false);
  await dataFrom(admin.from('project_workspace_runs').update({ retry_at: new Date(0).toISOString() }).eq('id', team.id));

  assert.equal((await tick()).processed, true);
  const savedDraft = await readTeamRun();
  assert.equal(savedDraft.state, 'queued');
  assert.equal(savedDraft.steps[0].readyForReview, false);
  assert.equal(savedDraft.steps[0].agentReview.status, 'pending');
  assert.deepEqual((await overview(other)).projects, [{
    workspaceId: teamProject.id, title: teamProject.title, state: 'queued', retry_at: null, reviewPending: true,
  }]);

  assert.equal((await tick()).processed, true);
  const awaitingRetry = await readTeamRun();
  assert.match(awaitingRetry.last_error, /HTTP 429/);
  const reviewerRetryDelay = Date.parse(awaitingRetry.retry_at) - Date.now();
  assert.ok(reviewerRetryDelay >= 115_000 && reviewerRetryDelay <= 125_000,
    'The second failure should wait about two minutes after five saved turns.');
  assert.deepEqual(awaitingRetry.planning, savedDraft.planning);
  assert.deepEqual(awaitingRetry.steps, savedDraft.steps);
  assert.equal((await tick()).processed, false);
  await dataFrom(admin.from('project_workspace_runs').update({ retry_at: new Date(0).toISOString() }).eq('id', team.id));

  assert.equal((await tick()).processed, true);
  const firstReview = await readTeamRun();
  assert.equal(firstReview.steps.length, 1);
  assert.equal(firstReview.steps[0].agentReview.status, 'changes_requested');
  assert.deepEqual(firstReview.steps[0].agentReview.changes, ['Add or fill src/checklist.md.']);

  assert.equal((await tick()).processed, true);
  assert.equal((await readTeamRun()).steps[1].agentReview.status, 'pending');
  assert.equal((await tick()).processed, true);
  const completedTeamRun = await readTeamRun();
  assert.equal(completedTeamRun.state, 'review');
  assert.equal(completedTeamRun.attempts, 10);
  assert.equal(completedTeamRun.last_error, null);
  assert.equal(completedTeamRun.steps[1].agentReview.status, 'ready');
  assert.equal(completedTeamRun.steps[1].readyForReview, true);
  assert.equal(completedTeamRun.steps[1].files.length, 2);
  assert.deepEqual((await overview(other)).projects, [{
    workspaceId: teamProject.id, title: teamProject.title, state: 'review', retry_at: null, reviewPending: false,
  }]);
  assert.deepEqual(teamRequests, [...planPhases, 'builder', 'builder', 'reviewer', 'reviewer', 'builder', 'reviewer']);
  assert.equal((await tick()).processed, false);
  console.log('Two-AI background run passed: one turn per tick, truncated Builder recovery, durable draft, reviewer retry, revisions, and ready for owner review.');

  const launch = (actor, body, expected = 201) => json(request('/api/workspaces', { actor, method: 'POST', body }), expected);
  const brief = { action: 'build_with_team', launchId: randomUUID(), goal: 'Draft a welcome guide for a neighborhood seed swap.' };
  const free = await signIn('free-launch');
  assert.equal((await launch(free, brief, 402)).upgradeRequired, true);
  await launch(other, { ...brief, launchId: 'not-a-uuid' }, 400);
  const [firstLaunch, duplicate] = await Promise.all([launch(other, brief), launch(other, brief)]);
  assert.equal(firstLaunch.workspace.id, duplicate.workspace.id);
  assert.equal(firstLaunch.workspace.goal, brief.goal);
  const id = firstLaunch.workspace.id;
  const { runs: queued } = await json(request('/api/workspaces/runs?workspace=' + id, { actor: other }));
  assert.equal(queued.length, 1);
  assert.equal(queued[0].state, 'queued');
  assert.equal(queued[0].collaborative, true);
  await launch(other, { ...brief, goal: 'A different goal for the same launch key.' }, 409);
  const ownedConversations = () => admin.from('conversations').select('id').eq('user_id', other.id).order('id');
  const beforeLimit = await dataFrom(ownedConversations());
  await launch(other, { ...brief, launchId: randomUUID(), goal: 'Write a third project.' }, 429);
  assert.deepEqual(await dataFrom(ownedConversations()), beforeLimit);
  const accessible = await json(request('/api/workspaces?project=' + id, { actor: other }));
  assert.ok(accessible.workspaces.some((workspace) => workspace.id === id));
  const inaccessible = await json(request('/api/workspaces?project=' + id, { actor: owner }));
  assert.equal(inaccessible.workspaces.some((workspace) => workspace.id === id), false);
  console.log('Chat-to-two-AI launch passed: duplicate requests share one run, quota failures roll back, and progress stays private.');

  const recent = (await overview(other)).projects;
  assert.deepEqual(recent.map(({ workspaceId }) => workspaceId), [id, teamProject.id]);
  assert.deepEqual((await overview(owner)).projects, []);
  console.log('Two-AI project overview passed: active and finished runs, pending reviews, and owner-only summaries.');

  // Simulate the reported historical failure after planning, at the quota cap.
  const oldFailure = 'The provider could not complete this step. Saved progress is still available.';
  await dataFrom(admin.from('project_workspace_runs').update({state:'failed', attempts:5, steps:[], last_error:oldFailure}).eq('id',team.id));
  const retry = (actor, status) => json(request('/api/workspaces/runs', {actor, method:'PATCH', body:{id:team.id,action:'retry'}}), status);
  const cap = await json(request('/api/workspaces/runs', {actor:other,method:'POST',body:teamQueue}),429);
  assert.equal(cap.code,'WORKSPACE_DAILY_LIMIT');
  await retry(owner,404);
  const {run: reopened} = await retry(other,200);
  assert.equal(reopened.id,team.id);
  assert.equal(reopened.attempts,5);
  assert.equal(reopened.max_steps,10);
  assert.deepEqual(reopened.planning,completedTeamRun.planning);
  assert.deepEqual(reopened.steps,[]);
  assert.equal(reopened.state,'queued');
  await retry(other,409);
  const afterRetry = await json(request('/api/workspaces/runs?workspace='+teamProject.id,{actor:other}));
  assert.equal(afterRetry.runs.length,1);
  await dataFrom(admin.from('project_workspace_runs').update({state:'review', attempts:completedTeamRun.attempts, steps:completedTeamRun.steps, last_error:null}).eq('id',team.id));
  console.log('Failed-run recovery passed: same run and remaining budget at daily quota, saved plan retained, cross-account and duplicate retry denied.');
  // Recover a real saved row after a search outage without using another daily slot.
  const searchFailure = 'Web Search has reached its usage limit. Retry this run later, or continue without Web Search.';
  const retryWithoutSearch = (actor,status) => json(request('/api/workspaces/runs',{actor,method:'PATCH',body:{id:team.id,action:'retry',withoutWebSearch:true}}),status);
  await dataFrom(admin.from('project_workspace_runs').update({state:'failed',attempts:5,steps:[],last_error:oldFailure}).eq('id',team.id));
  await retryWithoutSearch(other,409);
  await dataFrom(admin.from('project_workspace_runs').update({use_web_search:true,last_error:searchFailure}).eq('id',team.id));
  await retryWithoutSearch(owner,404);
  const {run: withoutSearch} = await retryWithoutSearch(other,200);
  assert.equal(withoutSearch.id,team.id);
  assert.equal(withoutSearch.attempts,5);
  assert.deepEqual(withoutSearch.planning,completedTeamRun.planning);
  const searchRow = await dataFrom(admin.from('project_workspace_runs').select('use_web_search').eq('id',team.id).single());
  assert.equal(searchRow.use_web_search,false);
  await retryWithoutSearch(other,409);
  await dataFrom(admin.from('project_workspace_runs').update({state:'review',attempts:completedTeamRun.attempts,steps:completedTeamRun.steps,last_error:null}).eq('id',team.id));
  console.log('Search recovery passed: same budget, saved plan, explicitly disabled search, unauthorized and duplicate requests denied.');

  const stopped = once(app, 'exit');
  app.kill();
  await stopped;
  const workflowEnv = {
    WORKFLOW_TARGET_WORLD: 'local',
    WORKFLOW_LOCAL_BASE_URL: appOrigin,
    WORKFLOW_LOCAL_DATA_DIR: fileURLToPath(new URL('../.next/workflow-test-data', import.meta.url)),
  };
  await startApp({
    ...appEnv,
    ...workflowEnv,
    PROJECT_WORKFLOW_ENABLED: 'true',
    SUPABASE_SECRET_KEY: serviceKey,
    SUPABASE_SERVICE_ROLE_KEY: '',
    CRON_SECRET: '',
  });
  const workflowOwner = await signIn('workflow-owner');
  await dataFrom(admin.from('subscriptions').insert({ user_id: workflowOwner.id, plan: 'pro', status: 'active' }));
  const startOfUnattended = teamRequests.length;
  const { workspace: workflowProject } = await launch(workflowOwner, {
    action: 'build_with_team', launchId: randomUUID(), goal: 'Build a welcome guide and launch checklist for a neighborhood book swap.',
  });
  const { runs: [durableRun] } = await json(request('/api/workspaces/runs?workspace=' + workflowProject.id, { actor: workflowOwner }));
  assert.equal(durableRun.collaborative, true);
  assert.ok(durableRun.workflow_run_id, 'The local Workflow runtime must acknowledge the enqueue.');
  assert.equal((await request('/api/workspace-runner')).status, 404);

  async function waitForReview() {
    for (let attempt = 0; attempt < 60; attempt++) {
      const { runs } = await json(request('/api/workspaces/runs?workspace=' + workflowProject.id, { actor: workflowOwner }));
      const run = runs.find(({ id }) => id === durableRun.id);
      if (run?.state === 'review' || run?.state === 'failed') return run;
      await delay(400);
    }
    assert.fail('The workflow did not finish within the test deadline.');
  }

  const completed = await waitForReview();
  assert.equal(completed.state, 'review');
  assert.equal(completed.attempts, 8);
  assert.deepEqual(completed.planning.map(({ phase }) => phase), planPhases);
  assert.deepEqual(completed.planning.at(-1).checks, agreedChecks);
  assert.deepEqual(teamRequests.slice(startOfUnattended), [...planPhases, 'builder', 'reviewer', 'builder', 'reviewer']);
  assert.equal(completed.steps.at(-1).files.length, 2);
  const completedZip = await request('/api/workspaces/runs/' + durableRun.id + '/archive', { actor: workflowOwner });
  assert.equal(completedZip.status, 200);
  const completedFiles = unzipSync(new Uint8Array(await completedZip.arrayBuffer()));
  assert.equal(strFromU8(completedFiles['project/src/checklist.md']), '# Checklist');
  assert.match(strFromU8(completedFiles['WORKSPACE-REVIEW.md']), /## Agreed plan/);
  assert.equal(completed.steps[0].agentReview.status, 'changes_requested');
  assert.equal(completed.steps[1].agentReview.status, 'ready');
  console.log('One-prompt workflow passed: four planning turns and four alternating development turns completed without input or scheduler calls.');

  Object.assign(process.env, workflowEnv);
  const { getRun } = await import('workflow/api');
  const receipt = getRun(durableRun.workflow_run_id);
  let workflowStatus;
  for (let attempt = 0; attempt < 30; attempt++) {
    workflowStatus = await receipt.status;
    if (workflowStatus === 'completed') break;
    await delay(200);
  }
  assert.equal(workflowStatus, 'completed');

  // Recreate the saved state left by a workflow that stopped between turns.
  await dataFrom(admin.from('project_workspace_runs').update({
    state: 'queued', attempts: 6, steps: [completed.steps[0]],
  }).eq('id', durableRun.id));
  const checkBackground = (actor, expected = 200) => json(request('/api/workspaces/runs', {
    actor, method: 'PATCH', body: { id: durableRun.id, action: 'background' },
  }), expected);
  await checkBackground(other, 404);

  const callsBeforeRecovery = teamRequests.length;
  let releaseBuilder;
  recoveryBuilderGate = new Promise((resolve) => { releaseBuilder = resolve; });
  try {
    const restarted = await checkBackground(workflowOwner);
    assert.equal(restarted.background, 'restarted');
    assert.ok(restarted.run.workflow_run_id);
    assert.notEqual(restarted.run.workflow_run_id, durableRun.workflow_run_id);
    assert.deepEqual(restarted.run.steps, [completed.steps[0]]);
    const current = await Promise.all([checkBackground(workflowOwner), checkBackground(workflowOwner)]);
    for (const check of current) {
      assert.equal(check.background, 'running');
      assert.equal(check.run.workflow_run_id, restarted.run.workflow_run_id);
    }
  } finally {
    releaseBuilder();
  }

  const recovered = await waitForReview();
  assert.equal(recovered.state, 'review');
  assert.equal(recovered.attempts, 8);
  assert.deepEqual(recovered.planning, completed.planning);
  assert.equal(recovered.steps[1].agentReview.status, 'ready');
  assert.deepEqual(teamRequests.slice(callsBeforeRecovery), ['builder', 'reviewer']);
  console.log('Background recovery passed: restarted a completed workflow, kept the draft and budget, and reused the replacement for concurrent checks.');

  const revisionPath = '/api/workspaces/runs/' + durableRun.id + '/revision';
  const edit = { step: recovered.steps.length, path: 'README.md', content: '# Owner revised guide' };
  const revise = (actor, body = edit) => request(revisionPath, { actor, method: 'POST', body });
  assert.equal((await revise(other)).status, 404);
  assert.equal((await revise(workflowOwner, { ...edit, path: '../unsafe' })).status, 400);
  const results = await Promise.all([revise(workflowOwner), revise(workflowOwner)]);
  assert.deepEqual(results.map(r => r.status).sort(), [201,409]);
  const { run: edited } = await results.find(r => r.status === 201).json();
  assert.equal(edited.state, 'ended');
  assert.equal(edited.attempts, recovered.attempts);
  assert.deepEqual(edited.steps.slice(0,-1), recovered.steps);
  assert.equal(edited.steps.at(-1).manualRevision, true);
  assert.equal(edited.steps.at(-1).agentReview, undefined);
  assert.equal(edited.steps.at(-1).files.find(file => file.path === 'README.md').content, edit.content);
  const newZip = await request('/api/workspaces/runs/' + durableRun.id + '/archive', { actor: workflowOwner });
  assert.equal(strFromU8(unzipSync(new Uint8Array(await newZip.arrayBuffer()))['project/README.md']), edit.content);
  const historicalZip = await request('/api/workspaces/runs/' + durableRun.id + '/archive?step=' + edit.step, { actor: workflowOwner });
  assert.equal(strFromU8(unzipSync(new Uint8Array(await historicalZip.arrayBuffer()))['project/README.md']), recovered.steps.at(-1).files.find(file => file.path === 'README.md').content);
  console.log('Manual revision passed: immutable original, exact archive, same budget, and concurrent/cross-account edits denied.');
  let version = edited;
  async function operation(body) {
    const response = await revise(workflowOwner, { step: version.steps.length, ...body });
    assert.equal(response.status, 201);
    const previous = version;
    version = (await response.json()).run;
    assert.deepEqual(version.steps.slice(0,-1),previous.steps);
    assert.equal(version.attempts, recovered.attempts);
  }
  await operation({action:'create',path:'demo/index.html',content:'<h1>Demo</h1>'});
  assert.equal((await revise(workflowOwner,{step:version.steps.length,action:'create',path:'README.MD',content:''})).status,400);
  await operation({action:'rename',path:'demo/index.html',newPath:'demo/home.html'});
  assert.ok(version.steps.at(-1).files.some(f=>f.path==='demo/home.html'));
  await operation({action:'delete',path:'demo/home.html'});
  assert.ok(!version.steps.at(-1).files.some(f=>f.path==='demo/home.html'));
  await operation({action:'restore',restoreStep:edit.step});
  assert.deepEqual(version.steps.at(-1).files,recovered.steps.at(-1).files);
  console.log('File lifecycle passed: create, rename, delete, restore, collision rejection and immutable history.');
} finally {
  if (app?.exitCode === null && app.signalCode === null) {
    const stopped = once(app, 'exit');
    app.kill();
    await stopped;
  }
  gateway.closeAllConnections();
  await new Promise((resolve) => gateway.close(resolve));
}
