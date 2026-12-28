import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import {
  CHAT_MODEL_OPTIONS,
  OTL_NANO53_PREVIEW_MODEL,
  OTL_NANO53_PREVIEW_WARNING,
  chatModelLabel,
  isChatModel,
} from '../lib/ai/models.ts';

test('Nano53 is an explicit experimental chat option without replacing DeepSeek defaults', () => {
  assert.equal(CHAT_MODEL_OPTIONS[0].value, 'deepseek-chat');
  assert.equal(CHAT_MODEL_OPTIONS[1].value, 'deepseek-reasoner');
  assert.equal(CHAT_MODEL_OPTIONS[2].value, OTL_NANO53_PREVIEW_MODEL);
  assert.equal(chatModelLabel(OTL_NANO53_PREVIEW_MODEL), 'OTL Nano53 · Experimental');
  assert.equal(isChatModel(OTL_NANO53_PREVIEW_MODEL), true);
  assert.equal(isChatModel('unknown-model'), false);
  assert.match(OTL_NANO53_PREVIEW_WARNING, /active development/i);
  assert.match(OTL_NANO53_PREVIEW_WARNING, /incomplete, incorrect, or nonsensical/i);
  assert.match(OTL_NANO53_PREVIEW_WARNING, /never silently falls back/i);
});


test('chat UI persists model selection and keeps the Nano53 warning visible', () => {
  const page = readFileSync(new URL('../app/chat/page.tsx', import.meta.url), 'utf8');
  assert.match(page, /id="chat-model-select"/);
  assert.match(page, /value=\{selectedModel\}/);
  assert.match(page, /update\(\{ model: nextModel \}\)/);
  assert.match(page, /\.select\('id,model'\)/);
  assert.match(page, /updatedConversation\?\.id !== conversationId/);
  assert.match(page, /Could not confirm the model change/);
  assert.match(page, /OTL Nano53 experimental warning/);
  assert.match(page, /OTL_NANO53_PREVIEW_WARNING/);
  assert.match(page, /model: activeConversation\?\.model \?\? draftModel/);
});

test('Nano53 provider availability is checked before quota and never falls back', () => {
  const route = readFileSync(new URL('../app/api/chat/route.ts', import.meta.url), 'utf8');
  assert.match(route, /new Set\(\['deepseek-chat', 'deepseek-reasoner', OTL_NANO53_PREVIEW_MODEL\]\)/);
  assert.match(route, /model === OTL_NANO53_PREVIEW_MODEL\s*\? getNano53PreviewProvider\(\)\s*:\s*getDefaultProvider\(\)/);
  const providerSelection = route.indexOf('const candidateProvider = model === OTL_NANO53_PREVIEW_MODEL');
  const unavailableGuard = route.indexOf('if (!candidateProvider)', providerSelection);
  const quotaCharge = route.indexOf("supabase.rpc('consume_message_quota')");
  assert.ok(providerSelection >= 0 && unavailableGuard > providerSelection);
  assert.ok(quotaCharge > unavailableGuard, 'Nano53 availability must be checked before charging message quota');
  assert.match(route, /No message credit was used\./);
});
