import assert from 'node:assert/strict';
import test from 'node:test';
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
