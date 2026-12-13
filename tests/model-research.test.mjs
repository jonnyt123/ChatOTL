import assert from 'node:assert/strict';
import test from 'node:test';
import { researchModels, modelEvidence, productionDisclosure, researchMetrics, researchDate } from '../lib/model-research.ts';
test('research cards are dated, immutable, experimental and linked to matching evidence', () => {
  assert.equal(researchDate, '2026-12-13');
  assert.equal(researchModels.length, 4);
  assert.equal(new Set(researchModels.map(model => model.id)).size, 4);
  for (const model of researchModels) {
    assert.match(model.commit, /^[a-f0-9]{40}$/);
    assert.match(modelEvidence(model), /github\.com\/jonnyt123\/ChatOTL\/tree\/[a-f0-9]{40}\/research\/otl-ai\//);
    assert.ok(Number.isFinite(model.perplexity) && model.perplexity > 0);
  }
  assert.match(productionDisclosure, /currently use DeepSeek/);
  assert.match(productionDisclosure, /not available in live chat/);
  assert.equal(researchMetrics.trainingTokens, 1396737385);
  assert.ok(researchModels[3].perplexity > researchModels[3].parent);
  assert.match(researchModels[3].limitation, /regressed/);
});
