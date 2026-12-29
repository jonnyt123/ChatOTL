import assert from 'node:assert/strict';
import test from 'node:test';
import { researchModels, modelEvidence, productionDisclosure, researchMetrics, researchDate, latestFoundationExperiment, nano53ReleaseCandidate } from '../lib/model-research.ts';
test('research cards are dated, immutable, experimental and linked to matching evidence', () => {
  assert.equal(researchDate, '2026-12-21');
  assert.equal(researchModels.length, 4);
  assert.equal(new Set(researchModels.map(model => model.id)).size, 4);
  for (const model of researchModels) {
    assert.match(model.commit, /^[a-f0-9]{40}$/);
    assert.match(modelEvidence(model), /github\.com\/jonnyt123\/ChatOTL\/tree\/[a-f0-9]{40}\/research\/otl-ai\//);
    assert.ok(Number.isFinite(model.perplexity) && model.perplexity > 0);
  }
  assert.match(productionDisclosure, /DeepSeek remains ChatOTL’s production default/);
  assert.match(productionDisclosure, /opt-in experimental preview/);
  assert.match(productionDisclosure, /never fall back to DeepSeek/);
  assert.equal(nano53ReleaseCandidate.status, 'selectable_experimental_preview');
  assert.equal(nano53ReleaseCandidate.trainedCheckpointAvailable, false);
  assert.equal(nano53ReleaseCandidate.inferenceServiceAvailable, false);
  assert.equal(nano53ReleaseCandidate.productionQualified, false);
  assert.match(nano53ReleaseCandidate.warning, /incomplete, incorrect, or nonsensical/);
  assert.equal(researchMetrics.trainingTokens, 1396737385);
  assert.ok(researchModels[3].perplexity > researchModels[3].parent);
  assert.match(researchModels[3].limitation, /regressed/);
});

test('latest Foundation103 experiment is reported without implying model promotion', () => {
  assert.equal(latestFoundationExperiment.runId, '50738333045');
  assert.equal(latestFoundationExperiment.trainingUpdates, 2432);
  assert.equal(latestFoundationExperiment.positions, 17432576);
  assert.equal(latestFoundationExperiment.selected, 'parent');
  assert.equal(latestFoundationExperiment.promoted, false);
  assert.match(latestFoundationExperiment.outcome, /no new model was promoted/i);
  assert.match(latestFoundationExperiment.evidence, /foundation103\/audit-output$/);
});
