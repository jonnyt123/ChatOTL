/** Dated, immutable research evidence. Not a production model registry. */
export const researchDate = '2026-12-21';
export const researchDescription = 'Explore ChatOTL’s independently trained language models, neural architectures, evaluation results and limitations.';
export const productionDisclosure = 'DeepSeek remains ChatOTL’s production default. OTL Nano53 is an opt-in experimental preview choice, but no approved training checkpoint or inference service is connected yet. Nano53 requests fail closed and never fall back to DeepSeek.';
export const nano53ReleaseCandidate = {
  id: 'nano53',
  name: 'OTL Nano53',
  status: 'selectable_experimental_preview',
  trainingCorpusApproval: 'pending_independent_review',
  trainedCheckpointAvailable: false,
  inferenceServiceAvailable: false,
  productionQualified: false,
  warning: 'Responses may be incomplete, incorrect, or nonsensical. Do not rely on them for important decisions.',
} as const;
export const researchRepo = 'https://github.com/jonnyt123/ChatOTL';
export const researchBranch = researchRepo + '/tree/research/otl-models/research/otl-ai';
export const researchModels = [
  { id: 'wide', name: 'Wide', architecture: '8 layers · 96 hidden width · 768 FFN · 1,028 vocabulary · 96-token context', step: 468640, perplexity: 2.9654800573, parent: 2.9705094163, regression: 2.9562949375, int8Regression: 2.9619260645, commit: '705ce7e8fcde5ce976bb439fb9c2f3ff271b2e33', path: 'foundation44/wide-output', limitation: 'Best retained ordinary-wide fixed-panel result; not general assistant qualification.' },
  { id: 'deep', name: 'Deep12', architecture: '12 layers · 96 hidden width · 768 FFN · 1,028 vocabulary · 96-token context', step: 336640, perplexity: 3.0003107936, parent: 3.0229585847, regression: 2.9884005915, int8Regression: 2.9924877364, commit: '7c7af757cd9bd3fbfbcf51bce2e7a60613be87ac', path: 'foundation45/deep-output', limitation: 'Conservative continuation improved on its stronger parent; not independently released.' },
  { id: 'ff1536', name: 'Deep FF1536', architecture: '12 layers · 96 hidden width · 1,536 FFN · 1,028 vocabulary · 96-token context', step: 294640, perplexity: 3.0280312898, parent: 3.0364588796, regression: 3.0151355873, int8Regression: 3.0191022427, commit: '5b27dda63a0b1702cbdf795af82d8428a5440144', path: 'foundation44/scale-output', limitation: 'Earlier checkpoint performed better than wide on 14 of 15 external editions; current checkpoint needs separate external evaluation.' },
  { id: 'wide1536', name: 'Wide FF1536', architecture: '8 layers · 96 hidden width · 1,536 FFN · 1,028 vocabulary · 96-token context', step: 456640, perplexity: 2.9831624504, parent: 2.9705094163, regression: 2.9772602629, int8Regression: 2.9807569424, commit: '0261034a7d67356b93c5a902d6c585b3925f95c1', path: 'foundation46/capacity-output', limitation: '2,781,504 parameters; migration preserved parent logits exactly, but perplexity regressed. Not promoted.' },
] as const;
export function modelEvidence(model: (typeof researchModels)[number]) {
  return researchRepo + '/tree/' + model.commit + '/research/otl-ai/' + model.path;
}
export const researchMetrics = { documents: 2715514, trainingTokens: 1396737385, originalTokens: 1477573898, quarantinedEditions: 15, quarantinedTokens: 2769504, recoveredUpdates: 36000, recoveredTargets: 27647814 } as const;
export const researchSources = {
  audit: researchRepo + '/tree/beff6847da5dbc1d8fc5ef023516e754a85d7e18/research/otl-ai/foundation47/audit-output',
  corpus: researchRepo + '/tree/47c1c4c1f0b99c0add56df3145ac727d4fc5a4df/research/otl-ai/foundation45/corpus-output',
  corpusTraining: researchRepo + '/tree/e5ae029481731bde70af386c57a8c3ffd2acc641/research/otl-ai/foundation29/corpus-output',
  narrative: researchRepo + '/tree/2143531d4e53648913092d94d1dcd51d27b9b7ec/research/otl-ai/foundation45/quality-output',
  extraction: researchRepo + '/tree/18b867db6ac3ef5a312d4f1348d425553f8087b6/research/otl-ai/foundation47/route-output',
  native: researchRepo + '/blob/54529bdb2ef7e6a5a3c9e79edaf9afc3e6c25b45/research/otl-ai/foundation47/native-local-integrity.json',
} as const;

/** The latest completed experiment is not a promoted model checkpoint. */
export const latestFoundationExperiment = {
  id: 'foundation103',
  name: 'Foundation103 confidence-calibration experiment',
  completed: '2026-12-21',
  runId: '50738333045',
  trainingUpdates: 2432,
  positions: 17432576,
  selected: 'parent',
  promoted: false,
  outcome: 'The experiment completed, but the independent validation-only selector retained the parent checkpoint. No new model was promoted.',
  evidence: 'https://github.com/jonnyt123/ChatOTL/tree/4bfb3226984b704cd87182b30589cb0796d07a27/research/otl-ai/foundation103/audit-output',
} as const;
