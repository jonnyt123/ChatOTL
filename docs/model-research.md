# OTL Nano — ChatOTL independent model research

Snapshot: 2026-12-27. All Foundation experiments belong to OTL Nano; architecture names are internal variants. The [v1.0 completion charter](https://github.com/jonnyt123/ChatOTL/blob/714958cd094c972d5db63e3d8f5c2cab6fa161da/research/otl-ai/NANO_V1_COMPLETION.md) defines the bounded training schedule and qualification gates. OTL Flash, OTL Core and OTL Reason are planned model-family names, not released models. ChatOTL independently develops and trains compact experimental language models. DeepSeek remains the production default. OTL Nano53 is now an opt-in experimental preview selection in chat, but it has no independently approved training corpus, trained checkpoint or connected inference service yet. See [Nano53 preview status and release gates](NANO53_PREVIEW.md).

## Nano53 release-candidate status

Nano53 is the active release candidate for the next in-house assistant. The ChatOTL chat selector exposes an opt-in experimental preview with a persistent reliability warning. It is not yet an output-capable live model: a real externally trusted Ed25519 corpus approval, training, conversational qualification and a private inference service remain outstanding. Requests fail closed without using a message credit or falling back to DeepSeek. The selector is a product-preview integration, not a model-release claim. [Preview integration and remaining gates](NANO53_PREVIEW.md).

## Evidence and methodology

- Eleven-part TinyStories corpus: 2,715,514 documents, 1,396,737,385 extended-tokenizer tokens, 1,477,573,898 original-tokenizer tokens. These are corpus counts, not measured cumulative training exposures. [Corpus manifest](https://github.com/jonnyt123/ChatOTL/tree/e5ae029481731bde70af386c57a8c3ffd2acc641/research/otl-ai/foundation29/corpus-output).
- Fifteen quarantined human-authored editions: 2,729 segments, 2,769,504 extended tokens, 2,937,721 original tokens; 14,255 comparison records; zero admission. Historical raw editions remain unavailable, so historical clearance is incomplete. [Reconciliation](https://github.com/jonnyt123/ChatOTL/tree/47c1c4c1f0b99c0add56df3145ac727d4fc5a4df/research/otl-ai/foundation45/corpus-output).
- Foundation47 independently recovered 36,000 updates and 27,647,814 causal target exposures. [Audit](https://github.com/jonnyt123/ChatOTL/tree/beff6847da5dbc1d8fc5ef023516e754a85d7e18/research/otl-ai/foundation47/audit-output) verified 248 FP32 tensors, 332 stored INT8 tensors, 248 optimizer states and two samplers.
- Model selection uses validation bits per UTF-8 byte. Fixed unseen perplexity and separate regression panels are reused for controlled comparisons, not new independent tests on every continuation. FP32 and stored/dequantized INT8 are distinct from native INT8 execution.


## Latest experiment decision — Foundation103

The Foundation103 confidence-calibration experiment completed on December 21, 2026. The controlled run performed 2,432 training updates across 17,432,576 token positions. Its independent audit compared the candidate arms with the parent using validation-only selection across the retained, fresh, and MNLI validation panels. The selection rule required per-seed, every-class and high-overlap retention with positive neutral and overall gain; test panels were not used for model selection.

**Outcome: the parent checkpoint was retained and no candidate was promoted.** Training completion is not a release or qualification claim. The existing model cards below therefore continue to describe the previously retained checkpoints. [Foundation103 audit artifacts](https://github.com/jonnyt123/ChatOTL/tree/4bfb3226984b704cd87182b30589cb0796d07a27/research/otl-ai/foundation103/audit-output) · [GitHub Actions run](https://github.com/jonnyt123/ChatOTL/actions/runs/50738333045).

## Specialized research

Native dynamic INT8 numerical executor: 400/400 local transitions, 3,051/3,051 newly generated compound cases, exact native reload. Numeric execution only, historical operand disjointness not proven. [Integrity evidence](https://github.com/jonnyt123/ChatOTL/blob/54529bdb2ef7e6a5a3c9e79edaf9afc3e6c25b45/research/otl-ai/foundation47/native-local-integrity.json).

Explicit-task span routing: 687/1,024 newly authored synthetic tests; 690/1,024 stored INT8. No learned intent routing. [Benchmark](https://github.com/jonnyt123/ChatOTL/tree/18b867db6ac3ef5a312d4f1348d425553f8087b6/research/otl-ai/foundation47/route-output).

## Limitations and intended use

Research and reproducible evaluation only. No general assistant, medical, legal, financial or other high-stakes deployment. Low TinyStories perplexity does not demonstrate broad capabilities. External human-authored editions remain significantly harder; narrative pair consistency regressed slightly even while residual perplexity improved. [Narrative comparison](https://github.com/jonnyt123/ChatOTL/tree/2143531d4e53648913092d94d1dcd51d27b9b7ec/research/otl-ai/foundation45/quality-output). Distant retrieval, general instruction following, broad extraction and arithmetic interpretation remain unqualified. No Context512 promotion.

See [model cards](model-cards.md) and [research source](https://github.com/jonnyt123/ChatOTL/tree/research/otl-models/research/otl-ai). Consult each artifact's source provenance and applicable licenses; this documentation does not grant additional rights.
