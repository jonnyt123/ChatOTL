# OTL Nano — experimental architecture cards

Dated snapshot: 2026-12-27. These are legacy variants of OTL Nano, not four separate customer-facing models. All four are independently trained compact causal language-model research checkpoints, with tied embeddings, 1,028-token vocabulary, 96 hidden width, four attention heads and 96-token context. They are not production assistants. DeepSeek remains the production default. OTL Nano53 is selectable as an opt-in experimental preview in chat, but its independent training corpus, trained checkpoint and inference service are not yet available. See [Nano53 preview status](NANO53_PREVIEW.md).

| Model | Layers / FFN | Selected step | Parent unseen PPL | Unseen PPL | FP32 regression PPL | Stored INT8 regression PPL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Wide | 8 / 768 | 468640 | 2.970509 | 2.965480 | 2.956295 | 2.961926 |
| Deep12 | 12 / 768 | 336640 | 3.022959 | 3.000311 | 2.988401 | 2.992488 |
| Deep FF1536 | 12 / 1536 | 294640 | 3.036459 | 3.028031 | 3.015136 | 3.019102 |
| Wide FF1536 | 8 / 1536 | 456640 | 2.970509 | 2.983162 | 2.977260 | 2.980757 |

## Wide
1,595,712 parameters; strongest retained ordinary-wide fixed-panel checkpoint. [Weights, optimizer, benchmark and hashes](https://github.com/jonnyt123/ChatOTL/tree/705ce7e8fcde5ce976bb439fb9c2f3ff271b2e33/research/otl-ai/foundation44/wide-output).

## Deep12
Conservative learning-rate continuation of the stronger audited parent, 12,000 updates, bit-exact interrupted recovery. [Weights, optimizer, benchmark and hashes](https://github.com/jonnyt123/ChatOTL/tree/7c7af757cd9bd3fbfbcf51bce2e7a60613be87ac/research/otl-ai/foundation45/deep-output).

## Deep FF1536
Twelve-layer expanded feed-forward architecture. Earlier checkpoint showed better perplexity than wide on 14 of 15 external editions; this newer checkpoint has not yet been independently compared on those editions. [Weights, optimizer, benchmark and hashes](https://github.com/jonnyt123/ChatOTL/tree/5b27dda63a0b1702cbdf795af82d8428a5440144/research/otl-ai/foundation44/scale-output).

## Wide FF1536
2,781,504 parameters. Function-preserving migration of eight FFNs with exact retained parameter regions and optimizer moments, zero migration logit delta, and bit-exact interrupted recovery. Perplexity regressed relative to parent; rejected for promotion. [Migration, weights, benchmark and hashes](https://github.com/jonnyt123/ChatOTL/tree/0261034a7d67356b93c5a902d6c585b3925f95c1/research/otl-ai/foundation46/capacity-output).


## Latest selection decision

Foundation103 completed a separate confidence-calibration experiment on December 21, 2026 (2,432 training updates; 17,432,576 token positions). Its independent validation-only selector retained the parent checkpoint, so no new card or checkpoint is promoted here. These four cards continue to describe the previously retained variants. [Audit artifacts](https://github.com/jonnyt123/ChatOTL/tree/4bfb3226984b704cd87182b30589cb0796d07a27/research/otl-ai/foundation103/audit-output).

## Intended use, evaluation and limitations

These artifacts are intended for controlled research and reproducibility, not general consumer or high-stakes use. Dataset scope, evaluation methodology, provenance limitations and specialized tests are described in [model-research.md](model-research.md). No production deployment, general intelligence, privacy guarantee, complete historical data clearance or new licensing permission is claimed. No fine-tuning on private customer content is claimed.
