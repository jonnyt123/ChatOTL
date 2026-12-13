# OTL Nano — v1.0 completion charter

Decision date: 2026-12-13. This charter consolidates the Foundation research program under **OTL Nano**. Foundation batch numbers are experiment identifiers, not customer-facing model versions. Wide, Deep12, Deep FF1536, Wide FF1536 and the context/response/numerical specialists are architecture or component variants within Nano. Existing checkpoint IDs and artifact paths remain immutable. No renaming of legacy registry IDs or production provider configuration.

## Scope

Nano v1.0 is a compact, independently trained CPU-oriented research language model for short, simple text completion and controlled generation. It is the foundation of our future model development, not a general-purpose assistant or a replacement for DeepSeek. OTL Flash, OTL Core and OTL Reason are reserved planned product-family names, not claims of trained, released or mapped models. Specialist arithmetic and extraction components remain separate experimental interfaces; their scores are not Nano's general-language accuracy.

## Candidate and stopping rule

The leading ordinary-wide candidate as of this decision is step 468640, commit 705ce7e8fcde5ce976bb439fb9c2f3ff271b2e33, path foundation44/wide-output. Fixed unseen PPL 2.9654800573, regression 2.9562949375, stored INT8 regression 2.9619260645. Foundation47 run 49162352043 is active (24,000 wide + 12,000 twelve-layer FF1536 updates); recover and compare its retained outputs first. Deep12 step336640 (3.0003107936) and Deep FF1536 step294640 (3.0280312898) remain controls. Wide FF1536 step456640 (2.9831624504) regressed versus its parent and is not selected. Selection uses a predeclared validation panel, not fresh final tests. 

1. Aim for fixed unseen PPL <= 2.95 on the established panel, with no regression beyond measurement tolerance on the separate fixed regression panel relative to the selected parent.
2. After recovering Foundation47, allow at most two additional 24,000-update ordinary-wide continuation batches (48,000 updates total) before freezing the v1 candidate. No paid compute or duplicate runs. Stop sooner at the target or when two consecutive retained continuations each improve fixed unseen PPL by less than 0.25% relative to their respective parents.
3. At the stopping point select the best eligible retained candidate by validation performance and the predeclared regression guard; preserve all stronger controls and optimizer states. A plateau or compute cap is a reason to stop training, not evidence of qualification. A candidate that misses a mandatory release gate is labeled an archived experimental snapshot, not a completed qualified v1.0 release.
4. Freeze the candidate, tokenizer, decoding configuration, evaluation protocol and corpus manifest before final tests. Final test failures are recorded; do not tune against them or relabel them as fresh. Further development is Nano v1.x or a separately approved research batch with a new independent test panel.

## Mandatory Nano v1.0 research-completion gates

All gates require evidence tied to the exact selected immutable checkpoint; no missing results or planned runs count as passes. Thresholds are proposed project acceptance criteria adopted on this decision date, not existing measurements or industry standards.

| Gate | Acceptance criterion |
| --- | --- |
| Artifact integrity | Exact FP32 weights, stored INT8 weights, tokenizer, model config, optimizer and sampler state; verified SHA256 manifest; independent finite-state/tensor audit; exact interrupted 8 versus 4+4 updates; repeatable loading in a clean CPU environment. |
| Corpus provenance | Verify admitted corpus hashes, exact counts, all 1,980 exclusions, training/validation separation and licenses/provenance for admitted sources. Keep all 15 quarantined editions out unless independently cleared. Record unresolved historical provenance explicitly; no public weight distribution until applicable rights and historical concerns are resolved. |
| Fresh language prediction | New independently prepared, licensed, deduplicated evaluation of >=512 distinct short documents, not used in training or selection; compare frozen candidate and frozen best prior wide on identical tokenization. Candidate must be no worse than parent PPL and separately report document-weighted and token-weighted results. |
| Narrative coherence | >=256 new balanced ordered-vs-shuffled/unrelated comparisons (both correct per pair), with at least 65% complete-pair accuracy; no degradation on a fixed historical regression control beyond 2 percentage points. Report counts and uncertainty. |
| Generated text | >=100 independently authored short completion prompts within Nano's declared scope, evaluated blind against the frozen parent using a predefined relevance, coherence and repetition rubric. >=80% acceptable; no more than 5% severe repetition or malformed outputs. Report termination separately (>=95% within the defined budget for prompts requiring an ending). No cherry-picked examples. |
| Quantization | Stored INT8 is evaluated on the same frozen qualification suite, no more than 1% relative PPL increase and no more than 2 percentage points loss of narrative or generation acceptance. Distinguish stored/dequantized from native INT8. Report actual CPU throughput, time to first token and peak RSS; do not claim mobile results without hardware measurements. |
| Reproducibility and handoff | A single versioned Nano release bundle with source, actual weights, optimizer, tokenizer, configuration, licenses/notices, provenance, all raw evaluation records, benchmark commands, limitations and verified SHA256 checksums. Clean-environment offline inference and checksum verification must pass. |

The 2.95 fixed-panel milestone is a training goal, not by itself a release gate. Optional specialist features (closed grammar arithmetic, direct ASCII span copy, explicit task routing, context adapters) may be documented with exact scope and evidence but are not mandatory for completing the core Nano text model. If bundled, each must have its own separate qualification and limitations. No broad arithmetic, general instructions, distant retrieval or Context512 claims.

## Production readiness is a separate decision

Even a completed Nano v1.0 research release does not authorize customer-facing use. Production requires an explicitly defined supported use case, independent safety and abuse evaluations, rights clearance, security and authentication, isolation, reliability, streaming/cancellation, measured target-device/service latency and memory, cost/usage controls, plan entitlements, monitoring and rollback, and explicit owner approval. Preserve the fail-closed legacy registry and release_policy.py. No unqualified model routing or DeepSeek replacement.

## Status at charter adoption

Research candidate exists. Qualification remains incomplete: fresh independent language panel, blind generation review, narrative threshold, release bundle and target-runtime measurements are not verified. Current general human instruction, broad arithmetic interpretation and distant retrieval are unqualified. Historical corpus clearance remains incomplete. This decision does not assert completion or start training.
