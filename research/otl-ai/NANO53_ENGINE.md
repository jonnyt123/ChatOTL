# OTL Nano53 document-level byte-language engine

Status: **research implementation; untrained on an approved corpus; not release-qualified**.

This engine is a from-scratch, CPU-first byte-level causal language model. It is a separate research track from ChatOTL's production DeepSeek-backed chat inference. Nothing in this directory changes production model routing or promotes Nano weights.

## Model

The model reinitializes each cloned Transformer block independently with Xavier weights and zero biases; the initialization policy is bound into run manifests and checkpoints so a resume cannot silently cross initialization protocols.

- Vocabulary: 259 IDs — UTF-8 bytes 0–255, PAD 256, BOS 257, EOS 258.
- Architecture: causal Transformer encoder stack with a strict upper-triangular attention mask, learned token/position embeddings, GELU feed-forward blocks, LayerNorm, and tied input/output embeddings.
- Default configuration: width 128, 4 layers, 4 heads, context 256.
- Supported widths: 32, 64, 96, 128, 192, 256; 1–8 layers; 2, 4 or 8 heads; context 32–1024.
- Generation is byte-autoregressive, UTF-8 decoded with replacement for incomplete/invalid byte sequences, and stops on EOS. PAD and BOS are masked from output.
- Training and held-out scoring mask the structural BOS target immediately after EOS. Each document ends at EOS; the next document's BOS starts a fresh sequence and is never treated as a generated token.
- EOS-boundary calibration uses the same generation-legal vocabulary mask as decoding (UTF-8 bytes plus EOS; PAD and BOS excluded), before generation temperature and top-k filtering. The returned metric policy is recorded as `generation_legal_vocabulary_before_temperature_and_top_k_v1`; historical metrics computed over the unmasked 259-token vocabulary are not numerically comparable. Calibration restores the model's original train/eval mode.
- Training windows are sampled from one document at a time, weighted by the number of eligible windows. Evaluation uses overlapping quarter-context windows within each document, masks previously scored labels, and never carries attention context across document boundaries.

This is a compact research baseline, not evidence of general-purpose language competence. A successful training run, falling perplexity, or synthetically generated text does not qualify the model for production.

## Dataset admission contract

The prepare command accepts reviewed JSONL records only. Each record must provide:

- Unique doc_id, source, source_group, and UTF-8 text.
- HTTPS source_url and license_url, an explicitly accepted license identifier, and authorized: true.
- A rights_review record with a review ID, independent reviewer ID, explicit no-conflict declaration, reviewed edition scope, jurisdiction list, HTTPS review-record URL, 64-character SHA-256, and HTTPS evidence URLs.
- At least 40 bytes and at most 64 KiB of UTF-8 text, with at least eight words.
- CC-BY records must include attribution. CDLA-Sharing records must explicitly attest to Results-use review.

The review fields are admission assertions and audit metadata; the engine does not independently authenticate a reviewer or fetch/verify the remote review record. A human must verify the underlying rights evidence and the review-record hash before data is admitted. Do not treat a self-authored JSON assertion as legal clearance.

At least 30 documents and 30 independent source groups are required. Keep related material together under one source_group (for example, the same author or work, conversation thread, or repository). Prefer author-level grouping when multiple works by the same author appear, so one author's style cannot cross the split boundary. Source groups are ranked by a seeded SHA-256 digest and assigned in balanced 80/10/10 group-count proportions (rounded to the nearest group, with at least three groups in each split). This avoids random bucket underfill on the minimum-size corpus while keeping the assignment deterministic and source-group isolated. Train, validation and final-test groups must be disjoint.

The preparation command writes into a sibling staging directory and atomically publishes the complete prepared dataset; a failure removes the incomplete staging directory. The prepared manifest binds all three split files. Before training, the loader checks split hashes, manifest inventory, source-group separation, document counts, raw and normalized text hashes, and revalidates the full source/license/independent-review contract for every train and validation record. It rejects records that no longer match the canonical sanitized representation. It reads only train and validation rows. The final-test file is hash-checked but never parsed or scored by the training function.

## Commands

Run from the repository root:

    python research/otl-ai/nano_text.py prepare --input /path/to/reviewed-corpus.jsonl --out /path/to/prepared-corpus

    python research/otl-ai/nano_text.py train --prepared /path/to/prepared-corpus --out /path/to/nano-run --steps 1000 --seed 42 --width 128 --layers 4 --heads 4 --context 256 --batch-size 8 --grad-accum 2 --learning-rate 0.0003 --warmup-steps 100 --save-every 100

    python research/otl-ai/nano_text.py train --prepared /path/to/prepared-corpus --out /path/to/nano-run --steps 1000 --seed 42 --width 128 --layers 4 --heads 4 --context 256 --batch-size 8 --grad-accum 2 --resume

    python research/otl-ai/nano_text.py generate --weights /path/to/nano-run/nano-text-v1.safetensors --prompt "Once upon a time" --max-new-tokens 128 --temperature 0.8 --top-k 40 --seed 42

    python research/otl-ai/nano_text.py evaluate-final --prepared /path/to/prepared-corpus --weights /path/to/nano-run/nano-text-v1.safetensors --batch-size 8

The final-evaluation command is intentionally one-use per prepared corpus. Run it only after candidate selection and all training/validation tuning are complete. It requires the candidate's run manifest to match the exact prepared-corpus manifest and weight hash. It atomically reserves the final-test split, verifies its bytes again before parsing, rechecks license/provenance and all cross-split IDs, source groups and normalized text, then records only aggregate metrics and candidate/data hashes. It does not retain final-test text or perform optimizer updates. After the reservation starts, the prepared corpus cannot be trained again or scored again; an interrupted or failed final evaluation remains locked for review rather than being silently retried. The report remains experimental and does not approve a model for production.

Use exactly the same model configuration and training hyperparameters when resuming. The CLI exposes learning rate, warmup steps and save interval in addition to model size and batch settings. The checkpoint binds dataset fingerprint, model config, seed, target steps, batch size, gradient accumulation, base and effective warmup, save interval, optimizer identity, weight decay, gradient clipping, learning-rate schedule, loss function, EOS-to-BOS target-masking policy, document-boundary policy and batch-sampling algorithm. The checkpoint schema is version 8 because training/evaluation isolate document context, ignore the impossible structural EOS-to-BOS target, and bind the revised overlapping evaluation-context policy. A deterministic content digest covers checkpoint metadata, model tensors, optimizer tensors and RNG state; resume verifies it before loading. Modified or unreadable checkpoints fail closed. Changes to fixed algorithm choices require a checkpoint-schema bump and make older checkpoints ineligible for resume. A changed experiment must use a new output directory. Checkpoints use a separate schema version from prepared-corpus manifests. Validation loss is computed in bounded batches using overlapping windows with a quarter-context stride. Previously, non-overlapping context-sized blocks restarted attention history at every block; this made the first targets in each block use artificially short context. The revised evaluator masks labels already scored by preceding windows, scores every target exactly once, and preserves token-weighted loss and perplexity. The report records `overlapping_quarter_context_stride_v2`; older validation scores are not numerically comparable because their context policy differs. The one-use final-test lock and report use protocol `one_time_frozen_candidate_final_test_v2`; the report records the context policy and stride alongside its aggregate metrics. Evaluation also restores the model's prior train/eval mode. The training API also restores the caller's CPU RNG state, thread count and deterministic-algorithm settings on both success and failure.

Model weights and run manifests are written atomically. Before inference, the weight loader requires the adjacent run manifest and verifies model family, experimental qualification state, configuration, byte count and SHA-256. The run manifest schema is version 2 and records validation perplexity, EOS-boundary diagnostics, artifact hashes, the evaluation-context policy in both general and validation-policy fields, and the explicit experimental_unqualified status. Run-manifest schema v2 and checkpoint schema v7 bind this metric protocol; older checkpoints and run manifests are not eligible for resume or inference under the revised evaluation policy.

## Regression tests

The synthetic-fixture suite exercises admission, independent-review metadata, license attribution, source-group isolation, manifest and document tampering, atomic preparation cleanup, final-test isolation, causal attention, exact sampler boundaries, EOS-to-BOS target masking, document-isolated training/evaluation windows, batched evaluation parity, checkpoint content-integrity and interrupted-resume recovery, PyTorch process-state restoration, tied-weight serialization, weight-manifest integrity, weight loading and generation.

    cd research/otl-ai
    python -m unittest -v test_nano_text

GitHub Actions runs the suite on pinned CPU dependencies and smoke-tests the train, evaluate-final and generate CLI entry points. The suite does not use customer data or an uncleared corpus.

## Release gates

Do not start training on external material until the rights review and source provenance are independently verified. Do not use validation to tune against the final-test split. A later qualification process must use a fresh, blind, multi-author evaluation set and pre-registered quality, safety, calibration, latency and artifact-integrity thresholds. Production remains unchanged until the candidate independently passes those gates and receives explicit release approval.
