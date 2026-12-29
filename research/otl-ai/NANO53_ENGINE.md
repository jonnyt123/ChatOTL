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

The per-record rights_review fields are necessary provenance metadata, but they are not sufficient authorization to train. Preparation hashes the exact raw JSONL bytes and creates a manifest that binds the raw-input hash plus the train, validation and final-test split hashes. Before training, a separate reviewer must inspect the exact raw corpus, source editions, license terms, territorial scope, evidence records, group allocation and overlap/leakage assessment. That reviewer signs a detached Ed25519 approval against the exact prepared manifest. Training, final evaluation and weight loading all re-verify the signature and the signer's identity against an external trusted-reviewer keyring. The keyring must be provisioned out of band and stored outside the repository; adding a public key or review JSON to an ordinary source commit does not create trusted approval. The reviewer keeps the private key offline and never gives it to the training runner. The signing utility records the decision but does not make the legal decision or validate the evidence on the reviewer's behalf.

At least 30 documents and 30 independent source groups are required. Keep related material together under one source_group (for example, the same author or work, conversation thread, or repository). Prefer author-level grouping when multiple works by the same author appear, so one author's style cannot cross the split boundary. Source groups are ranked by a seeded SHA-256 digest and assigned in balanced 80/10/10 group-count proportions (rounded to the nearest group, with at least three groups in each split). This avoids random bucket underfill on the minimum-size corpus while keeping the assignment deterministic and source-group isolated. Train, validation and final-test groups must be disjoint.

The preparation command writes into a sibling staging directory and atomically publishes the complete prepared dataset; a failure removes the incomplete staging directory. The prepared manifest schema v2 binds the SHA-256 of the exact input JSONL bytes and all three split files. Before training, the loader checks split hashes, manifest inventory, source-group separation, document counts, raw and normalized text hashes, and revalidates the full source/license/independent-review contract for every train and validation record. The detached signature additionally binds the full prepared manifest, including the final-test file hash and the group assignments. Training reads only train and validation rows. The final-test file is hash-checked but never parsed or scored by the training function. Before signing, an independent reviewer should still inspect the held-out source material and verify that it remains separate from all training and validation content.

## Commands

Run from the repository root. Keep the raw input JSONL, prepared corpus directory, approval file, reviewer private key, trusted public-key keyring, training checkpoints, exported weights and model run manifests outside the Git checkout. The prepare and signing tools reject repository-local input/prepared paths; preparation is non-training work and does not grant permission to train:

    python research/otl-ai/nano_text.py prepare --input /path/to/reviewed-corpus.jsonl --out /path/to/prepared-corpus

Before sending the source corpus for review, export a text-free, hash-bound inventory for the independent reviewer:

    python research/otl-ai/nano_text.py review-packet --input /path/to/reviewed-corpus.jsonl --prepared /path/to/prepared-corpus --out /secure/review/nano53-corpus-review.json

The packet includes every record's source URL, license URL, declared attribution, per-record rights-review metadata and hashes, plus the exact train/validation/final-test group allocation and split hashes. It deliberately excludes the training text and private keys. The exporter re-hashes the original JSONL, reconstructs all three split hashes from that exact input and seed, checks the train/validation rows, and verifies the prepared final-test file by hash without parsing its contents. It refuses repository-local paths, refuses to overwrite an existing packet, and refuses to call a corpus "awaiting review" if an approval file is already present. Transfer the original corpus separately to the reviewer through an appropriate private channel; the review packet alone is not enough to inspect the source text.

The packet is unsigned and explicitly marks all per-record rights fields as submitter-provided metadata that has not been independently verified. It creates no approval, changes no corpus files, and authorizes no training. If the reviewer rejects or excludes any record, rebuild the raw corpus and prepared splits, then export a new packet against the new hashes.

The export command prints a `review_packet_sha256` fingerprint. Send the packet file to the reviewer through the private review channel, but send that expected fingerprint separately through an authenticated channel. The checksum embedded in the packet is unkeyed: anyone who edits the packet can also recompute the embedded checksum, so it is not an authenticity signature.

After receiving both the packet and the independently communicated fingerprint, the reviewer runs:

    python research/otl-ai/nano_text.py verify-review-packet --packet /secure/review/nano53-corpus-review.json --expected-sha256 "$EXPECTED_REVIEW_PACKET_SHA256"

Verification requires that separately supplied SHA-256 and compares it with the packet's canonical content hash before checking the strict schema, source/license inventories, jurisdictions, deterministic source-group allocation, per-record evidence metadata, and unsigned/unapproved/text-free state. It rejects a missing or mismatched external fingerprint, changed content, added training text, an authorization claim, a non-deterministic split inventory, or a packet stored inside the repository. This fingerprint match confirms the received bytes match the fingerprint delivered through the trusted channel; it does not fetch cited sources, prove rights statements, authenticate reviewer identity, or grant permission to train.

An independent reviewer must inspect the original JSONL and prepared files, supply that same original JSONL to the signer, and sign the exact manifest using their own Ed25519 private key. The signer re-hashes the original file and refuses to sign if it differs from the raw-input hash stored in the prepared manifest. Their matching public key must already be in a separately administered keyring stored outside this repository. The keyring schema is:

    {"schema_version":1,"reviewers":[{"key_id":"reviewer-key-id","reviewer_id":"reviewer-identity","public_key_base64":"RAW_ED25519_PUBLIC_KEY_BASE64","status":"active","independent":true,"conflict_of_interest":false,"scope":"otl_nano_training_corpus"}]}

The public key must be authenticated out of band before it is added to that trust file. Do not place private keys or the trusted keyring in Git. The signer works offline and creates `independent-approval.json` only after making the independent review decision. It also re-verifies all prepared split hashes before reporting success; the final-test file is hash-checked but never parsed or loaded:


    python research/otl-ai/sign_corpus_approval.py --prepared /path/to/prepared-corpus --input-corpus /path/to/reviewed-corpus.jsonl --private-key /secure/reviewer-ed25519-private.pem --trusted-reviewer-keys /secure/trusted-reviewer-keys.json --reviewer-id "reviewer-identity" --reviewer-key-id "reviewer-key-id" --review-id "review-record-id" --edition-scope "Exact works, source editions and corpus scope reviewed" --review-summary "Reviewer-authored description of the rights, territory and leakage decision" --jurisdiction CA --jurisdiction US --evidence-url https://example.org/review-evidence

Verify the detached signature with the same externally managed public-key trust root:

    python research/otl-ai/nano_text.py verify-approval --prepared /path/to/prepared-corpus --trusted-reviewer-keys /secure/trusted-reviewer-keys.json

Only then may the isolated training command proceed:

    python research/otl-ai/nano_text.py train --prepared /path/to/prepared-corpus --out /path/to/nano-run --trusted-reviewer-keys /secure/trusted-reviewer-keys.json --steps 1000 --seed 42 --width 128 --layers 4 --heads 4 --context 256 --batch-size 8 --grad-accum 2 --learning-rate 0.0003 --warmup-steps 100 --save-every 100

Resume must use the same signed approval, trust root, model configuration and training hyperparameters:

    python research/otl-ai/nano_text.py train --prepared /path/to/prepared-corpus --out /path/to/nano-run --trusted-reviewer-keys /secure/trusted-reviewer-keys.json --steps 1000 --seed 42 --width 128 --layers 4 --heads 4 --context 256 --batch-size 8 --grad-accum 2 --resume

Generation and final evaluation also require the external reviewer keyring:

    python research/otl-ai/nano_text.py generate --weights /path/to/nano-run/nano-text-v1.safetensors --trusted-reviewer-keys /secure/trusted-reviewer-keys.json --prompt "Once upon a time" --max-new-tokens 128 --temperature 0.8 --top-k 40 --seed 42

    python research/otl-ai/nano_text.py evaluate-final --prepared /path/to/prepared-corpus --weights /path/to/nano-run/nano-text-v1.safetensors --trusted-reviewer-keys /secure/trusted-reviewer-keys.json --batch-size 8

The keyring path may alternatively be supplied by the `OTL_NANO_TRUSTED_REVIEWER_KEYS` environment variable. It must resolve to a file outside the checkout. The trainer only needs read access to the public-key keyring; it must never receive the reviewer's private signing key.

The final-evaluation command is intentionally one-use per prepared corpus. Run it only after candidate selection and all training/validation tuning are complete. It requires the candidate's run manifest to match the exact prepared-corpus manifest and weight hash. It atomically reserves the final-test split, verifies its bytes again before parsing, rechecks license/provenance and all cross-split IDs, source groups and normalized text, then records only aggregate metrics and candidate/data hashes. It does not retain final-test text or perform optimizer updates. After the reservation starts, the prepared corpus cannot be trained again or scored again; an interrupted or failed final evaluation remains locked for review rather than being silently retried. The report remains experimental and does not approve a model for production.

Use exactly the same model configuration and training hyperparameters when resuming. The CLI exposes learning rate, warmup steps and save interval in addition to model size and batch settings. The checkpoint binds dataset fingerprint, model config, seed, target steps, batch size, gradient accumulation, base and effective warmup, save interval, optimizer identity, weight decay, gradient clipping, learning-rate schedule, loss function, EOS-to-BOS target-masking policy, document-boundary policy and batch-sampling algorithm. The checkpoint schema is version 9 because the training contract now binds the cryptographic corpus-approval digest in addition to document-isolated context, ignore the impossible structural EOS-to-BOS target, and bind the revised overlapping evaluation-context policy. A deterministic content digest covers checkpoint metadata, model tensors, optimizer tensors and RNG state; resume verifies it before loading. Modified or unreadable checkpoints fail closed. Changes to fixed algorithm choices require a checkpoint-schema bump and make older checkpoints ineligible for resume. A changed experiment must use a new output directory. Checkpoints use a separate schema version from prepared-corpus manifests. Validation loss is computed in bounded batches using overlapping windows with a quarter-context stride. Previously, non-overlapping context-sized blocks restarted attention history at every block; this made the first targets in each block use artificially short context. The revised evaluator masks labels already scored by preceding windows, scores every target exactly once, and preserves token-weighted loss and perplexity. The report records `overlapping_quarter_context_stride_v2`; older validation scores are not numerically comparable because their context policy differs. The one-use final-test lock and report use protocol `one_time_frozen_candidate_final_test_v2`; the report records the context policy and stride alongside its aggregate metrics. Evaluation also restores the model's prior train/eval mode. The training API also restores the caller's CPU RNG state, thread count and deterministic-algorithm settings on both success and failure.

Model weights and run manifests are written atomically. Before inference, the weight loader requires the adjacent run manifest and verifies model family, experimental qualification state, configuration, byte count and SHA-256. The run manifest schema is version 3 and records validation perplexity, EOS-boundary diagnostics, artifact hashes, the signed corpus-approval document and digest, the exact prepared-manifest and raw-input hashes, the corpus inventory, the evaluation-context policy in both general and validation-policy fields, and the explicit experimental_unqualified status. Checkpoint schema v9 binds the approval digest into the optimizer/training state. The weight loader verifies the embedded Ed25519 approval against the external trust root before loading weights. Older checkpoints and run manifests are not eligible for resume or inference under this contract.

## Regression tests

The synthetic-fixture suite exercises admission, per-record rights metadata, license attribution, source-group isolation, raw-input and manifest hashing, Ed25519 approval creation and verification, payload/signature/expiry/keyring tampering, rejection of repository-local trust roots, atomic preparation cleanup, final-test isolation, causal attention, exact sampler boundaries, EOS-to-BOS target masking, document-isolated training/evaluation windows, batched evaluation parity, checkpoint content-integrity and interrupted-resume recovery, PyTorch process-state restoration, tied-weight serialization, weight-manifest integrity, weight loading and generation.

    cd research/otl-ai
    python -m unittest -v test_nano_text

GitHub Actions runs the suite on pinned CPU dependencies, compiles the offline reviewer-signing utility, and smoke-tests the prepare, train, evaluate-final, generate, sign-approval and verify-approval CLI entry points. Automated approvals use ephemeral synthetic keys and fixture text only; they do not represent real independent review or authorize any external corpus. Automated approvals use ephemeral synthetic keys and fixture text only; they do not represent real independent review or authorize any external corpus.

## Release gates

Do not start training on external material until a genuine signed review has been verified against an externally provisioned reviewer keyring and the underlying rights evidence has been independently checked. A successful signature check proves the signer possessed the trusted private key and approved these exact corpus hashes; it does not itself prove the legal analysis is correct. Do not use validation to tune against the final-test split. A later qualification process must use a fresh, blind, multi-author evaluation set and pre-registered quality, safety, calibration, latency and artifact-integrity thresholds. Production remains unchanged until the candidate independently passes those gates and receives explicit release approval.
