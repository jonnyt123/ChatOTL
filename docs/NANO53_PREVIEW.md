# OTL Nano53 experimental preview

## What users see

The ChatOTL chat model selector includes **OTL Nano53 · Experimental**. DeepSeek Chat remains the default for new conversations. Model selection is saved on the conversation, so reopening a conversation preserves its selected model.

When Nano53 is selected, ChatOTL displays a persistent warning:

> OTL Nano53 is still under active development and has not passed release qualification. Responses may be incomplete, incorrect, or nonsensical. Do not rely on them for important decisions.

The preview is opt-in. Existing conversations and users remain on their previously selected model unless they explicitly change it.

Nano53's research engine now requires a detached Ed25519 approval over the exact raw input hash and prepared-manifest hash before training, final evaluation or weight loading. Raw and prepared corpus files, approvals and reviewer keys are required to remain outside the Git checkout. The reviewer's public key must already be provisioned in a separately administered keyring outside the repository. The offline signer and approval format are documented in [NANO53_ENGINE.md](../research/otl-ai/NANO53_ENGINE.md). The signing utility does not determine whether rights are cleared; that remains the independent reviewer's responsibility.

## Current availability

The independent-review workflow now supports both exporting and verifying a text-free packet. After preparing the exact corpus and splits, export the packet with the command documented in [NANO53_ENGINE.md](../research/otl-ai/NANO53_ENGINE.md), then independently run:

```bash
python research/otl-ai/nano_text.py verify-review-packet --packet /secure/review/nano53-corpus-review.json --expected-sha256 "$EXPECTED_REVIEW_PACKET_SHA256"
```

Send the expected fingerprint from the export command through a separate authenticated channel; the checksum inside the packet is unkeyed and can be recomputed by anyone who edits the file. Verification compares the received packet against that independently communicated fingerprint, then checks inventory consistency and unsigned/text-free status. It does not establish legal clearance or authenticate the reviewer.

The selector and routing boundary are implemented, but Nano53 is **not yet able to answer in the live application**:

- No independently approved external training corpus has been admitted. Nano53's research engine now rejects training, final evaluation and weight loading unless a detached Ed25519 approval matches the exact raw input hash and prepared-manifest hash, and the reviewer key is present in an externally managed trust keyring.
- No approved-corpus training run or trained Nano53 checkpoint exists.
- No private Nano53 inference service is deployed or configured.

Until those prerequisites exist, a Nano53 request returns HTTP 503 before ChatOTL consumes a message credit. It does not silently route to DeepSeek. The UI remains selectable so the preview workflow and warning can be tested without misrepresenting output from another model as Nano53.

## Private inference service contract

When there is a trained Nano53 checkpoint, the service can be connected with these server-only environment variables:

- `OTL_NANO53_API_BASE_URL`: HTTPS base URL for an OpenAI-compatible service. The application appends `/v1/chat/completions`.
- `OTL_NANO53_API_KEY`: bearer credential for that service.

The service must:
- Load the exact trained Nano53 checkpoint and verify its adjacent run manifest and artifact hashes.
- Refuse startup when the checkpoint or manifest is missing, corrupt, mismatched, or not the intended Nano53 family.
- Keep model artifacts private and never expose the weights path to the browser.
- Implement authenticated, OpenAI-compatible `/v1/chat/completions`, including server-sent event streaming and non-streaming replies.
- Enforce request-size, generation-length, timeout, cancellation and concurrency limits.
- Never write customer prompts or completions to training data.
- Return a non-success response if it cannot load or safely execute the expected checkpoint.

Only HTTPS endpoints are accepted in production. Local HTTP is allowed only for a local development host.

## Signed corpus-approval gate

Nano53 no longer treats per-record reviewer fields or a successful CI run as independent approval. A separate reviewer must inspect the exact raw corpus, source editions, jurisdictional rights, evidence and leakage/split assessment, then sign the prepared-manifest hash with an Ed25519 private key. The corresponding public key must be authenticated out of band and provisioned in a trusted reviewer keyring outside the Git checkout. The private key remains with the reviewer; it is never supplied to the training process. The offline signing utility is documented in [NANO53_ENGINE.md](../research/otl-ai/NANO53_ENGINE.md). No real reviewer keyring or signed approval has been supplied to this project, and no corpus has been admitted.

## Release gates before enabling a real endpoint

1. Obtain a genuine, independent, signed approval for the exact corpus, source editions, territorial rights and held-out split manifest. The key must already be in the separately provisioned trusted keyring.
2. Train Nano53 in an isolated, reproducible, zero-additional-spend run. Keep validation separate and final-test untouched.
3. Independently evaluate a frozen candidate against pre-registered conversational, instruction-following, safety, refusal, robustness, calibration, termination and performance thresholds.
4. Produce and verify the final model card, run manifest, checkpoint hashes, data statement and inference-service security review.
5. Configure the private endpoint only after the candidate is approved for the intended preview scope. Keep DeepSeek as the default and retain immediate rollback.

The signed approval mechanism authenticates the reviewer key and binds the decision to the exact data manifest. It does not independently establish legal rights or reviewer identity: the trust key and reviewer identity must be authenticated and provisioned out of band.

The selector is a product integration milestone, not a claim that the model is trained or released.
