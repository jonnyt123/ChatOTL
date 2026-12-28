# OTL Nano53 experimental preview

## What users see

The ChatOTL chat model selector includes **OTL Nano53 · Experimental**. DeepSeek Chat remains the default for new conversations. Model selection is saved on the conversation, so reopening a conversation preserves its selected model.

When Nano53 is selected, ChatOTL displays a persistent warning:

> OTL Nano53 is still under active development and has not passed release qualification. Responses may be incomplete, incorrect, or nonsensical. Do not rely on them for important decisions.

The preview is opt-in. Existing conversations and users remain on their previously selected model unless they explicitly change it.

## Current availability

The selector and routing boundary are implemented, but Nano53 is **not yet able to answer in the live application**:

- No independently approved external training corpus has been admitted.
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

## Release gates before enabling a real endpoint

1. An independent reviewer approves the exact external corpus, source editions, territorial rights, reviewer independence and overlap/leakage assessment. Bind the approval to the corpus hashes.
2. Train Nano53 in an isolated, reproducible, zero-additional-spend run. Keep validation separate and final-test untouched.
3. Independently evaluate a frozen candidate against pre-registered conversational, instruction-following, safety, refusal, robustness, calibration, termination and performance thresholds.
4. Produce and verify the final model card, run manifest, checkpoint hashes, data statement and inference-service security review.
5. Configure the private endpoint only after the candidate is approved for the intended preview scope. Keep DeepSeek as the default and retain immediate rollback.

The selector is a product integration milestone, not a claim that the model is trained or released.
