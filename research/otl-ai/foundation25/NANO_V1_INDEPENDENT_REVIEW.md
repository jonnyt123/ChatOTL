# OTL Nano v1.0 — independent input qualification

## Purpose and boundary

This is a preflight gate for the exact frozen Nano v1 candidate in `NANO_V1_FROZEN.json` (step 492640). It is not a training phase, model score, qualification pass, release, or production approval. The v1 training budget is closed. Do not change the checkpoint, tokenizer, decoding, prompts, or frozen test design to make this gate pass.

The validator checks the retained Project Gutenberg panel, its 512 passage records, the 256 narrative triplets, the 100 generation prompts, the supplemental overlap-screen result, tokenizer identity, and the exact FP32/INT8/checkpoint hashes. It requires an independent review record bound to those exact bytes before reporting `READY_FOR_SEPARATE_SCORING`.

The 512 passages are drawn from ten source editions, not 512 independent works. Project Gutenberg edition metadata in the current panel asserts public-domain status in the USA, while the retained manifest explicitly says other-territory and historical clearance are pending. The automated screen is not legal clearance and does not independently verify the correctness of any reviewer statement.

## What the reviewer must establish

1. **Reviewer independence:** verifiable identity and affiliation, independence from model development, conflict disclosure, and owner-side identity verification.
2. **Rights and historical review:** edition-specific rights evidence for every one of the ten books, all relevant territories and historical concerns resolved for the proposed evaluation use. Record evidence URLs, the jurisdictions examined, and a concise rationale for each source.
3. **Leakage:** check the frozen candidate's admitted training data, all prior evaluation and rehearsal material, the quarantine inventory, and confirm that no customer data is present. The review must be based on retained manifests and source bytes, not solely the generated summary.
4. **Input suitability:** approve the 512 passage panel and its known source dependence, the ordered/shuffled/unrelated construction, and all 100 completion prompts. Resolve duplicates or unsuitable prompts before scoring, then regenerate and re-hash the panel if edits are needed. Never edit after seeing model outputs.

The post-generation blind human rating of all 300 completions is a **separate later gate**. This preflight does not create, infer, or fabricate human ratings.

## Review record

After completing the review, create `research/otl-ai/foundation25/nano51-independent-review.json` using the shape below. Replace every placeholder with evidence. The exact key names and types are checked by `nano51_review_gate.py`.

```json
{
  "schema_version": 1,
  "signed_at_utc": "2026-12-22T00:00:00Z",
  "reviewer": {
    "full_name": "REPLACE",
    "affiliation": "REPLACE",
    "public_profile_url": "https://REPLACE",
    "independent_from_development": true,
    "conflicts_disclosed": true,
    "identity_verified_by_owner": true
  },
  "reviewed_artifact_hashes": {
    "frozen_manifest_sha256": "REPLACE",
    "disposition_sha256": "REPLACE",
    "tokenizer_sha256": "REPLACE",
    "fp32_weights_sha256": "REPLACE",
    "int8_weights_sha256": "REPLACE",
    "optimizer_state_sha256": "REPLACE",
    "panel_manifest_sha256": "REPLACE",
    "candidate_panel_sha256": "REPLACE",
    "input_manifest_sha256": "REPLACE",
    "supplemental_screen_sha256": "REPLACE",
    "narrative_candidates_sha256": "REPLACE",
    "generation_candidates_sha256": "REPLACE"
  },
  "rights_review": {
    "historical_and_territorial_clearance_complete": true,
    "sources": [
      {
        "id": 1825,
        "decision": "cleared_for_evaluation",
        "jurisdictions_reviewed": ["CA", "US"],
        "evidence_urls": ["https://REPLACE"],
        "basis": "REPLACE with an edition-specific rationale"
      }
    ]
  },
  "leakage_review": {
    "training_overlap_checked": true,
    "all_prior_evaluation_overlap_checked": true,
    "quarantine_checked": true,
    "customer_data_absent": true
  },
  "panel_review": {
    "passage_panel_approved": true,
    "narrative_panel_approved": true,
    "generation_prompts_approved": true,
    "input_review_complete": true
  }
}
```

`rights_review.sources` must contain exactly one entry for each source ID in the retained panel manifest. The placeholder shows one row only; do not omit the other nine. The `reviewed_artifact_hashes` object must contain all twelve hashes. The workflow reports blockers if any value is missing or differs from the bytes reviewed.

`identity_verified_by_owner` is an explicit human attestation. The script can verify that a URL is present and that the checkbox is true; it cannot authenticate a person, establish independence, decide copyright, or assess legal evidence. Those decisions remain human responsibilities. Do not commit private contact details or confidential correspondence.

## Execution and interpretation

The `nano51-review-gate` workflow runs the validator and its tests against pinned branch artifacts. With no review record, expected status is `BLOCKED_PENDING_INDEPENDENT_REVIEW`; this is a valid safe result, not a CI failure. Corrupt or mismatched artifacts produce `INVALID_ARTIFACTS` and fail the workflow.

Only a complete hash-bound input review can return `READY_FOR_SEPARATE_SCORING`. That status authorizes no training, score calculation, final human rating, publication, model promotion, public weight distribution, or production routing. A separate workflow and review are still required for the frozen final protocol and the blind generation ratings. The final disposition remains blocked until every charter gate and rights requirement is independently passed.
