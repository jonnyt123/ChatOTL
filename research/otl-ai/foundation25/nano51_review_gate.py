#!/usr/bin/env python3
"""Fail-closed preflight for independent OTL Nano v1.0 qualification.

This tool never trains, scores model outputs, changes checkpoints, or promotes a model.
It checks immutable artifacts and requires a hash-bound human review record before
reporting that the frozen candidate is ready for a separate scoring step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

EXPECTED_CANDIDATE_COMMIT = "0b62589cd92bd558bdcf8e5466943f7248a9d5a1"
EXPECTED_CANDIDATE_STEP = 492640
EXPECTED_CANDIDATE_PATH = "foundation47/wide-output"
EXPECTED_COUNTS = {"passages": 512, "narrative_triplets": 256, "generation_prompts": 100}
HASH_RE = re.compile(r"^[0-9a-f]{64}$")


class ArtifactError(ValueError):
    """An immutable input is missing, malformed, or fails integrity checks."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ArtifactError(f"Missing JSON artifact: {path}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Invalid JSON artifact: {path}: {exc}") from exc


def verify_sums(root: Path, required: set[str]) -> dict[str, str]:
    sums = root / "SHA256SUMS"
    if not sums.is_file():
        raise ArtifactError(f"Missing checksum manifest: {sums}")
    verified: dict[str, str] = {}
    for line_number, line in enumerate(sums.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9a-f]{64})  ([^/\\]+)", line)
        if not match:
            raise ArtifactError(f"Malformed SHA256SUMS line {line_number} in {sums}")
        expected, name = match.groups()
        if name in verified:
            raise ArtifactError(f"Duplicate checksum entry: {name}")
        target = root / name
        if not target.is_file() or sha256(target) != expected:
            raise ArtifactError(f"Checksum mismatch or missing file: {target}")
        verified[name] = expected
    missing = required - verified.keys()
    if missing:
        raise ArtifactError(f"Checksum manifest omits required files: {sorted(missing)}")
    return verified


def _nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _https_list(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(
        isinstance(item, str) and item.startswith("https://") for item in value
    )


def validate_review(review: dict[str, Any], expected_hashes: dict[str, str], source_ids: set[int]) -> list[str]:
    blockers: list[str] = []
    reviewer = review.get("reviewer", {})
    if not all(_nonempty_string(reviewer.get(key)) for key in ("full_name", "affiliation", "public_profile_url")):
        blockers.append("reviewer_identity_incomplete")
    if reviewer.get("independent_from_development") is not True:
        blockers.append("reviewer_independence_not_attested")
    if reviewer.get("conflicts_disclosed") is not True:
        blockers.append("reviewer_conflicts_not_disclosed")
    if reviewer.get("identity_verified_by_owner") is not True:
        blockers.append("reviewer_identity_not_owner_verified")
    if not _https_list([reviewer.get("public_profile_url")]):
        blockers.append("reviewer_profile_not_verifiable_url")

    signed_at = review.get("signed_at_utc")
    try:
        parsed = datetime.fromisoformat(str(signed_at).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError("timezone required")
    except (TypeError, ValueError):
        blockers.append("review_timestamp_invalid")

    supplied_hashes = review.get("reviewed_artifact_hashes", {})
    for name, expected in expected_hashes.items():
        if supplied_hashes.get(name) != expected:
            blockers.append(f"review_hash_mismatch:{name}")

    rights = review.get("rights_review", {})
    if rights.get("historical_and_territorial_clearance_complete") is not True:
        blockers.append("historical_or_territorial_rights_not_cleared")
    source_reviews = rights.get("sources", [])
    by_id = {item.get("id"): item for item in source_reviews if isinstance(item, dict)}
    if set(by_id) != source_ids:
        blockers.append("rights_review_source_inventory_mismatch")
    for source_id in sorted(source_ids):
        item = by_id.get(source_id, {})
        if item.get("decision") != "cleared_for_evaluation":
            blockers.append(f"source_not_cleared:{source_id}")
        if not isinstance(item.get("jurisdictions_reviewed"), list) or not item["jurisdictions_reviewed"]:
            blockers.append(f"source_jurisdictions_missing:{source_id}")
        if not _https_list(item.get("evidence_urls")) or not _nonempty_string(item.get("basis")):
            blockers.append(f"source_evidence_incomplete:{source_id}")

    leakage = review.get("leakage_review", {})
    for key in ("training_overlap_checked", "all_prior_evaluation_overlap_checked", "quarantine_checked", "customer_data_absent"):
        if leakage.get(key) is not True:
            blockers.append(f"leakage_review_missing:{key}")

    panel = review.get("panel_review", {})
    for key in ("passage_panel_approved", "narrative_panel_approved", "generation_prompts_approved", "input_review_complete"):
        if panel.get(key) is not True:
            blockers.append(f"input_review_missing:{key}")

    if review.get("schema_version") != 1:
        blockers.append("review_schema_version_unsupported")
    return blockers


def inspect(
    panel_dir: Path,
    inputs_dir: Path,
    frozen_path: Path,
    disposition_path: Path,
    tokenizer_path: Path,
    checkpoint_dir: Path,
    review_path: Path | None = None,
) -> dict[str, Any]:
    panel_sums = verify_sums(panel_dir, {"candidate-panel.jsonl", "manifest.json"})
    input_required = {"manifest.json", "supplemental-screen.json", "supplemental-rejected.txt", "narrative-candidates.json", "generation-candidates.json"}
    input_sums = verify_sums(inputs_dir, input_required)

    frozen = read_json(frozen_path)
    disposition = read_json(disposition_path)
    panel_manifest = read_json(panel_dir / "manifest.json")
    input_manifest = read_json(inputs_dir / "manifest.json")
    supplemental = read_json(inputs_dir / "supplemental-screen.json")

    candidate = frozen.get("candidate", {})
    checks = {
        "frozen_candidate_commit": candidate.get("commit") == EXPECTED_CANDIDATE_COMMIT,
        "frozen_candidate_step": candidate.get("step") == EXPECTED_CANDIDATE_STEP,
        "frozen_candidate_path": candidate.get("path") == EXPECTED_CANDIDATE_PATH,
        "v1_disposition_is_archived": disposition.get("disposition") == "archived_experimental_snapshot",
        "v1_release_not_already_qualified": disposition.get("qualified_v1_release") is False,
        "v1_training_budget_closed": disposition.get("training", {}).get("stopped") is True and disposition.get("training", {}).get("further_v1_updates_authorized") == 0,
    }
    failed_checks = [key for key, passed in checks.items() if not passed]
    if failed_checks:
        raise ArtifactError(f"Frozen v1 anchor mismatch: {failed_checks}")

    checkpoint_files = {
        "model-fp32.safetensors": candidate.get("fp32_sha256"),
        "model-int8.safetensors": candidate.get("int8_sha256"),
        "model-step492640.pt": candidate.get("checkpoint_sha256"),
    }
    for name, expected in checkpoint_files.items():
        target = checkpoint_dir / name
        if not HASH_RE.fullmatch(str(expected)) or not target.is_file() or sha256(target) != expected:
            raise ArtifactError(f"Frozen checkpoint integrity failed: {target}")

    tokenizer_hash = sha256(tokenizer_path)
    if tokenizer_hash != input_manifest.get("tokenizer_sha256"):
        raise ArtifactError("Tokenizer hash differs from Nano50 input-preparation manifest")
    if input_manifest.get("panel_sha256") != panel_sums["candidate-panel.jsonl"]:
        raise ArtifactError("Input-preparation manifest is not bound to the retained candidate panel")
    if supplemental.get("candidate_panel_sha256") != panel_sums["candidate-panel.jsonl"]:
        raise ArtifactError("Supplemental screen is not bound to the retained candidate panel")

    try:
        rows = [json.loads(line) for line in (panel_dir / "candidate-panel.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Malformed candidate panel JSONL: {exc}") from exc
    if len(rows) != EXPECTED_COUNTS["passages"]:
        raise ArtifactError(f"Expected 512 passages, found {len(rows)}")
    ids = [row.get("id") for row in rows]
    if any(type(value) is not int for value in ids) or len(set(ids)) != len(ids):
        raise ArtifactError("Passage IDs must be unique integers")
    source_by_passage: dict[int, int] = {}
    normalized_hashes: set[str] = set()
    for row in rows:
        if not _nonempty_string(row.get("text")):
            raise ArtifactError(f"Passage {row.get('id')} has no text")
        if sha256_bytes(row["text"].encode("utf-8")) != row.get("text_sha256"):
            raise ArtifactError(f"Text hash mismatch for passage {row.get('id')}")
        normalized_hash = row.get("normalized_sha256")
        if not HASH_RE.fullmatch(str(normalized_hash)) or normalized_hash in normalized_hashes:
            raise ArtifactError(f"Invalid or duplicate normalized hash for passage {row.get('id')}")
        normalized_hashes.add(normalized_hash)
        source_by_passage[row["id"]] = row.get("source_book")

    sources = panel_manifest.get("sources", [])
    source_ids = {item.get("id") for item in sources if isinstance(item, dict)}
    if len(sources) != 10 or len(source_ids) != 10 or None in source_ids:
        raise ArtifactError("Expected ten uniquely identified source-edition records")
    if set(source_by_passage.values()) != source_ids:
        raise ArtifactError("Candidate passage source inventory differs from source manifest")
    if panel_manifest.get("selected_passages") != EXPECTED_COUNTS["passages"]:
        raise ArtifactError("Panel manifest selected-passage count does not equal 512")
    if sum(panel_manifest.get("selected_per_book", {}).values()) != EXPECTED_COUNTS["passages"]:
        raise ArtifactError("Per-source passage counts do not reconcile to 512")
    for source in sources:
        source_id = source["id"]
        raw_name, meta_name = f"pg{source_id}.txt", f"pg{source_id}-metadata.html"
        if panel_sums.get(raw_name) != source.get("source_sha256") or panel_sums.get(meta_name) != source.get("metadata_sha256"):
            raise ArtifactError(f"Source file hashes disagree for edition {source_id}")

    if panel_manifest.get("training_admission") != 0 or panel_manifest.get("final_evaluation_admission") != 0:
        raise ArtifactError("Candidate passages were admitted to training or final evaluation")
    if (input_manifest.get("passages") != EXPECTED_COUNTS["passages"]
            or input_manifest.get("narrative_triplets") != EXPECTED_COUNTS["narrative_triplets"]
            or input_manifest.get("generation_prompts") != EXPECTED_COUNTS["generation_prompts"]):
        raise ArtifactError("Input-preparation counts do not match the frozen protocol")
    if (input_manifest.get("final_evaluation_admission") != 0 or input_manifest.get("actual_updates") != 0
            or input_manifest.get("scores_computed") is not False or input_manifest.get("human_review_required") is not True
            or input_manifest.get("promotion") != "blocked"):
        raise ArtifactError("Input preparation unexpectedly scored, trained, or marked inputs approved")
    if panel_manifest.get("historical_clearance_complete") is not False:
        raise ArtifactError("Panel manifest must preserve the outstanding historical-clearance state")
    if supplemental.get("historical_clearance_complete") is not False or supplemental.get("independent_review") != "pending":
        raise ArtifactError("Supplemental screen must remain explicitly unapproved")
    if (inputs_dir / "supplemental-rejected.txt").read_text(encoding="utf-8").strip():
        raise ArtifactError("Supplemental overlap screen reported rejected passages; regenerate inputs before review")
    if supplemental.get("rejected_ids") != [] or supplemental.get("surviving_passages") != EXPECTED_COUNTS["passages"]:
        raise ArtifactError("Supplemental overlap result does not reconcile to the full passage panel")

    narrative = read_json(inputs_dir / "narrative-candidates.json")
    if not isinstance(narrative, list) or len(narrative) != EXPECTED_COUNTS["narrative_triplets"]:
        raise ArtifactError("Expected exactly 256 narrative triplets")
    narrative_ids: set[int] = set()
    vocab = int(frozen.get("config", {}).get("vocab", 0))
    for item in narrative:
        if type(item.get("id")) is not int or item["id"] in narrative_ids:
            raise ArtifactError("Narrative triplet IDs must be unique integers")
        narrative_ids.add(item["id"])
        if item["id"] not in source_by_passage or item.get("source_book") != source_by_passage[item["id"]]:
            raise ArtifactError("Narrative triplet does not match its source passage")
        if type(item.get("donor_id")) is not int or item["donor_id"] not in source_by_passage:
            raise ArtifactError("Narrative donor ID is not in the approved candidate panel")
        if item.get("donor_book") != source_by_passage[item["donor_id"]] or item.get("source_book") == item.get("donor_book"):
            raise ArtifactError("Narrative triplet donor must come from a different source edition")
        if item.get("target_start") != 72:
            raise ArtifactError("Narrative target boundary differs from the frozen review protocol")
        arrays = [item.get(key) for key in ("ordered", "shuffled", "unrelated")]
        if any(not isinstance(values, list) or len(values) != 96 for values in arrays):
            raise ArtifactError("Narrative arrays must each contain 96 tokens")
        if any(type(token) is not int or not 0 <= token < vocab for values in arrays for token in values):
            raise ArtifactError("Narrative arrays contain out-of-vocabulary token IDs")
        ordered, shuffled, unrelated = arrays
        if not (ordered[72:] == shuffled[72:] == unrelated[72:]):
            raise ArtifactError("Narrative triplets must retain the identical target suffix")
        if ordered[:72] == shuffled[:72] or ordered[:72] == unrelated[:72]:
            raise ArtifactError("Narrative triplet prefixes are not meaningfully distinct")

    generations = read_json(inputs_dir / "generation-candidates.json")
    if not isinstance(generations, list) or len(generations) != EXPECTED_COUNTS["generation_prompts"]:
        raise ArtifactError("Expected exactly 100 generation prompts")
    prompt_ids = [item.get("id") for item in generations]
    prompts = [item.get("prompt") for item in generations]
    if len(set(prompt_ids)) != len(prompt_ids) or len(set(prompts)) != len(prompts):
        raise ArtifactError("Generation prompt IDs and text must be unique")
    if any(not _nonempty_string(prompt) for prompt in prompts) or any(item.get("requires_ending") is not True for item in generations):
        raise ArtifactError("Generation prompts must be nonempty and have an ending requirement")

    expected_review_hashes = {
        "frozen_manifest_sha256": sha256(frozen_path),
        "disposition_sha256": sha256(disposition_path),
        "tokenizer_sha256": tokenizer_hash,
        "fp32_weights_sha256": checkpoint_files["model-fp32.safetensors"],
        "int8_weights_sha256": checkpoint_files["model-int8.safetensors"],
        "optimizer_state_sha256": checkpoint_files["model-step492640.pt"],
        "panel_manifest_sha256": panel_sums["manifest.json"],
        "candidate_panel_sha256": panel_sums["candidate-panel.jsonl"],
        "input_manifest_sha256": input_sums["manifest.json"],
        "supplemental_screen_sha256": input_sums["supplemental-screen.json"],
        "narrative_candidates_sha256": input_sums["narrative-candidates.json"],
        "generation_candidates_sha256": input_sums["generation-candidates.json"],
    }

    blockers: list[str] = []
    if review_path is None or not review_path.is_file():
        blockers.append("independent_review_record_missing")
    else:
        review = read_json(review_path)
        if not isinstance(review, dict):
            raise ArtifactError("Independent review record must be a JSON object")
        blockers.extend(validate_review(review, expected_review_hashes, {int(value) for value in source_ids}))

    return {
        "schema_version": 1,
        "model": "OTL Nano v1.0 frozen candidate",
        "candidate": {"commit": candidate["commit"], "step": candidate["step"], "path": candidate["path"]},
        "status": "READY_FOR_SEPARATE_SCORING" if not blockers else "BLOCKED_PENDING_INDEPENDENT_REVIEW",
        "immutable_artifacts_verified": True,
        "prepared_panel_counts": EXPECTED_COUNTS,
        "source_editions": len(sources),
        "independent_works": len(sources),
        "review_blockers": sorted(set(blockers)),
        "scoring_performed": False,
        "training_updates": 0,
        "checkpoint_modified": False,
        "qualified_v1_release": False,
        "public_weight_distribution_approved": False,
        "production_approved": False,
        "notes": [
            "A ready preflight only permits a distinct, separately reviewed scoring step; it is not a qualification pass.",
            "Human identity, independence, rights evidence and conflict attestations still require owner-side verification.",
            "No training, model scoring, final-test tuning, release or production routing occurs in this workflow.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-dir", type=Path, required=True)
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--disposition", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = inspect(args.panel_dir, args.inputs_dir, args.frozen, args.disposition, args.tokenizer, args.checkpoint_dir, args.review)
    except (ArtifactError, OSError, KeyError, TypeError, ValueError) as exc:
        result = {
            "schema_version": 1,
            "model": "OTL Nano v1.0 frozen candidate",
            "status": "INVALID_ARTIFACTS",
            "error": str(exc),
            "scoring_performed": False,
            "training_updates": 0,
            "checkpoint_modified": False,
            "qualified_v1_release": False,
            "production_approved": False,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2), flush=True)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
