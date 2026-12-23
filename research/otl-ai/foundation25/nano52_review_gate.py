#!/usr/bin/env python3
"""Fail-closed integrity and independent-review gate for OTL Nano52.

This gate never trains, scores, selects, or promotes a model. It validates the
immutable multi-author panel and requires an independent, hash-bound review
before a separately controlled final-evaluation preparation step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

EXPECTED_PASSAGES = 512
EXPECTED_WORKS = 10
EXPECTED_AUTHORS = 10
HASH_RE = re.compile(r"^[0-9a-f]{64}$")
WORDS_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*")


def normalized_text_hash(value: str) -> str:
    tokens = WORDS_RE.findall(unicodedata.normalize("NFKC", value).lower().replace("’", "'"))
    return hashlib.sha256(" ".join(tokens).encode("utf-8")).hexdigest()


class PanelError(ValueError):
    """A retained panel is missing, malformed, or has invalid provenance."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise PanelError(f"Missing JSON artifact: {path}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PanelError(f"Invalid JSON artifact: {path}: {exc}") from exc


def verify_sums(panel_dir: Path) -> dict[str, str]:
    sums = panel_dir / "SHA256SUMS"
    if not sums.is_file():
        raise PanelError(f"Missing SHA256SUMS: {sums}")
    verified: dict[str, str] = {}
    for line_number, line in enumerate(sums.read_text(encoding="utf-8").splitlines(), 1):
        match = re.fullmatch(r"([0-9a-f]{64})  ([^/\\]+)", line)
        if not match:
            raise PanelError(f"Malformed SHA256SUMS line {line_number}")
        expected, filename = match.groups()
        if filename in verified:
            raise PanelError(f"Duplicate SHA256SUMS entry: {filename}")
        path = panel_dir / filename
        if not path.is_file() or sha256(path) != expected:
            raise PanelError(f"Missing or corrupt retained artifact: {filename}")
        verified[filename] = expected
    required = {"manifest.json", "candidate-panel.jsonl", "rejected.txt", "execution-source.txt"}
    if required - verified.keys():
        raise PanelError(f"SHA256SUMS omits required artifacts: {sorted(required - verified.keys())}")
    return verified


def nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def https_list(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(
        isinstance(item, str) and item.startswith("https://") for item in value
    )


def validate_review(review: dict[str, Any], expected_hashes: dict[str, str], source_ids: set[int]) -> list[str]:
    blockers: list[str] = []
    reviewer = review.get("reviewer", {})
    if not all(nonempty(reviewer.get(key)) for key in ("full_name", "affiliation", "public_profile_url")):
        blockers.append("reviewer_identity_incomplete")
    if not https_list([reviewer.get("public_profile_url")]):
        blockers.append("reviewer_profile_url_invalid")
    for key in ("independent_from_development", "conflicts_disclosed", "identity_verified_by_owner"):
        if reviewer.get(key) is not True:
            blockers.append(f"reviewer_attestation_missing:{key}")

    try:
        signed = datetime.fromisoformat(str(review.get("signed_at_utc", "")).replace("Z", "+00:00"))
        if signed.tzinfo is None:
            raise ValueError("timezone required")
    except (TypeError, ValueError):
        blockers.append("review_timestamp_invalid")

    hashes = review.get("reviewed_artifact_hashes", {})
    for filename, expected in expected_hashes.items():
        if hashes.get(filename) != expected:
            blockers.append(f"review_hash_mismatch:{filename}")

    rights = review.get("rights_review", {})
    if rights.get("complete") is not True:
        blockers.append("rights_review_incomplete")
    source_reviews = rights.get("sources", [])
    by_id = {row.get("id"): row for row in source_reviews if isinstance(row, dict)}
    if set(by_id) != source_ids:
        blockers.append("rights_review_source_inventory_mismatch")
    for source_id in sorted(source_ids):
        row = by_id.get(source_id, {})
        if row.get("decision") != "cleared_for_evaluation":
            blockers.append(f"source_not_cleared:{source_id}")
        jurisdictions = set(row.get("jurisdictions_reviewed", [])) if isinstance(row.get("jurisdictions_reviewed"), list) else set()
        if not {"CA", "US"}.issubset(jurisdictions):
            blockers.append(f"source_jurisdictions_incomplete:{source_id}")
        if not https_list(row.get("evidence_urls")) or not nonempty(row.get("basis")):
            blockers.append(f"source_rights_evidence_incomplete:{source_id}")
        if row.get("edition_specific_material_reviewed") is not True:
            blockers.append(f"source_edition_review_missing:{source_id}")

    leakage = review.get("leakage_review", {})
    for key in (
        "tinystories_train_checked",
        "tinystories_validation_checked",
        "prior_quarantine_checked",
        "prior_nano50_panel_and_prompts_checked",
        "prior_model_evaluation_checked",
        "prior_rehearsal_prompts_and_outputs_checked",
        "customer_data_absent",
    ):
        if leakage.get(key) is not True:
            blockers.append(f"leakage_review_missing:{key}")

    panel_review = review.get("panel_review", {})
    for key in ("all_ten_sources_reviewed", "passage_quality_approved", "source_balance_approved", "overlap_report_approved"):
        if panel_review.get(key) is not True:
            blockers.append(f"panel_review_missing:{key}")

    if review.get("schema_version") != 1:
        blockers.append("review_schema_version_unsupported")
    return blockers


def inspect(panel_dir: Path, review_path: Path | None = None) -> dict[str, Any]:
    hashes = verify_sums(panel_dir)
    manifest = read_json(panel_dir / "manifest.json")
    if manifest.get("selected_passages") != EXPECTED_PASSAGES:
        raise PanelError("Manifest does not state exactly 512 selected passages")
    if manifest.get("independent_source_works") != EXPECTED_WORKS:
        raise PanelError("Manifest does not state ten independent source works")
    if manifest.get("independent_authors") != EXPECTED_AUTHORS:
        raise PanelError("Manifest does not state ten independent authors")
    for key, expected in (
        ("training_admission", 0),
        ("final_evaluation_admission", 0),
        ("scores_computed", False),
        ("actual_updates", 0),
        ("historical_clearance_complete", False),
        ("independent_review", "pending"),
        ("promotion", "blocked"),
    ):
        if manifest.get(key) != expected:
            raise PanelError(f"Unsafe or unexpected manifest state: {key}={manifest.get(key)!r}")

    sources = manifest.get("sources")
    if not isinstance(sources, list) or len(sources) != EXPECTED_WORKS:
        raise PanelError("Expected ten source inventory rows")
    source_ids = {source.get("id") for source in sources if isinstance(source, dict)}
    authors = {source.get("author", "").casefold() for source in sources if isinstance(source, dict)}
    if len(source_ids) != EXPECTED_WORKS or None in source_ids or len(authors) != EXPECTED_AUTHORS:
        raise PanelError("Source IDs and authors must each be unique across all ten works")

    for source in sources:
        source_id = source["id"]
        raw_name = f"pg{source_id}.txt"
        metadata_name = f"pg{source_id}-metadata.html"
        if hashes.get(raw_name) != source.get("source_sha256"):
            raise PanelError(f"Source text checksum differs from manifest: {source_id}")
        if hashes.get(metadata_name) != source.get("metadata_sha256"):
            raise PanelError(f"Source metadata checksum differs from manifest: {source_id}")
        if not nonempty(source.get("title")) or not nonempty(source.get("author")):
            raise PanelError(f"Source title/author missing: {source_id}")
        if type(source.get("original_publication_year")) is not int or source["original_publication_year"] > 1930:
            raise PanelError(f"Candidate source fails the pre-1931 publication screen: {source_id}")
        if type(source.get("author_death_year")) is not int or source["author_death_year"] > 1955:
            raise PanelError(f"Candidate source fails the pre-1956 author-death screen: {source_id}")
        if not nonempty(source.get("edition_url")) or not nonempty(source.get("metadata_url")):
            raise PanelError(f"Source URL missing: {source_id}")

    panel_path = panel_dir / "candidate-panel.jsonl"
    try:
        rows = [
            json.loads(line)
            for line in panel_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PanelError(f"Malformed candidate panel JSONL: {exc}") from exc
    if len(rows) != EXPECTED_PASSAGES:
        raise PanelError(f"Expected 512 passages, found {len(rows)}")

    id_to_source = {source["id"]: source for source in sources}
    ids: set[int] = set()
    normalized_hashes: set[str] = set()
    counts = {source_id: 0 for source_id in source_ids}
    for row in rows:
        row_id = row.get("id")
        source_id = row.get("source_book")
        if type(row_id) is not int or row_id in ids:
            raise PanelError("Passage IDs must be unique integers")
        ids.add(row_id)
        source = id_to_source.get(source_id)
        if source is None or row.get("source_author") != source.get("author"):
            raise PanelError(f"Passage source/author mismatch for passage {row_id}")
        text = row.get("text")
        if not nonempty(text):
            raise PanelError(f"Passage text is empty: {row_id}")
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != row.get("text_sha256"):
            raise PanelError(f"Passage text hash mismatch: {row_id}")
        word_count = len(WORDS_RE.findall(unicodedata.normalize("NFKC", text).lower().replace("’", "'")))
        if not 65 <= word_count <= 240:
            raise PanelError(f"Passage word count outside 65-240 range: {row_id}")
        if normalized_text_hash(text) != row.get("normalized_sha256"):
            raise PanelError(f"Passage normalized-text hash mismatch: {row_id}")
        normalized = row.get("normalized_sha256")
        if not isinstance(normalized, str) or not HASH_RE.fullmatch(normalized) or normalized in normalized_hashes:
            raise PanelError(f"Passage normalized hash missing or duplicated: {row_id}")
        normalized_hashes.add(normalized)
        counts[source_id] += 1

    if min(counts.values()) < 51 or max(counts.values()) > 52:
        raise PanelError(f"Source balance outside 51/52 target: {counts}")
    rejected_text = (panel_dir / "rejected.txt").read_text(encoding="utf-8").strip()
    rejected_count = len(rejected_text.splitlines()) if rejected_text else 0
    if manifest.get("selected_per_book") != {str(k): v for k, v in counts.items()}:
        raise PanelError("Per-source counts in manifest differ from panel rows")
    if manifest.get("selected_passages") != len(rows):
        raise PanelError("Manifest selected-passage total differs from panel rows")
    if manifest.get("rejected_passages") != rejected_count:
        raise PanelError("Manifest rejected-passage count differs from rejected.txt")
    if manifest.get("total_comparison_records", 0) <= 0:
        raise PanelError("Missing nonzero duplicate-screen comparison count")
    comparisons = manifest.get("comparison_counts", {})
    if comparisons.get("nano50_candidate_passages") != 512 or comparisons.get("nano50_generation_prompts") != 100:
        raise PanelError("Nano50 prior panel and generation prompts are not fully included in comparison corpus")

    review_hashes = {
        name: value
        for name, value in hashes.items()
        if name != "SHA256SUMS"
    }
    review_hashes["SHA256SUMS"] = sha256(panel_dir / "SHA256SUMS")
    blockers = ["independent_review_record_missing"]
    if review_path is not None and review_path.is_file():
        review = read_json(review_path)
        if not isinstance(review, dict):
            raise PanelError("Independent review record must be a JSON object")
        blockers = validate_review(review, review_hashes, {int(value) for value in source_ids})

    review_template = {
        "schema_version": 1,
        "signed_at_utc": "REPLACE_WITH_REVIEW_TIMESTAMP",
        "reviewer": {
            "full_name": "REPLACE",
            "affiliation": "REPLACE",
            "public_profile_url": "https://REPLACE",
            "independent_from_development": False,
            "conflicts_disclosed": False,
            "identity_verified_by_owner": False,
        },
        "reviewed_artifact_hashes": review_hashes,
        "rights_review": {
            "complete": False,
            "sources": [
                {
                    "id": source["id"],
                    "decision": "pending",
                    "jurisdictions_reviewed": [],
                    "evidence_urls": [],
                    "basis": "",
                    "edition_specific_material_reviewed": False,
                }
                for source in sources
            ],
        },
        "leakage_review": {
            "tinystories_train_checked": False,
            "tinystories_validation_checked": False,
            "prior_quarantine_checked": False,
            "prior_nano50_panel_and_prompts_checked": False,
            "prior_model_evaluation_checked": False,
            "prior_rehearsal_prompts_and_outputs_checked": False,
            "customer_data_absent": False,
        },
        "panel_review": {
            "all_ten_sources_reviewed": False,
            "passage_quality_approved": False,
            "source_balance_approved": False,
            "overlap_report_approved": False,
        },
    }

    return {
        "schema_version": 1,
        "model": "OTL Nano v1.0 frozen candidate / Nano52 evaluation panel",
        "status": "READY_FOR_SEPARATE_EVALUATION_DESIGN" if not blockers else "BLOCKED_PENDING_INDEPENDENT_REVIEW",
        "immutable_artifacts_verified": True,
        "passages": len(rows),
        "source_works": len(source_ids),
        "independent_authors": len(authors),
        "selected_per_source": {str(k): v for k, v in sorted(counts.items())},
        "rejected_candidate_passages": rejected_count,
        "comparison_records": manifest["total_comparison_records"],
        "review_blockers": sorted(set(blockers)),
        "review_record_template": review_template,
        "training_admission": 0,
        "final_evaluation_admission": 0,
        "scoring_performed": False,
        "checkpoint_modified": False,
        "qualified_v1_release": False,
        "production_approved": False,
        "notes": [
            "A ready input review permits only a separate blind-evaluation design step, not model scoring or training.",
            "The source metadata currently makes only U.S. public-domain claims; human edition-specific Canadian and territorial clearance is mandatory.",
            "Reviewer identity, independence, rights decisions, and conflict attestations cannot be established by code.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-dir", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--template-out", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = inspect(args.panel_dir, args.review)
    except (PanelError, OSError, KeyError, TypeError, ValueError) as exc:
        result = {
            "schema_version": 1,
            "model": "OTL Nano52 evaluation panel",
            "status": "INVALID_ARTIFACTS",
            "error": str(exc),
            "training_admission": 0,
            "scoring_performed": False,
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
    if args.template_out and "review_record_template" in result:
        args.template_out.parent.mkdir(parents=True, exist_ok=True)
        args.template_out.write_text(json.dumps(result["review_record_template"], indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
