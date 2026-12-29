"""OTL Nano text-training engine v1.

A CPU-first, from-scratch byte-level causal language model. Data admission is
fail-closed and source-group splits keep related works/threads in one split.
The final-test file is integrity-checked but never loaded or scored by train().
"""
from __future__ import annotations

import argparse
import base64
import binascii
from datetime import datetime, timedelta, timezone
from functools import wraps
import hashlib
import hmac
import json
import math
import os
import random
import re
import tempfile
import shutil
import unicodedata
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import torch
from torch import nn
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from safetensors.torch import save_file, load_file

PAD, BOS, EOS = 256, 257, 258
VOCAB_SIZE = 259
SCHEMA_VERSION = 2  # Prepared-corpus manifest schema; binds raw input-corpus bytes.
RUN_MANIFEST_SCHEMA_VERSION = 3
CORPUS_APPROVAL_SCHEMA_VERSION = 1
CORPUS_APPROVAL_FILENAME = "independent-approval.json"
TRUSTED_REVIEWER_KEYS_ENV = "OTL_NANO_TRUSTED_REVIEWER_KEYS"
CORPUS_REVIEW_SCOPE = "otl_nano_training_corpus"
EOS_BOUNDARY_METRIC_POLICY = "generation_legal_vocabulary_before_temperature_and_top_k_v1"
EVALUATION_CONTEXT_POLICY = "overlapping_quarter_context_stride_v2"
INITIALIZATION_POLICY = "independent_xavier_transformer_layers_v1"
SPLIT_POLICY = "deterministic seeded SHA-256 source_group ranking; balanced 80/10/10 group counts with minimum 3 groups per split"
REVIEW_PACKET_SCHEMA_VERSION = 1
FINAL_EVALUATION_POLICY = "one_time_frozen_candidate_final_test_v2"
CHECKPOINT_SCHEMA_VERSION = 9
FINAL_EVALUATION_LOCK = ".nano-final-evaluation.lock.json"
FINAL_EVALUATION_ACTIVITY_LOCK = ".nano-prepared-corpus-activity.lock.json"
FINAL_EVALUATION_REPORT = "final-evaluation.json"
ACCEPTED_LICENSES = {
    "CC0-1.0",
    "CC-BY-4.0",
    "MIT",
    "Apache-2.0",
    "CDLA-Sharing-1.0",
    "LicenseRef-Public-Domain-Cleared",
}
WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)
MAX_DOCUMENT_BYTES = 65_536


class DataAdmissionError(ValueError):
    """A corpus record fails provenance, authorization, or split validation."""


class TrainingArtifactError(ValueError):
    """A prepared dataset or checkpoint fails integrity validation."""


def require_path_outside_repository(
    path: Path,
    label: str,
    *,
    must_exist: bool = True,
) -> Path:
    """Resolve a data/key path and reject paths inside this Git checkout."""
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        raise TrainingArtifactError(f"{label} path must be absolute")
    try:
        resolved = candidate.resolve(strict=must_exist)
    except OSError as exc:
        raise TrainingArtifactError(f"{label} path is missing or cannot be resolved") from exc
    repository_root = Path(__file__).resolve().parents[2]
    if resolved.is_relative_to(repository_root):
        raise TrainingArtifactError(f"{label} must be stored outside the repository")
    return resolved


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize signed approval payloads with one deterministic UTF-8 form."""
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise TrainingArtifactError("Corpus approval contains non-canonical JSON values") from exc


def _trusted_reviewer_keyring(path: Path | None = None) -> dict[str, dict[str, Any]]:
    configured = path if path is not None else os.environ.get(TRUSTED_REVIEWER_KEYS_ENV)
    if configured is None or not str(configured).strip():
        raise TrainingArtifactError(
            f"An externally managed reviewer keyring is required ({TRUSTED_REVIEWER_KEYS_ENV})"
        )
    try:
        resolved = require_path_outside_repository(
            Path(configured),
            "Trusted reviewer keyring",
        )
    except TrainingArtifactError as exc:
        raise TrainingArtifactError(
            "Trusted reviewer keyring must resolve outside the repository trust boundary"
        ) from exc
    try:
        raw = resolved.read_text(encoding="utf-8")
        keyring = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TrainingArtifactError("Trusted reviewer keyring is missing or invalid") from exc
    if not isinstance(keyring, dict) or keyring.get("schema_version") != 1:
        raise TrainingArtifactError("Unsupported trusted reviewer keyring schema")
    reviewers = keyring.get("reviewers")
    if not isinstance(reviewers, list) or not reviewers:
        raise TrainingArtifactError("Trusted reviewer keyring contains no approved reviewer keys")

    trusted: dict[str, dict[str, Any]] = {}
    for reviewer in reviewers:
        if not isinstance(reviewer, dict):
            raise TrainingArtifactError("Trusted reviewer keyring contains an invalid entry")
        key_id = reviewer.get("key_id")
        reviewer_id = reviewer.get("reviewer_id")
        encoded = reviewer.get("public_key_base64")
        if (not _nonempty(key_id) or not _nonempty(reviewer_id)
                or not isinstance(encoded, str) or not encoded):
            raise TrainingArtifactError("Trusted reviewer entry is missing its identity or public key")
        if key_id in trusted:
            raise TrainingArtifactError("Trusted reviewer key IDs must be unique")
        if (reviewer.get("status") != "active"
                or reviewer.get("independent") is not True
                or reviewer.get("conflict_of_interest") is not False
                or reviewer.get("scope") != CORPUS_REVIEW_SCOPE):
            raise TrainingArtifactError("Trusted reviewer key is inactive or not authorized for corpus review")
        try:
            public_key = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise TrainingArtifactError("Trusted reviewer public key is not valid base64") from exc
        if len(public_key) != 32:
            raise TrainingArtifactError("Ed25519 reviewer public keys must be exactly 32 bytes")
        trusted[key_id] = {
            "reviewer_id": reviewer_id,
            "public_key": public_key,
        }
    return trusted


def _utc_timestamp(value: Any, field_name: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise TrainingArtifactError(f"Corpus approval is missing {field_name}")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise TrainingArtifactError(f"Corpus approval has an invalid {field_name}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise TrainingArtifactError(f"Corpus approval {field_name} must include a timezone")
    return parsed.astimezone(timezone.utc)


def verify_corpus_approval_document(
    approval: dict[str, Any],
    prepared_manifest_sha256: str,
    input_corpus_sha256: str,
    manifest: dict[str, Any],
    trusted_reviewer_keys_path: Path | None = None,
) -> dict[str, Any]:
    """Verify a detached Ed25519 approval against an out-of-repository trust root."""
    if not isinstance(approval, dict) or approval.get("schema_version") != CORPUS_APPROVAL_SCHEMA_VERSION:
        raise TrainingArtifactError("Missing or unsupported independent corpus approval document")
    payload = approval.get("payload")
    required = {
        "decision", "prepared_manifest_sha256", "input_corpus_sha256",
        "review_id", "reviewer_id", "reviewer_key_id", "independent_review",
        "conflict_of_interest", "documents", "source_groups", "licenses",
        "jurisdictions", "edition_scope", "review_summary", "evidence_urls",
        "issued_at", "expires_at",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise TrainingArtifactError("Corpus approval payload is incomplete or has unsupported fields")
    if payload.get("decision") != "cleared_for_training":
        raise TrainingArtifactError("Independent reviewer has not cleared this corpus for training")
    if payload.get("prepared_manifest_sha256") != prepared_manifest_sha256:
        raise TrainingArtifactError("Independent approval is not bound to this exact prepared-corpus manifest")
    if payload.get("input_corpus_sha256") != input_corpus_sha256:
        raise TrainingArtifactError("Independent approval is not bound to this exact raw input corpus")
    if type(payload.get("independent_review")) is not bool or payload["independent_review"] is not True:
        raise TrainingArtifactError("Independent approval does not attest to an independent review")
    if type(payload.get("conflict_of_interest")) is not bool or payload["conflict_of_interest"] is not False:
        raise TrainingArtifactError("Independent approval does not clear reviewer conflicts of interest")
    for field in ("review_id", "reviewer_id", "reviewer_key_id", "edition_scope", "review_summary"):
        if not _nonempty(payload.get(field)):
            raise TrainingArtifactError(f"Independent approval is missing {field}")
    if len(payload["review_summary"]) > 4000 or len(payload["edition_scope"]) > 2000:
        raise TrainingArtifactError("Independent approval review scope is oversized")
    if type(payload.get("documents")) is not int or payload["documents"] != manifest.get("documents"):
        raise TrainingArtifactError("Independent approval document count differs from the prepared corpus")
    if type(payload.get("source_groups")) is not int or payload["source_groups"] != manifest.get("source_groups"):
        raise TrainingArtifactError("Independent approval source-group count differs from the prepared corpus")
    licenses = payload.get("licenses")
    expected_licenses = sorted(manifest.get("licenses", {}).keys()) if isinstance(manifest.get("licenses"), dict) else []
    if not isinstance(licenses, list) or licenses != expected_licenses:
        raise TrainingArtifactError("Independent approval license inventory differs from the prepared corpus")
    jurisdictions = payload.get("jurisdictions")
    if (not isinstance(jurisdictions, list) or not jurisdictions
            or any(not isinstance(item, str) or not re.fullmatch(r"[A-Z]{2,3}", item) for item in jurisdictions)
            or len(jurisdictions) != len(set(jurisdictions))):
        raise TrainingArtifactError("Independent approval must identify unique territorial jurisdictions")
    required_jurisdictions = manifest.get("jurisdictions")
    if (not isinstance(required_jurisdictions, list) or not required_jurisdictions
            or any(not isinstance(item, str) or not re.fullmatch(r"[A-Z]{2,3}", item)
                   for item in required_jurisdictions)
            or len(required_jurisdictions) != len(set(required_jurisdictions))
            or set(required_jurisdictions) != set(jurisdictions)):
        raise TrainingArtifactError(
            "Independent approval jurisdiction scope must exactly match the prepared corpus"
        )
    evidence_urls = payload.get("evidence_urls")
    if (not isinstance(evidence_urls, list) or not evidence_urls
            or any(not _https_url(value) for value in evidence_urls)
            or len(evidence_urls) != len(set(evidence_urls))):
        raise TrainingArtifactError("Independent approval must include unique HTTPS evidence references")

    issued_at = _utc_timestamp(payload.get("issued_at"), "issued_at")
    expires_at = _utc_timestamp(payload.get("expires_at"), "expires_at")
    now = datetime.now(timezone.utc)
    if issued_at > now + timedelta(minutes=5):
        raise TrainingArtifactError("Independent approval issue time is in the future")
    if expires_at <= now or expires_at <= issued_at:
        raise TrainingArtifactError("Independent corpus approval has expired")
    if expires_at - issued_at > timedelta(days=90):
        raise TrainingArtifactError("Independent corpus approval validity exceeds the 90-day limit")

    trusted = _trusted_reviewer_keyring(trusted_reviewer_keys_path)
    reviewer = trusted.get(payload["reviewer_key_id"])
    if reviewer is None or reviewer["reviewer_id"] != payload["reviewer_id"]:
        raise TrainingArtifactError("Independent approval signer is not in the external trusted reviewer keyring")
    signature_text = approval.get("signature_ed25519")
    if not isinstance(signature_text, str) or not signature_text:
        raise TrainingArtifactError("Independent corpus approval is missing its Ed25519 signature")
    try:
        signature = base64.b64decode(signature_text, validate=True)
        Ed25519PublicKey.from_public_bytes(reviewer["public_key"]).verify(
            signature,
            canonical_json_bytes(payload),
        )
    except (ValueError, base64.binascii.Error, InvalidSignature) as exc:
        raise TrainingArtifactError("Independent corpus approval Ed25519 signature is invalid") from exc
    return payload


def verify_independent_corpus_approval(
    prepared_dir: Path,
    trusted_reviewer_keys_path: Path | None = None,
) -> dict[str, Any]:
    """Require a signed approval for the exact raw corpus and all prepared splits."""
    prepared_dir = require_path_outside_repository(prepared_dir, "Prepared corpus")
    manifest_path = prepared_dir / "manifest.json"
    approval_path = prepared_dir / CORPUS_APPROVAL_FILENAME
    try:
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        approval = json.loads(approval_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TrainingArtifactError("Prepared corpus manifest or independent approval is missing or invalid") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA_VERSION:
        raise TrainingArtifactError("Prepared corpus manifest schema is unsupported")
    # Revalidate all split hashes and document/group inventories before reporting
    # that an approval is valid. The loader parses only train/validation; final
    # test remains hash-checked and unopened.
    load_prepared_dataset(prepared_dir)
    prepared_manifest_sha256 = sha256_bytes(manifest_bytes)
    input_corpus_sha256 = manifest.get("input_corpus_sha256")
    if not isinstance(input_corpus_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", input_corpus_sha256):
        raise TrainingArtifactError("Prepared corpus manifest has no valid raw input-corpus SHA-256")
    payload = verify_corpus_approval_document(
        approval,
        prepared_manifest_sha256,
        input_corpus_sha256,
        manifest,
        trusted_reviewer_keys_path,
    )
    return {
        "document": approval,
        "sha256": sha256_bytes(canonical_json_bytes(approval)),
        "payload": payload,
        "prepared_manifest_sha256": prepared_manifest_sha256,
        "input_corpus_sha256": input_corpus_sha256,
    }


def verify_embedded_run_approval(
    run_manifest: dict[str, Any],
    trusted_reviewer_keys_path: Path | None = None,
) -> dict[str, Any]:
    """Verify the signed corpus approval embedded in an immutable model manifest."""
    approval = run_manifest.get("corpus_approval")
    approval_sha256 = run_manifest.get("corpus_approval_sha256")
    if not isinstance(approval, dict):
        raise TrainingArtifactError("Nano run manifest has no independently signed corpus approval")
    actual_approval_sha256 = sha256_bytes(canonical_json_bytes(approval))
    if approval_sha256 != actual_approval_sha256:
        raise TrainingArtifactError("Embedded corpus approval hash differs from the Nano run manifest")
    prepared_manifest_sha256 = run_manifest.get("prepared_manifest_sha256")
    input_corpus_sha256 = run_manifest.get("input_corpus_sha256")
    if not isinstance(prepared_manifest_sha256, str) or not isinstance(input_corpus_sha256, str):
        raise TrainingArtifactError("Nano run manifest is missing its approved corpus hashes")
    corpus_manifest = {
        "documents": run_manifest.get("corpus_documents"),
        "source_groups": run_manifest.get("corpus_source_groups"),
        "licenses": {
            license_id: 1 for license_id in run_manifest.get("corpus_licenses", [])
        } if isinstance(run_manifest.get("corpus_licenses"), list) else {},
        "jurisdictions": run_manifest.get("corpus_jurisdictions"),
    }
    payload = verify_corpus_approval_document(
        approval,
        prepared_manifest_sha256,
        input_corpus_sha256,
        corpus_manifest,
        trusted_reviewer_keys_path,
    )
    training_parameters = run_manifest.get("training_parameters")
    if not isinstance(training_parameters, dict) or training_parameters.get("corpus_approval_sha256") != actual_approval_sha256:
        raise TrainingArtifactError("Nano checkpoint is not bound to its independently signed corpus approval")
    return {"document": approval, "sha256": actual_approval_sha256, "payload": payload}


def checkpoint_integrity_sha256(state: dict[str, Any]) -> str:
    """Hash a checkpoint payload deterministically, excluding its digest field."""
    digest = hashlib.sha256()

    def update(value: Any) -> None:
        if isinstance(value, torch.Tensor):
            tensor = value.detach().to(device="cpu").contiguous()
            header = {
                "dtype": str(tensor.dtype),
                "shape": list(tensor.shape),
            }
            digest.update(b"T")
            digest.update(json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8"))
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(value, dict):
            digest.update(b"D")
            for key, child in sorted(value.items(), key=lambda item: (type(item[0]).__name__, str(item[0]))):
                update(key)
                update(child)
        elif isinstance(value, (list, tuple)):
            digest.update(b"L" if isinstance(value, list) else b"U")
            digest.update(str(len(value)).encode("ascii"))
            for child in value:
                update(child)
        elif value is None or isinstance(value, (bool, int, float, str)):
            digest.update(b"V")
            digest.update(type(value).__name__.encode("ascii"))
            digest.update(json.dumps(
                value,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8"))
        else:
            raise TypeError(f"Unsupported checkpoint value type: {type(value).__name__}")

    payload = {key: value for key, value in state.items() if key != "integrity_sha256"}
    update(payload)
    return digest.hexdigest()


def canonical_text_hash(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).replace("’", "'").casefold()
    normalized = " ".join(normalized.split())
    return sha256_bytes(normalized.encode("utf-8"))


def _https_url(value: Any) -> bool:
    if not isinstance(value, str) or not value or len(value) > 2048:
        return False
    try:
        parsed = urlparse(value)
    except ValueError:
        return False
    return parsed.scheme == "https" and bool(parsed.netloc)


def _nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_records(
    records: list[dict[str, Any]],
    minimum_documents: int = 30,
) -> list[dict[str, Any]]:
    """Validate and canonicalize records before they can be split or tokenized."""
    if type(minimum_documents) is not int or minimum_documents < 1:
        raise ValueError("minimum_documents must be a positive integer")
    if not isinstance(records, list) or len(records) < minimum_documents:
        raise DataAdmissionError(
            f"At least {minimum_documents} source-reviewed documents are required"
        )

    seen_ids: set[str] = set()
    seen_text: set[str] = set()
    output: list[dict[str, Any]] = []

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise DataAdmissionError(f"Record {index} is not an object")

        required_strings = ("doc_id", "source", "source_group", "text")
        for key in required_strings:
            if not _nonempty(record.get(key)):
                raise DataAdmissionError(f"Record {index} has no valid {key}")
            if len(record[key].strip()) > 512:
                raise DataAdmissionError(f"Record {index} has an oversized {key}")

        doc_id = record["doc_id"].strip()
        if doc_id in seen_ids:
            raise DataAdmissionError(f"Duplicate document ID: {doc_id}")
        seen_ids.add(doc_id)

        if record.get("authorized") is not True:
            raise DataAdmissionError(f"Document is not authorized: {doc_id}")

        license_id = record.get("license")
        if license_id not in ACCEPTED_LICENSES:
            raise DataAdmissionError(f"Unsupported or unreviewed license on {doc_id}: {license_id!r}")

        if not _https_url(record.get("source_url")):
            raise DataAdmissionError(f"Document source URL must be HTTPS: {doc_id}")
        if not _https_url(record.get("license_url")):
            raise DataAdmissionError(f"License URL must be HTTPS: {doc_id}")

        review = record.get("rights_review")
        if not isinstance(review, dict):
            raise DataAdmissionError(f"Missing rights review for {doc_id}")
        if review.get("decision") != "cleared_for_training":
            raise DataAdmissionError(f"Rights review has not cleared training: {doc_id}")
        if not _nonempty(review.get("review_id")) or len(review["review_id"].strip()) > 512:
            raise DataAdmissionError(f"Missing or oversized rights-review ID for {doc_id}")
        if not _nonempty(review.get("reviewer_id")) or len(review["reviewer_id"].strip()) > 512:
            raise DataAdmissionError(f"Missing or oversized independent reviewer identity for {doc_id}")
        if review.get("conflict_of_interest") is not False:
            raise DataAdmissionError(f"Reviewer conflict-of-interest status is not cleared: {doc_id}")
        if review.get("independent_review") is not True:
            raise DataAdmissionError(f"Rights review is not independently attested: {doc_id}")
        if not _nonempty(review.get("edition_scope")) or len(review["edition_scope"].strip()) > 512:
            raise DataAdmissionError(f"Rights review has missing or oversized edition scope: {doc_id}")
        jurisdictions = review.get("jurisdictions")
        if (not isinstance(jurisdictions, list) or not jurisdictions or len(jurisdictions) > 50
                or any(not isinstance(item, str) or not re.fullmatch(r"[A-Z]{2}", item) for item in jurisdictions)
                or len(jurisdictions) != len(set(jurisdictions))):
            raise DataAdmissionError(f"Rights review has invalid jurisdiction scope: {doc_id}")
        if not _https_url(review.get("review_record_url")):
            raise DataAdmissionError(f"Missing hash-bound independent review record URL for {doc_id}")
        if not isinstance(review.get("review_record_sha256"), str) or not re.fullmatch(
            r"[0-9a-f]{64}", review["review_record_sha256"]
        ):
            raise DataAdmissionError(f"Missing valid independent review-record SHA-256 for {doc_id}")
        evidence = review.get("evidence_urls")
        if (not isinstance(evidence, list) or not evidence or len(evidence) > 50
                or not all(_https_url(item) for item in evidence)):
            raise DataAdmissionError(f"Rights evidence URLs are missing or invalid: {doc_id}")

        # CDLA-Sharing grants unrestricted rights in computational-use Results,
        # but does not authorize republishing the source corpus or substantial
        # excerpts. Keep source files private and require explicit Results review.
        if license_id == "CDLA-Sharing-1.0" and review.get("results_only_use_reviewed") is not True:
            raise DataAdmissionError(f"CDLA-Sharing Results-use review is missing: {doc_id}")
        if license_id == "CC-BY-4.0" and not _nonempty(record.get("attribution")):
            raise DataAdmissionError(f"CC-BY attribution is missing: {doc_id}")

        text = record["text"]
        if not isinstance(text, str):
            raise DataAdmissionError(f"Document text is not a string: {doc_id}")
        try:
            text_bytes = text.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise DataAdmissionError(f"Document is not valid UTF-8 text: {doc_id}") from exc
        if not 40 <= len(text_bytes) <= MAX_DOCUMENT_BYTES:
            raise DataAdmissionError(f"Document byte length must be 40-{MAX_DOCUMENT_BYTES}: {doc_id}")
        if len(WORD_RE.findall(text)) < 8:
            raise DataAdmissionError(f"Document contains too little natural language: {doc_id}")

        normalized_hash = canonical_text_hash(text)
        if normalized_hash in seen_text:
            raise DataAdmissionError(f"Duplicate normalized document text: {doc_id}")
        seen_text.add(normalized_hash)

        sanitized = {
            "doc_id": doc_id,
            "source": record["source"].strip(),
            "source_group": record["source_group"].strip(),
            "source_url": record["source_url"],
            "license": license_id,
            "license_url": record["license_url"],
            "attribution": record.get("attribution", "").strip() if isinstance(record.get("attribution"), str) else "",
            "authorized": True,
            "rights_review": {
                "review_id": review["review_id"],
                "reviewer_id": review["reviewer_id"].strip(),
                "review_record_url": review["review_record_url"],
                "review_record_sha256": review["review_record_sha256"],
                "edition_scope": review["edition_scope"].strip(),
                "jurisdictions": sorted(jurisdictions),
                "conflict_of_interest": False,
                "decision": "cleared_for_training",
                "independent_review": True,
                "results_only_use_reviewed": review.get("results_only_use_reviewed") is True,
                "evidence_urls": sorted(set(evidence)),
            },
            "text": text,
            "text_sha256": sha256_bytes(text_bytes),
            "normalized_sha256": normalized_hash,
        }
        output.append(sanitized)

    return sorted(output, key=lambda item: item["doc_id"])


def split_by_source_group(
    records: list[dict[str, Any]],
    seed: int = 5301,
) -> dict[str, list[dict[str, Any]]]:
    """Assign entire authors, books, threads, or repositories to one split."""
    groups = sorted({item["source_group"] for item in records})
    if len(groups) < 30:
        raise DataAdmissionError("At least 30 independent source groups are required")

    # Hash-rank whole source groups, then allocate exact split counts. A
    # modulo bucket split can randomly leave a small corpus with too few
    # validation/final-test groups even when it has the required 30 groups.
    # Ranking preserves deterministic seed-based assignment while guaranteeing
    # the intended group proportions and at least three groups per split.
    ranked_groups = sorted(
        groups,
        key=lambda group: (
            sha256_bytes(f"{seed}:{group}".encode("utf-8")),
            group,
        ),
    )
    validation_count = max(3, round(len(groups) * 0.1))
    final_test_count = max(3, round(len(groups) * 0.1))
    train_count = len(groups) - validation_count - final_test_count
    if train_count < 3:
        raise DataAdmissionError("At least 9 independent source groups are required")

    assignments: dict[str, str] = {}
    for index, group in enumerate(ranked_groups):
        if index < train_count:
            assignments[group] = "train"
        elif index < train_count + validation_count:
            assignments[group] = "validation"
        else:
            assignments[group] = "final_test"

    splits = {
        name: [record for record in records if assignments[record["source_group"]] == name]
        for name in ("train", "validation", "final_test")
    }
    group_counts = {
        name: len({record["source_group"] for record in rows})
        for name, rows in splits.items()
    }
    for name, count in group_counts.items():
        if count < 3:
            raise DataAdmissionError(
                f"Split {name} has only {count} source groups; provide more independently reviewed groups"
            )

    # Direct disjointness is the invariant; record IDs alone are insufficient.
    for left in splits:
        for right in splits:
            if left < right:
                left_groups = {item["source_group"] for item in splits[left]}
                right_groups = {item["source_group"] for item in splits[right]}
                if left_groups & right_groups:
                    raise DataAdmissionError(f"Source-group leakage between {left} and {right}")

    return splits


def _jsonl_bytes(records: list[dict[str, Any]]) -> bytes:
    return "".join(
        json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        for record in records
    ).encode("utf-8")


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("wb") as stream:
        stream.write(_jsonl_bytes(records))
        stream.flush()
        os.fsync(stream.fileno())


def _fsync_directory(path: Path) -> None:
    """Persist directory entries on POSIX filesystems when supported."""
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def prepare_dataset(
    input_path: Path,
    output_dir: Path,
    seed: int = 5301,
) -> dict[str, Any]:
    """Atomically publish a deterministic train/validation/final-test dataset."""
    input_path = require_path_outside_repository(input_path, "Raw input corpus")
    output_dir = require_path_outside_repository(output_dir, "Prepared corpus output", must_exist=False)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite prepared dataset: {output_dir}")
    raw_records = []
    input_digest = hashlib.sha256()
    try:
        with input_path.open("rb") as stream:
            for line_number, raw_line in enumerate(stream, 1):
                input_digest.update(raw_line)
                try:
                    line = raw_line.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise DataAdmissionError(f"Invalid UTF-8 on line {line_number}") from exc
                if not line.strip():
                    continue
                try:
                    raw_records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise DataAdmissionError(f"Invalid JSON on line {line_number}: {exc}") from exc
    except OSError as exc:
        raise DataAdmissionError("Unable to read the raw input corpus") from exc
    input_corpus_sha256 = input_digest.hexdigest()

    records = validate_records(raw_records)
    splits = split_by_source_group(records, seed=seed)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(
        prefix=f".{output_dir.name}.",
        dir=str(output_dir.parent),
    ))
    try:
        files: dict[str, dict[str, Any]] = {}
        for split_name, rows in splits.items():
            path = staging_dir / f"{split_name}.jsonl"
            _write_jsonl(path, rows)
            files[path.name] = {
                "sha256": sha256_file(path),
                "documents": len(rows),
                "source_groups": len({item["source_group"] for item in rows}),
                "utf8_bytes": sum(len(item["text"].encode("utf-8")) for item in rows),
            }

        sources = sorted({
            (item["source"], item["license"], item["source_url"], item["rights_review"]["review_id"])
            for item in records
        })
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "model_family": "OTL Nano text successor",
            "split_policy": SPLIT_POLICY,
            "seed": seed,
            "input_corpus_sha256": input_corpus_sha256,
            "documents": len(records),
            "source_groups": len({item["source_group"] for item in records}),
            "licenses": dict(sorted({
                license_id: sum(item["license"] == license_id for item in records)
                for license_id in {item["license"] for item in records}
            }.items())),
            "jurisdictions": sorted({
                jurisdiction
                for item in records
                for jurisdiction in item["rights_review"]["jurisdictions"]
            }),
            "sources": [
                {"source": source, "license": license_id, "source_url": url, "review_id": review_id}
                for source, license_id, url, review_id in sources
            ],
            "groups_by_split": {
                name: sorted({item["source_group"] for item in rows})
                for name, rows in splits.items()
            },
            "splits": files,
            "final_test_used_for_training": False,
            "final_test_scored_during_training": False,
            "production_approved": False,
        }
        _atomic_json_write(manifest, staging_dir / "manifest.json")
        _fsync_directory(staging_dir)
        if output_dir.exists():
            raise FileExistsError(f"Prepared dataset appeared during creation: {output_dir}")
        os.rename(staging_dir, output_dir)
        return manifest
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def export_corpus_review_packet(
    input_path: Path,
    prepared_dir: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Export an unsigned, text-free inventory for an independent corpus reviewer.

    The raw input hash and each deterministic split hash are reconstructed from the
    original JSONL. The prepared final-test file is hash-checked but never parsed.
    This packet is evidence for review only; it does not create approval or authorize
    training.
    """
    input_path = require_path_outside_repository(input_path, "Raw input corpus")
    prepared_dir = require_path_outside_repository(prepared_dir, "Prepared corpus")
    output_path = require_path_outside_repository(
        output_path, "Corpus review packet output", must_exist=False
    )
    if not input_path.is_file():
        raise TrainingArtifactError("Raw input corpus must be a regular file")
    if not prepared_dir.is_dir():
        raise TrainingArtifactError("Prepared corpus path must be a directory")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite corpus review packet: {output_path}")
    if (prepared_dir / CORPUS_APPROVAL_FILENAME).exists():
        raise TrainingArtifactError(
            "Prepared corpus already contains an approval; refusing to label it as awaiting review"
        )

    manifest, train_rows, validation_rows = load_prepared_dataset(prepared_dir)
    manifest_bytes = (prepared_dir / "manifest.json").read_bytes()
    manifest_sha256 = sha256_bytes(manifest_bytes)

    raw_records: list[dict[str, Any]] = []
    input_digest = hashlib.sha256()
    try:
        with input_path.open("rb") as stream:
            for line_number, raw_line in enumerate(stream, 1):
                input_digest.update(raw_line)
                try:
                    line = raw_line.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise TrainingArtifactError(
                        f"Raw input corpus contains invalid UTF-8 on line {line_number}"
                    ) from exc
                if not line.strip():
                    continue
                try:
                    raw_records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise TrainingArtifactError(
                        f"Raw input corpus contains invalid JSON on line {line_number}"
                    ) from exc
    except OSError as exc:
        raise TrainingArtifactError("Raw input corpus is missing or unreadable") from exc

    input_corpus_sha256 = input_digest.hexdigest()
    if input_corpus_sha256 != manifest.get("input_corpus_sha256"):
        raise TrainingArtifactError(
            "Raw input corpus bytes do not match the prepared manifest SHA-256"
        )
    try:
        records = validate_records(raw_records)
    except DataAdmissionError as exc:
        raise TrainingArtifactError(
            f"Raw input corpus provenance or license validation failed: {exc}"
        ) from exc

    seed = manifest.get("seed")
    if type(seed) is not int or manifest.get("split_policy") != SPLIT_POLICY:
        raise TrainingArtifactError("Prepared corpus split policy or seed is unsupported")
    expected_splits = split_by_source_group(records, seed=seed)
    expected_groups_by_split = {
        name: sorted({row["source_group"] for row in rows})
        for name, rows in expected_splits.items()
    }
    if manifest.get("groups_by_split") != expected_groups_by_split:
        raise TrainingArtifactError(
            "Prepared source-group allocation differs from the deterministic raw-corpus split"
        )

    license_counts = {
        license_id: sum(row["license"] == license_id for row in records)
        for license_id in sorted({row["license"] for row in records})
    }
    jurisdictions = sorted({
        jurisdiction
        for row in records
        for jurisdiction in row["rights_review"]["jurisdictions"]
    })
    source_inventory = sorted({
        (
            row["source"],
            row["license"],
            row["source_url"],
            row["rights_review"]["review_id"],
        )
        for row in records
    })
    expected_sources = [
        {
            "source": source,
            "license": license_id,
            "source_url": url,
            "review_id": review_id,
        }
        for source, license_id, url, review_id in source_inventory
    ]
    if (manifest.get("documents") != len(records)
            or manifest.get("source_groups") != len({row["source_group"] for row in records})
            or manifest.get("licenses") != license_counts
            or manifest.get("jurisdictions") != jurisdictions
            or manifest.get("sources") != expected_sources
            or manifest.get("model_family") != "OTL Nano text successor"
            or manifest.get("production_approved") is not False):
        raise TrainingArtifactError(
            "Prepared manifest inventory differs from the original corpus metadata"
        )

    split_metadata = manifest.get("splits")
    if not isinstance(split_metadata, dict):
        raise TrainingArtifactError("Prepared manifest has no split inventory")
    actual_split_hashes: dict[str, str] = {}
    split_document_counts: dict[str, int] = {}
    split_source_group_counts: dict[str, int] = {}
    for split_name, rows in expected_splits.items():
        filename = f"{split_name}.jsonl"
        metadata = split_metadata.get(filename)
        if not isinstance(metadata, dict):
            raise TrainingArtifactError(f"Prepared manifest is missing {filename}")
        split_bytes = _jsonl_bytes(rows)
        split_sha256 = sha256_bytes(split_bytes)
        split_groups = {row["source_group"] for row in rows}
        utf8_bytes = sum(len(row["text"].encode("utf-8")) for row in rows)
        if (metadata.get("sha256") != split_sha256
                or metadata.get("documents") != len(rows)
                or metadata.get("source_groups") != len(split_groups)
                or metadata.get("utf8_bytes") != utf8_bytes):
            raise TrainingArtifactError(
                f"Prepared {filename} does not exactly match the original corpus and split policy"
            )
        actual_split_hashes[filename] = split_sha256
        split_document_counts[split_name] = len(rows)
        split_source_group_counts[split_name] = len(split_groups)

    # Compare the loaded training-eligible files directly with the deterministic
    # source records. final_test remains unread; its exact expected bytes are
    # reconstructed from the raw input and compared with the already checked hash.
    if train_rows != expected_splits["train"] or validation_rows != expected_splits["validation"]:
        raise TrainingArtifactError(
            "Prepared train/validation rows differ from the deterministic raw-corpus split"
        )

    group_to_split = {
        group: split_name
        for split_name, groups in expected_groups_by_split.items()
        for group in groups
    }
    review_records = []
    for row in records:
        review = row["rights_review"]
        text_bytes = row["text"].encode("utf-8")
        review_records.append({
            "doc_id": row["doc_id"],
            "source_group": row["source_group"],
            "split": group_to_split[row["source_group"]],
            "source": row["source"],
            "source_url": row["source_url"],
            "license": row["license"],
            "license_url": row["license_url"],
            "attribution": row["attribution"],
            "declared_rights_review": {
                "review_id": review["review_id"],
                "reviewer_id": review["reviewer_id"],
                "decision": review["decision"],
                "independent_review": review["independent_review"],
                "conflict_of_interest": review["conflict_of_interest"],
                "edition_scope": review["edition_scope"],
                "jurisdictions": review["jurisdictions"],
                "review_record_url": review["review_record_url"],
                "review_record_sha256": review["review_record_sha256"],
                "evidence_urls": review["evidence_urls"],
                "results_only_use_reviewed": review["results_only_use_reviewed"],
                "verification_status": "metadata_only_not_independently_verified",
            },
            "utf8_bytes": len(text_bytes),
            "word_count": len(WORD_RE.findall(row["text"])),
            "text_sha256": row["text_sha256"],
            "normalized_text_sha256": row["normalized_sha256"],
        })

    created_at = datetime.now(timezone.utc).isoformat()
    packet = {
        "schema_version": REVIEW_PACKET_SCHEMA_VERSION,
        "packet_type": "otl_nano_independent_corpus_review",
        "created_at": created_at,
        "review_status": "awaiting_independent_human_review",
        "training_authorized": False,
        "approval_signature_created": False,
        "contains_training_text": False,
        "important_notice": (
            "This unsigned packet is a source and split inventory only. Per-record "
            "rights fields are submitter-provided metadata, not independently verified "
            "clearance. It does not authorize preparation, training, evaluation, "
            "inference, or production use."
        ),
        "corpus": {
            "input_filename": input_path.name,
            "input_corpus_sha256": input_corpus_sha256,
            "prepared_manifest_sha256": manifest_sha256,
            "documents": len(records),
            "source_groups": len({row["source_group"] for row in records}),
            "licenses": license_counts,
            "jurisdictions": jurisdictions,
            "manifest_schema_version": manifest["schema_version"],
            "split_seed": seed,
            "split_policy": SPLIT_POLICY,
            "splits": {
                split_name: {
                    "documents": split_document_counts[split_name],
                    "source_groups": split_source_group_counts[split_name],
                    "sha256": actual_split_hashes[f"{split_name}.jsonl"],
                    "source_group_ids": expected_groups_by_split[split_name],
                }
                for split_name in ("train", "validation", "final_test")
            },
        },
        "records": review_records,
        "reviewer_checklist": [
            "Verify every source URL resolves to the exact work and edition represented by the record.",
            "Read the actual license and confirm it permits the intended model-training use, including any restrictions on text mining, derivatives, attribution, share-alike obligations, and redistribution of outputs.",
            "Independently verify copyright status and territorial rights for every required jurisdiction and for the exact source edition, not only the underlying work.",
            "Check that review-record URLs resolve to immutable evidence whose bytes match the declared SHA-256; inspect the evidence rather than relying on the submitted summary.",
            "Check public-domain assertions for edition-specific introductions, translations, annotations, illustrations, scans, OCR corrections, and third-party contributions.",
            "Review source-group assignments and the train/validation/final-test separation for author, work, collection, and near-duplicate leakage.",
            "Record exclusions explicitly. If any record is rejected or changed, rebuild the raw corpus and prepared manifest, then review the new hashes.",
            "Authenticate the reviewer's identity and Ed25519 public key out of band; verify independence, conflicts, authorization scope, and the reviewer's right to make this decision.",
            "Do not sign until the exact raw corpus and all three split hashes in this packet have been reviewed.",
        ],
        "required_signing_rule": (
            "Only the independent reviewer may make the clearance decision and sign "
            "the exact raw input and prepared-manifest hashes using their own private key."
        ),
    }
    packet_sha256 = sha256_bytes(canonical_json_bytes(packet))
    packet_document = {**packet, "packet_content_sha256": packet_sha256}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(output_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(packet_document, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        _fsync_directory(output_path.parent)
    except Exception:
        output_path.unlink(missing_ok=True)
        raise

    return {
        "review_packet_path": str(output_path),
        "review_packet_sha256": packet_sha256,
        "input_corpus_sha256": input_corpus_sha256,
        "prepared_manifest_sha256": manifest_sha256,
        "documents": len(records),
        "source_groups": len({row["source_group"] for row in records}),
        "review_status": packet["review_status"],
        "training_authorized": False,
    }


def verify_corpus_review_packet(
    packet_path: Path,
    expected_sha256: str,
) -> dict[str, Any]:
    """Verify a packet against a separately supplied, trusted SHA-256 fingerprint.

    The checksum embedded in the packet is unkeyed and can be recomputed after an
    edit. Callers must obtain expected_sha256 separately through an authenticated
    channel. This verifies packet bytes and schema only, not source rights,
    reviewer identity, legal status, or approval to train.
    """
    packet_path = require_path_outside_repository(packet_path, "Corpus review packet")
    if not packet_path.is_file():
        raise TrainingArtifactError("Corpus review packet must be a regular file")
    try:
        packet_size = packet_path.stat().st_size
        if packet_size < 1 or packet_size > 64 * 1024 * 1024:
            raise TrainingArtifactError("Corpus review packet size is outside the 64 MiB verification limit")
        packet = json.loads(packet_path.read_text(encoding="utf-8"))
    except TrainingArtifactError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TrainingArtifactError("Corpus review packet is missing, unreadable, or invalid JSON") from exc

    required_fields = {
        "schema_version", "packet_type", "created_at", "review_status",
        "training_authorized", "approval_signature_created", "contains_training_text",
        "important_notice", "corpus", "records", "reviewer_checklist",
        "required_signing_rule", "packet_content_sha256",
    }
    if not isinstance(packet, dict) or set(packet) != required_fields:
        raise TrainingArtifactError("Corpus review packet has an unsupported or incomplete schema")
    if (packet.get("schema_version") != REVIEW_PACKET_SCHEMA_VERSION
            or packet.get("packet_type") != "otl_nano_independent_corpus_review"):
        raise TrainingArtifactError("Unsupported corpus review packet version or type")
    if packet.get("review_status") != "awaiting_independent_human_review":
        raise TrainingArtifactError("Corpus review packet is not marked as awaiting independent review")
    if (packet.get("training_authorized") is not False
            or packet.get("approval_signature_created") is not False
            or packet.get("contains_training_text") is not False):
        raise TrainingArtifactError(
            "Corpus review packet must remain unsigned, unapproved, and free of training text"
        )
    for field in ("created_at", "important_notice", "required_signing_rule"):
        if not _nonempty(packet.get(field)):
            raise TrainingArtifactError(f"Corpus review packet is missing {field}")
    checklist = packet.get("reviewer_checklist")
    if (not isinstance(checklist, list) or not checklist
            or any(not _nonempty(item) for item in checklist)):
        raise TrainingArtifactError("Corpus review packet has an invalid reviewer checklist")

    packet_hash = packet.get("packet_content_sha256")
    if not isinstance(packet_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", packet_hash):
        raise TrainingArtifactError("Corpus review packet has no valid content SHA-256")
    unsigned_packet = {key: value for key, value in packet.items() if key != "packet_content_sha256"}
    if sha256_bytes(canonical_json_bytes(unsigned_packet)) != packet_hash:
        raise TrainingArtifactError("Corpus review packet content SHA-256 does not match its contents")
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise TrainingArtifactError("An independently supplied 64-character SHA-256 fingerprint is required")
    if not hmac.compare_digest(packet_hash, expected_sha256):
        raise TrainingArtifactError("Corpus review packet does not match the independently supplied SHA-256 fingerprint")

    corpus = packet.get("corpus")
    corpus_fields = {
        "input_filename", "input_corpus_sha256", "prepared_manifest_sha256",
        "documents", "source_groups", "licenses", "jurisdictions",
        "manifest_schema_version", "split_seed", "split_policy", "splits",
    }
    if not isinstance(corpus, dict) or set(corpus) != corpus_fields:
        raise TrainingArtifactError("Corpus review packet has an invalid corpus inventory")
    for field in ("input_corpus_sha256", "prepared_manifest_sha256"):
        if not isinstance(corpus.get(field), str) or not re.fullmatch(r"[0-9a-f]{64}", corpus[field]):
            raise TrainingArtifactError(f"Corpus review packet has an invalid {field}")
    if (not _nonempty(corpus.get("input_filename"))
            or type(corpus.get("documents")) is not int or corpus["documents"] < 30
            or type(corpus.get("source_groups")) is not int or corpus["source_groups"] < 30
            or type(corpus.get("manifest_schema_version")) is not int
            or type(corpus.get("split_seed")) is not int
            or corpus.get("split_policy") != SPLIT_POLICY):
        raise TrainingArtifactError("Corpus review packet has invalid corpus counts or split policy")

    licenses = corpus.get("licenses")
    if (not isinstance(licenses, dict) or not licenses
            or any(not _nonempty(key) or type(value) is not int or value < 1
                   for key, value in licenses.items())
            or sum(licenses.values()) != corpus["documents"]):
        raise TrainingArtifactError("Corpus review packet has an invalid license inventory")
    jurisdictions = corpus.get("jurisdictions")
    if (not isinstance(jurisdictions, list) or not jurisdictions
            or any(not isinstance(value, str) or not re.fullmatch(r"[A-Z]{2,3}", value)
                   for value in jurisdictions)
            or len(jurisdictions) != len(set(jurisdictions))):
        raise TrainingArtifactError("Corpus review packet has an invalid jurisdiction inventory")

    splits = corpus.get("splits")
    expected_splits = {"train", "validation", "final_test"}
    if not isinstance(splits, dict) or set(splits) != expected_splits:
        raise TrainingArtifactError("Corpus review packet must inventory all three data splits")
    seen_groups: set[str] = set()
    split_documents = 0
    observed_split_documents = {name: 0 for name in expected_splits}
    observed_split_groups = {name: set() for name in expected_splits}
    for split_name in ("train", "validation", "final_test"):
        split = splits[split_name]
        if (not isinstance(split, dict)
                or set(split) != {"documents", "source_groups", "sha256", "source_group_ids"}
                or type(split.get("documents")) is not int or split["documents"] < 1
                or type(split.get("source_groups")) is not int or split["source_groups"] < 1
                or not isinstance(split.get("sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", split["sha256"])):
            raise TrainingArtifactError(f"Corpus review packet has an invalid {split_name} split record")
        group_ids = split.get("source_group_ids")
        if (not isinstance(group_ids, list) or len(group_ids) != split["source_groups"]
                or any(not _nonempty(group) for group in group_ids)
                or len(group_ids) != len(set(group_ids))):
            raise TrainingArtifactError(f"Corpus review packet has an invalid {split_name} source-group list")
        if seen_groups.intersection(group_ids):
            raise TrainingArtifactError("Corpus review packet contains source-group leakage between splits")
        seen_groups.update(group_ids)
        split_documents += split["documents"]
    if split_documents != corpus["documents"] or len(seen_groups) != corpus["source_groups"]:
        raise TrainingArtifactError("Corpus review packet totals differ from its split inventory")

    validation_count = max(3, round(corpus["source_groups"] * 0.1))
    final_test_count = max(3, round(corpus["source_groups"] * 0.1))
    train_count = corpus["source_groups"] - validation_count - final_test_count
    if train_count < 3:
        raise TrainingArtifactError("Corpus review packet has too few source groups for three isolated splits")
    ranked_groups = sorted(
        seen_groups,
        key=lambda group: (sha256_bytes(f"{corpus['split_seed']}:{group}".encode("utf-8")), group),
    )
    expected_groups_by_split = {
        "train": set(ranked_groups[:train_count]),
        "validation": set(ranked_groups[train_count:train_count + validation_count]),
        "final_test": set(ranked_groups[train_count + validation_count:]),
    }
    if any(
        set(splits[name]["source_group_ids"]) != expected_groups_by_split[name]
        for name in expected_splits
    ):
        raise TrainingArtifactError(
            "Corpus review packet source groups do not match the deterministic seeded 80/10/10 split"
        )

    records = packet.get("records")
    record_fields = {
        "doc_id", "source_group", "split", "source", "source_url", "license",
        "license_url", "attribution", "declared_rights_review", "utf8_bytes",
        "word_count", "text_sha256", "normalized_text_sha256",
    }
    review_fields = {
        "review_id", "reviewer_id", "decision", "independent_review",
        "conflict_of_interest", "edition_scope", "jurisdictions",
        "review_record_url", "review_record_sha256", "evidence_urls",
        "results_only_use_reviewed", "verification_status",
    }
    if not isinstance(records, list) or len(records) != corpus["documents"]:
        raise TrainingArtifactError("Corpus review packet record count differs from the corpus inventory")
    seen_documents: set[str] = set()
    observed_groups: set[str] = set()
    split_group_ids = {
        split_name: set(splits[split_name]["source_group_ids"])
        for split_name in expected_splits
    }
    for index, record in enumerate(records):
        if not isinstance(record, dict) or set(record) != record_fields:
            raise TrainingArtifactError(f"Corpus review packet record {index} has an unsupported schema")
        doc_id = record.get("doc_id")
        group_id = record.get("source_group")
        split_name = record.get("split")
        if (not _nonempty(doc_id) or doc_id in seen_documents
                or not _nonempty(group_id) or not isinstance(split_name, str)
                or split_name not in expected_splits
                or group_id not in split_group_ids[split_name]):
            raise TrainingArtifactError(f"Corpus review packet record {index} has invalid identity or split metadata")
        seen_documents.add(doc_id)
        observed_groups.add(group_id)
        observed_split_documents[split_name] += 1
        observed_split_groups[split_name].add(group_id)
        for field in ("source", "source_url", "license", "license_url"):
            if not _nonempty(record.get(field)):
                raise TrainingArtifactError(f"Corpus review packet record {doc_id} is missing {field}")
        if (record["license"] not in ACCEPTED_LICENSES
                or record["license"] not in licenses
                or not isinstance(record.get("attribution"), str)
                or not _https_url(record["source_url"])
                or not _https_url(record["license_url"])):
            raise TrainingArtifactError(f"Corpus review packet record {doc_id} has invalid source or license metadata")
        if (type(record.get("utf8_bytes")) is not int or record["utf8_bytes"] < 40
                or type(record.get("word_count")) is not int or record["word_count"] < 8):
            raise TrainingArtifactError(f"Corpus review packet record {doc_id} has invalid text statistics")
        for field in ("text_sha256", "normalized_text_sha256"):
            if not isinstance(record.get(field), str) or not re.fullmatch(r"[0-9a-f]{64}", record[field]):
                raise TrainingArtifactError(f"Corpus review packet record {doc_id} has an invalid {field}")
        review = record.get("declared_rights_review")
        if not isinstance(review, dict) or set(review) != review_fields:
            raise TrainingArtifactError(f"Corpus review packet record {doc_id} has invalid rights-review metadata")
        if review.get("verification_status") != "metadata_only_not_independently_verified":
            raise TrainingArtifactError(f"Corpus review packet record {doc_id} overstates rights-review verification")
        if (review.get("decision") != "cleared_for_training"
                or review.get("independent_review") is not True
                or review.get("conflict_of_interest") is not False
                or type(review.get("results_only_use_reviewed")) is not bool):
            raise TrainingArtifactError(f"Corpus review packet record {doc_id} has invalid declared review controls")
        for field in ("review_id", "reviewer_id", "edition_scope", "review_record_url"):
            if not _nonempty(review.get(field)):
                raise TrainingArtifactError(f"Corpus review packet record {doc_id} is missing rights field {field}")
        if (not isinstance(review.get("jurisdictions"), list) or not review["jurisdictions"]
                or any(value not in jurisdictions for value in review["jurisdictions"])
                or not isinstance(review.get("evidence_urls"), list) or not review["evidence_urls"]
                or any(not _https_url(value) for value in review["evidence_urls"])
                or not _https_url(review["review_record_url"])
                or not isinstance(review.get("review_record_sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", review["review_record_sha256"])):
            raise TrainingArtifactError(f"Corpus review packet record {doc_id} has invalid rights evidence")
    if observed_groups != seen_groups:
        raise TrainingArtifactError("Corpus review packet records do not cover the declared source groups")
    if any(observed_split_documents[name] != splits[name]["documents"]
           or observed_split_groups[name] != split_group_ids[name]
           for name in expected_splits):
        raise TrainingArtifactError("Corpus review packet record totals differ from the split inventory")
    observed_license_counts = {
        license_id: sum(record["license"] == license_id for record in records)
        for license_id in licenses
    }
    if observed_license_counts != licenses:
        raise TrainingArtifactError("Corpus review packet license counts differ from its records")
    observed_jurisdictions = sorted({
        jurisdiction
        for record in records
        for jurisdiction in record["declared_rights_review"]["jurisdictions"]
    })
    if observed_jurisdictions != jurisdictions:
        raise TrainingArtifactError("Corpus review packet jurisdictions differ from its record metadata")

    return {
        "review_packet_path": str(packet_path),
        "review_packet_sha256": packet_hash,
        "input_corpus_sha256": corpus["input_corpus_sha256"],
        "prepared_manifest_sha256": corpus["prepared_manifest_sha256"],
        "documents": corpus["documents"],
        "source_groups": corpus["source_groups"],
        "review_status": packet["review_status"],
        "training_authorized": False,
        "verified": True,
        "independent_fingerprint_match": True,
        "packet_checksum_is_unkeyed": True,
        "verification_scope": "packet_integrity_and_schema_only",
    }


def load_prepared_dataset(
    prepared_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Verify every split hash; load train/validation only, never final_test rows."""
    manifest_path = prepared_dir / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrainingArtifactError("Prepared dataset manifest is missing or invalid JSON") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA_VERSION:
        raise TrainingArtifactError("Unsupported prepared-dataset schema")
    if manifest.get("final_test_used_for_training") is not False or manifest.get("final_test_scored_during_training") is not False:
        raise TrainingArtifactError("Prepared manifest does not preserve the final-test boundary")

    split_files = manifest.get("splits")
    expected_files = {"train.jsonl", "validation.jsonl", "final_test.jsonl"}
    if not isinstance(split_files, dict) or set(split_files) != expected_files:
        raise TrainingArtifactError("Prepared manifest must bind all three split files")

    total_documents = 0
    for filename, metadata in split_files.items():
        if not isinstance(metadata, dict):
            raise TrainingArtifactError(f"Invalid split metadata: {filename}")
        documents = metadata.get("documents")
        source_groups = metadata.get("source_groups")
        digest = metadata.get("sha256")
        if type(documents) is not int or documents < 1:
            raise TrainingArtifactError(f"Invalid document count: {filename}")
        if type(source_groups) is not int or source_groups < 1:
            raise TrainingArtifactError(f"Invalid source-group count: {filename}")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise TrainingArtifactError(f"Invalid SHA-256 in split metadata: {filename}")
        path = prepared_dir / filename
        if not path.is_file() or sha256_file(path) != digest:
            raise TrainingArtifactError(f"Prepared split is missing or corrupt: {filename}")
        total_documents += documents
    if type(manifest.get("documents")) is not int or manifest["documents"] != total_documents:
        raise TrainingArtifactError("Prepared document total differs from split inventory")

    groups = manifest.get("groups_by_split")
    if not isinstance(groups, dict) or set(groups) != {"train", "validation", "final_test"}:
        raise TrainingArtifactError("Prepared manifest has incomplete source-group inventory")
    for split_name, filename in (
        ("train", "train.jsonl"),
        ("validation", "validation.jsonl"),
        ("final_test", "final_test.jsonl"),
    ):
        values = groups[split_name]
        if (not isinstance(values, list) or not values
                or any(not _nonempty(value) for value in values)
                or len(values) != len(set(values))):
            raise TrainingArtifactError(f"Invalid source-group inventory: {split_name}")
        if len(values) != split_files[filename]["source_groups"]:
            raise TrainingArtifactError(f"Source-group count differs from manifest: {split_name}")
    group_sets = {key: set(value) for key, value in groups.items()}
    if (group_sets["train"] & group_sets["validation"]
            or group_sets["train"] & group_sets["final_test"]
            or group_sets["validation"] & group_sets["final_test"]):
        raise TrainingArtifactError("Prepared manifest contains source-group leakage")

    def read_split(filename: str) -> list[dict[str, Any]]:
        rows = []
        with (prepared_dir / filename).open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise TrainingArtifactError(f"Invalid JSON in {filename}:{line_number}") from exc
                rows.append(row)
        return rows

    train_rows = read_split("train.jsonl")
    validation_rows = read_split("validation.jsonl")

    # A split-file checksum only detects edits while its manifest remains
    # unchanged. Revalidate all training-eligible source/license evidence and
    # require the exact canonical sanitized record representation.
    loaded_rows = train_rows + validation_rows
    try:
        canonical_rows = validate_records(loaded_rows, minimum_documents=1)
    except DataAdmissionError as exc:
        raise TrainingArtifactError(
            f"Prepared training/validation provenance or license validation failed: {exc}"
        ) from exc
    canonical_by_id = {row["doc_id"]: row for row in canonical_rows}
    for index, row in enumerate(loaded_rows):
        if not isinstance(row, dict):
            raise TrainingArtifactError(f"Invalid prepared document at row {index}")
        canonical = canonical_by_id.get(row.get("doc_id"))
        if canonical is None or row != canonical:
            raise TrainingArtifactError(
                f"Prepared document is not in canonical sanitized form: {row.get('doc_id', index)}"
            )

    def validate_rows(rows: list[dict[str, Any]], expected_groups: set[str], split_name: str) -> set[str]:
        seen_ids: set[str] = set()
        observed_groups: set[str] = set()
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or not all(
                _nonempty(row.get(key)) for key in ("doc_id", "source_group", "text")
            ):
                raise TrainingArtifactError(f"Invalid {split_name} document at row {index}")
            if row["doc_id"] in seen_ids:
                raise TrainingArtifactError(f"Duplicate {split_name} document ID: {row['doc_id']}")
            seen_ids.add(row["doc_id"])
            observed_groups.add(row["source_group"])
            try:
                text_bytes = row["text"].encode("utf-8")
            except UnicodeEncodeError as exc:
                raise TrainingArtifactError(f"Invalid UTF-8 in {split_name}: {row['doc_id']}") from exc
            if not 40 <= len(text_bytes) <= MAX_DOCUMENT_BYTES:
                raise TrainingArtifactError(f"Invalid text byte length in {split_name}: {row['doc_id']}")
            if sha256_bytes(text_bytes) != row.get("text_sha256"):
                raise TrainingArtifactError(f"{split_name} text hash mismatch: {row['doc_id']}")
            if canonical_text_hash(row["text"]) != row.get("normalized_sha256"):
                raise TrainingArtifactError(f"{split_name} normalized text hash mismatch: {row['doc_id']}")
        if len(rows) != split_files[f"{split_name}.jsonl"]["documents"]:
            raise TrainingArtifactError(f"{split_name} document count differs from manifest")
        if observed_groups != expected_groups:
            raise TrainingArtifactError(f"Loaded documents differ from source-group inventory: {split_name}")
        return seen_ids

    train_ids = validate_rows(train_rows, group_sets["train"], "train")
    validation_ids = validate_rows(validation_rows, group_sets["validation"], "validation")
    if train_ids & validation_ids:
        raise TrainingArtifactError("Document ID leakage between train and validation")
    if not train_rows or not validation_rows:
        raise TrainingArtifactError("Training and validation splits must both be nonempty")
    return manifest, train_rows, validation_rows

def encode_document(text: str) -> list[int]:
    return [BOS, *text.encode("utf-8"), EOS]


def build_stream(records: list[dict[str, Any]], seed: int | None = None) -> list[int]:
    rows = list(records)
    if seed is not None:
        random.Random(seed).shuffle(rows)
    stream: list[int] = []
    for record in rows:
        stream.extend(encode_document(record["text"]))
    if len(stream) < 3:
        raise ValueError("Token stream is too short")
    return stream


class Model(nn.Module):
    def __init__(self, width: int = 128, layers: int = 4, heads: int = 4, context: int = 256):
        super().__init__()
        if any(type(value) is not int for value in (width, layers, heads, context)):
            raise ValueError("Model width, depth, heads and context must be integers")
        if width not in (32, 64, 96, 128, 192, 256):
            raise ValueError("Unsupported model width")
        if not 1 <= layers <= 8 or heads not in (2, 4, 8) or width % heads:
            raise ValueError("Invalid transformer depth or attention-head count")
        if not 32 <= context <= 1024:
            raise ValueError("Context must be between 32 and 1024")
        self.context = context
        self.emb = nn.Embedding(VOCAB_SIZE, width)
        self.pos = nn.Embedding(context, width)
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=width * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        # TransformerEncoder deep-copies one prototype layer, so its layers
        # begin with identical parameters unless each clone is reinitialized.
        # Give every block an independent Xavier initialization before training.
        for block in self.blocks.layers:
            nn.init.xavier_uniform_(block.self_attn.in_proj_weight)
            if block.self_attn.in_proj_bias is not None:
                nn.init.zeros_(block.self_attn.in_proj_bias)
            nn.init.xavier_uniform_(block.self_attn.out_proj.weight)
            if block.self_attn.out_proj.bias is not None:
                nn.init.zeros_(block.self_attn.out_proj.bias)
            nn.init.xavier_uniform_(block.linear1.weight)
            nn.init.zeros_(block.linear1.bias)
            nn.init.xavier_uniform_(block.linear2.weight)
            nn.init.zeros_(block.linear2.bias)
            nn.init.ones_(block.norm1.weight)
            nn.init.zeros_(block.norm1.bias)
            nn.init.ones_(block.norm2.weight)
            nn.init.zeros_(block.norm2.bias)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, VOCAB_SIZE, bias=False)
        self.head.weight = self.emb.weight
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 2 or tokens.shape[1] < 1 or tokens.shape[1] > self.context:
            raise ValueError("Expected [batch, sequence] within the configured context")
        if tokens.dtype != torch.long:
            raise ValueError("Token IDs must be int64")
        if torch.any(tokens < 0) or torch.any(tokens >= VOCAB_SIZE):
            raise ValueError("Token ID outside the byte vocabulary")
        length = tokens.shape[1]
        causal = torch.ones(length, length, dtype=torch.bool, device=tokens.device).triu(1)
        positions = torch.arange(length, device=tokens.device)
        hidden = self.emb(tokens) + self.pos(positions)
        hidden = self.blocks(hidden, mask=causal, is_causal=True)
        return self.head(self.norm(hidden))


def _document_spans(stream: list[int] | torch.Tensor) -> list[tuple[int, int]]:
    """Return complete [BOS, ..., EOS] spans, or empty for a generic token stream."""
    values = stream.tolist() if isinstance(stream, torch.Tensor) else stream
    spans: list[tuple[int, int]] = []
    start: int | None = None
    contains_bos = False
    contains_eos = False
    for index, token in enumerate(values):
        if token == BOS:
            contains_bos = True
            if start is not None:
                raise ValueError("Document stream contains a BOS before the preceding EOS")
            start = index
        elif token == EOS:
            contains_eos = True
            if start is None:
                raise ValueError("Document stream contains an EOS without a preceding BOS")
            spans.append((start, index + 1))
            start = None
    if not contains_bos and not contains_eos:
        return []
    if not contains_bos or not contains_eos or start is not None or not spans:
        raise ValueError("Document stream must contain complete BOS/EOS pairs")
    return spans


def sample_batch(
    stream: list[int] | torch.Tensor,
    batch_size: int,
    context: int,
    generator: torch.Generator,
    document_spans: list[tuple[int, int]] | None = None,
    document_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(context) is not int or context < 1:
        raise ValueError("context must be a positive integer")
    source = stream if isinstance(stream, torch.Tensor) else torch.tensor(stream, dtype=torch.long)
    if source.dtype != torch.long or source.ndim != 1:
        raise ValueError("Training stream must be a one-dimensional int64 sequence")
    spans = document_spans if document_spans is not None else _document_spans(source)
    if spans:
        # Precompute these immutable spans/weights once before the training loop.
        if document_weights is None:
            weights = torch.tensor(
                [max(1, end - start - context) for start, end in spans],
                dtype=torch.float64,
            )
        else:
            if (document_weights.ndim != 1 or len(document_weights) != len(spans)
                    or document_weights.dtype not in (torch.float32, torch.float64)
                    or torch.any(document_weights <= 0)):
                raise ValueError("document_weights must be positive and match document_spans")
            weights = document_weights
        selected = torch.multinomial(
            weights,
            num_samples=batch_size,
            replacement=True,
            generator=generator,
        )
        windows = []
        for document_index in selected.tolist():
            document_start, document_end = spans[document_index]
            document = source[document_start:document_end]
            final_start = max(0, len(document) - context - 1)
            start = int(torch.randint(
                low=0,
                high=final_start + 1,
                size=(1,),
                generator=generator,
            ).item())
            window = document[start:start + context + 1]
            if len(window) < context + 1:
                padded = torch.full((context + 1,), PAD, dtype=torch.long)
                padded[:len(window)] = window
                window = padded
            windows.append(window)
        batch = torch.stack(windows)
    elif document_weights is not None:
        raise ValueError("document_weights require a document_spans index")
    else:
        # Generic flat streams need one full window; document streams can pad.
        if len(source) < context + 1:
            raise ValueError("Token stream does not contain enough tokens for a training window")
        # Retain generic flat-stream support for small model/sampler fixtures.
        starts = torch.randint(
            low=0,
            high=len(stream) - context,
            size=(batch_size,),
            generator=generator,
        )
        offsets = torch.arange(context + 1, dtype=torch.long)
        batch = source[starts[:, None] + offsets[None, :]]

    inputs = batch[:, :-1]
    targets = batch[:, 1:].clone()
    # EOS terminates one document; the following BOS begins another.
    # BOS is structural and generation forbids it, so do not train EOS -> BOS.
    targets.masked_fill_(inputs == EOS, PAD)
    return inputs, targets


@torch.no_grad()
def evaluate_loss(model: Model, stream: list[int], batch_size: int = 8) -> dict[str, Any]:
    """Score each next-token target once with overlapping, bounded context windows."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Evaluation batch_size must be a positive integer")
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    context = model.context
    # Overlap blocks so newly-scored tokens retain most of the model's available
    # history. A non-overlapping context-sized stride reset usable history to one
    # token at every block boundary and biased validation loss.
    stride = max(1, context // 4)
    pending_inputs: list[torch.Tensor] = []
    pending_targets: list[torch.Tensor] = []

    def score_windows(inputs: list[torch.Tensor], targets: list[torch.Tensor]) -> None:
        nonlocal total_loss, total_tokens
        x = torch.stack(inputs)
        y = torch.stack(targets)
        logits = model(x)
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE),
            y.reshape(-1),
            ignore_index=PAD,
            reduction="sum",
        )
        total_loss += float(loss.item())
        total_tokens += int((y != PAD).sum().item())

    try:
        data = torch.tensor(stream, dtype=torch.long)
        spans = _document_spans(data)
        segments = [data[start:end] for start, end in spans] if spans else [data]
        for segment in segments:
            scored_through = 0
            final_target = len(segment) - 1
            for start in range(0, final_target, stride):
                if scored_through >= final_target:
                    break
                window = segment[start:start + context + 1]
                if len(window) < 2:
                    continue
                x = window[:-1].clone()
                y = window[1:].clone()

                # Earlier overlapping windows already scored targets through
                # the previous endpoint. Mask those labels so each byte is counted once.
                already_scored = max(0, min(len(y), scored_through - start))
                if already_scored:
                    y[:already_scored] = PAD
                y.masked_fill_(x == EOS, PAD)

                if len(x) < context:
                    padding = context - len(x)
                    x = torch.nn.functional.pad(x, (0, padding), value=PAD)
                    y = torch.nn.functional.pad(y, (0, padding), value=PAD)

                pending_inputs.append(x)
                pending_targets.append(y)
                scored_through = max(scored_through, start + len(window) - 1)
                if len(pending_inputs) == batch_size:
                    score_windows(pending_inputs, pending_targets)
                    pending_inputs = []
                    pending_targets = []

        if pending_inputs:
            score_windows(pending_inputs, pending_targets)
        if total_tokens == 0:
            raise ValueError("Validation stream produced no scored tokens")
        mean_loss = total_loss / total_tokens
        return {
            "loss": mean_loss,
            "perplexity": math.exp(min(mean_loss, 20.0)),
            "tokens": total_tokens,
            "context_policy": EVALUATION_CONTEXT_POLICY,
            "context_stride_tokens": stride,
        }
    finally:
        model.train(was_training)


def _mask_structural_generation_logits(logits: torch.Tensor) -> torch.Tensor:
    """Return float logits over generation-legal tokens without mutating model output."""
    if logits.ndim < 1 or logits.shape[-1] != VOCAB_SIZE:
        raise ValueError("Generation logits must cover the complete Nano vocabulary")
    masked = logits.float().clone()
    masked[..., PAD] = -torch.inf
    masked[..., BOS] = -torch.inf
    return masked


@torch.no_grad()
def eos_boundary_metrics(model: Model, records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare EOS probability on the generation-legal vocabulary at real and internal boundaries."""
    was_training = model.training
    model.eval()
    boundary_probs = []
    internal_probs = []
    try:
        for record in records:
            encoded = encode_document(record["text"])
            if len(encoded) < 5:
                continue

            boundary_prefix = encoded[:-1][-model.context:]
            boundary_input = torch.tensor([boundary_prefix], dtype=torch.long)
            boundary_logits = _mask_structural_generation_logits(model(boundary_input)[0, -1])
            boundary_probs.append(float(torch.softmax(boundary_logits, dim=-1)[EOS].item()))

            internal_target_index = max(2, min(len(encoded) - 3, len(encoded) // 2))
            internal_prefix = encoded[:internal_target_index + 1][-model.context:]
            internal_input = torch.tensor([internal_prefix], dtype=torch.long)
            internal_logits = _mask_structural_generation_logits(model(internal_input)[0, -1])
            internal_probs.append(float(torch.softmax(internal_logits, dim=-1)[EOS].item()))

        if not boundary_probs:
            raise ValueError("No validation documents were long enough for EOS calibration")
        return {
            "probability_policy": EOS_BOUNDARY_METRIC_POLICY,
            "documents": len(boundary_probs),
            "mean_eos_probability_at_document_end": sum(boundary_probs) / len(boundary_probs),
            "mean_eos_probability_at_internal_position": sum(internal_probs) / len(internal_probs),
            "end_probability_exceeds_internal_fraction": sum(
                end > inner for end, inner in zip(boundary_probs, internal_probs)
            ) / len(boundary_probs),
        }
    finally:
        model.train(was_training)


@torch.no_grad()
def generate(
    model: Model,
    prompt: str,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_k: int | None = 40,
    seed: int = 42,
) -> str:
    """Generate UTF-8 text from a prompt using byte-level autoregressive decoding."""
    if not isinstance(prompt, str):
        raise TypeError("Prompt must be a string")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if top_k is not None and (type(top_k) is not int or not 1 <= top_k <= VOCAB_SIZE):
        raise ValueError("top_k must be between 1 and the vocabulary size")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")

    tokens = [BOS, *prompt.encode("utf-8")]
    if len(tokens) > model.context:
        tokens = tokens[-model.context:]
    generated: list[int] = []
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            context = torch.tensor([tokens[-model.context:]], dtype=torch.long)
            logits = _mask_structural_generation_logits(model(context)[0, -1])
            if temperature == 0:
                next_token = int(torch.argmax(logits).item())
            else:
                logits = logits / temperature
                if top_k is not None and top_k < VOCAB_SIZE:
                    threshold = torch.topk(logits, top_k).values[-1]
                    logits[logits < threshold] = -torch.inf
                probabilities = torch.softmax(logits, dim=-1)
                next_token = int(torch.multinomial(probabilities, 1, generator=generator).item())
            if next_token == EOS:
                break
            if next_token < 256:
                generated.append(next_token)
            tokens.append(next_token)
    finally:
        model.train(was_training)

    return bytes(generated).decode("utf-8", errors="replace")


def learning_rate(step: int, total_steps: int, base_lr: float, warmup_steps: int) -> float:
    if total_steps < 1 or step < 0 or step >= total_steps:
        raise ValueError("Invalid scheduler step")
    if step < warmup_steps:
        return base_lr * float(step + 1) / max(1, warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, (step - warmup_steps) / decay_steps)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def _atomic_json_write(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def _atomic_safetensors_save(value: dict[str, torch.Tensor], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        save_file(value, temp_name)
        with open(temp_name, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def _atomic_torch_save(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def _prepared_dataset_activity_lock(function: Any) -> Any:
    """Serialize training and final evaluation against one prepared corpus."""
    @wraps(function)
    def wrapped(prepared_dir: Path, *args: Any, **kwargs: Any) -> Any:
        prepared_dir = require_path_outside_repository(prepared_dir, "Prepared corpus")
        if not prepared_dir.is_dir():
            raise TrainingArtifactError("Prepared dataset directory does not exist")
        lock_path = prepared_dir / FINAL_EVALUATION_ACTIVITY_LOCK
        try:
            _create_exclusive_json(
                lock_path,
                {
                    "schema_version": 1,
                    "operation": function.__name__,
                    "status": "active",
                },
            )
        except FileExistsError as exc:
            raise TrainingArtifactError(
                "Another training or final-evaluation operation is active for this prepared corpus"
            ) from exc
        try:
            return function(prepared_dir, *args, **kwargs)
        finally:
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass

    return wrapped


def _preserve_torch_runtime_state(function: Any) -> Any:
    """Keep this CPU trainer from mutating its caller's global PyTorch state."""
    @wraps(function)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        threads = torch.get_num_threads()
        deterministic = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        rng_state = torch.random.get_rng_state()
        try:
            return function(*args, **kwargs)
        finally:
            torch.set_num_threads(threads)
            torch.random.set_rng_state(rng_state)
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)

    return wrapped


@_preserve_torch_runtime_state
@_prepared_dataset_activity_lock
def train(
    prepared_dir: Path,
    output_dir: Path,
    config: dict[str, int] | None = None,
    steps: int = 1000,
    seed: int = 42,
    batch_size: int = 8,
    grad_accum: int = 2,
    learning_rate_value: float = 3e-4,
    warmup_steps: int = 100,
    save_every: int = 100,
    resume: bool = False,
    trusted_reviewer_keys_path: Path | None = None,
) -> dict[str, Any]:
    output_dir = require_path_outside_repository(
        output_dir, "Nano training output", must_exist=False
    )
    integer_parameters = {
        "steps": steps,
        "seed": seed,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "warmup_steps": warmup_steps,
        "save_every": save_every,
    }
    if any(type(value) is not int for value in integer_parameters.values()):
        raise ValueError("Training steps, seed, batch size, accumulation, warmup and save interval must be integers")
    if steps < 1 or batch_size < 1 or grad_accum < 1 or save_every < 1:
        raise ValueError("Training steps, batch size, accumulation and save interval must be positive")
    if warmup_steps < 0:
        raise ValueError("Warmup steps must be nonnegative")
    if (isinstance(learning_rate_value, bool)
            or not isinstance(learning_rate_value, (int, float))
            or not math.isfinite(float(learning_rate_value))
            or learning_rate_value <= 0):
        raise ValueError("Learning rate must be finite and positive")
    learning_rate_value = float(learning_rate_value)
    effective_warmup = min(warmup_steps, max(1, steps // 10))
    if config is not None and not isinstance(config, dict):
        raise ValueError("Model config must be a dictionary")
    config = config or {"width": 128, "layers": 4, "heads": 4, "context": 256}
    if not set(config).issubset({"width", "layers", "heads", "context"}):
        raise ValueError("Model config contains unsupported keys")
    if any(type(value) is not int for value in config.values()):
        raise ValueError("Model config values must be integers")
    if ((prepared_dir / FINAL_EVALUATION_LOCK).exists() or
            (prepared_dir / FINAL_EVALUATION_REPORT).exists()):
        raise TrainingArtifactError(
            "This prepared dataset's final-test split has been opened; training is permanently blocked"
        )
    corpus_approval = verify_independent_corpus_approval(prepared_dir, trusted_reviewer_keys_path)
    manifest, train_rows, validation_rows = load_prepared_dataset(prepared_dir)
    if sha256_file(prepared_dir / "manifest.json") != corpus_approval["prepared_manifest_sha256"]:
        raise TrainingArtifactError("Prepared corpus manifest changed after independent approval verification")
    fingerprint = sha256_bytes(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    train_stream = torch.tensor(build_stream(train_rows, seed=seed), dtype=torch.long)
    train_document_spans = _document_spans(train_stream)
    if not train_document_spans:
        raise TrainingArtifactError("Training corpus did not produce valid document boundaries")
    train_document_weights = torch.tensor(
        [max(1, end - start - config["context"]) for start, end in train_document_spans],
        dtype=torch.float64,
    )
    validation_stream = build_stream(validation_rows)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    training_parameters = {
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "learning_rate": learning_rate_value,
        "warmup_steps": warmup_steps,
        "effective_warmup_steps": effective_warmup,
        "save_every": save_every,
        "optimizer": "AdamW",
        "weight_decay": 0.1,
        "gradient_clip_norm": 1.0,
        "learning_rate_schedule": "linear_warmup_cosine_decay_10pct_floor_v1",
        "loss_function": "cross_entropy_ignore_pad_document_isolated_v2",
        "target_masking": "ignore_eos_to_bos_boundary_v1",
        "document_boundary_policy": "isolate_context_per_document_v1",
        "batch_sampling": "uniform_document_window_v2",
        "initialization_policy": INITIALIZATION_POLICY,
        "evaluation_context_policy": EVALUATION_CONTEXT_POLICY,
        "corpus_approval_sha256": corpus_approval["sha256"],
    }
    model = Model(**config)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate_value,
        weight_decay=training_parameters["weight_decay"],
    )
    start_step = 0
    initial_validation: dict[str, Any] | None = None
    last_loss = float("nan")
    checkpoint_path = output_dir / "training-state.pt"

    if output_dir.exists() and any(output_dir.iterdir()) and not resume:
        raise FileExistsError("Output directory is not empty; use --resume or a new path")
    output_dir.mkdir(parents=True, exist_ok=True)

    if resume:
        if not checkpoint_path.is_file():
            raise TrainingArtifactError("No trusted training-state.pt checkpoint exists to resume")
        try:
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise TrainingArtifactError("Training checkpoint is unreadable or corrupt") from exc
        if not isinstance(state, dict):
            raise TrainingArtifactError("Training checkpoint must contain a state dictionary")
        stored_integrity = state.get("integrity_sha256")
        try:
            computed_integrity = checkpoint_integrity_sha256(state)
        except Exception as exc:
            raise TrainingArtifactError("Training checkpoint structure is invalid") from exc
        if (not isinstance(stored_integrity, str)
                or not re.fullmatch(r"[0-9a-f]{64}", stored_integrity)
                or computed_integrity != stored_integrity):
            raise TrainingArtifactError("Training checkpoint content-integrity check failed")
        if state.get("dataset_fingerprint") != fingerprint:
            raise TrainingArtifactError("Resume dataset fingerprint differs from prepared corpus")
        if state.get("config") != config or state.get("seed") != seed:
            raise TrainingArtifactError("Resume model config or seed differs")
        if state.get("target_steps") != steps:
            raise TrainingArtifactError("Resume must use the original target step count")
        if state.get("training_parameters") != training_parameters:
            raise TrainingArtifactError("Resume training hyperparameters differ from the original run")
        if state.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
            raise TrainingArtifactError("Unsupported training checkpoint schema")
        if type(state.get("step")) is not int or not 0 <= state["step"] <= steps:
            raise TrainingArtifactError("Checkpoint step is outside the requested training range")
        start_step = state["step"]
        initial_validation = state.get("initial_validation")
        last_loss = float(state.get("last_training_loss", float("nan")))
        if not isinstance(initial_validation, dict) or not math.isfinite(last_loss):
            raise TrainingArtifactError("Checkpoint is missing its original validation or loss state")
        try:
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            generator.set_state(state["batch_rng_state"])
        except Exception as exc:
            raise TrainingArtifactError("Training checkpoint model, optimizer or RNG state is invalid") from exc

    if initial_validation is None:
        initial_validation = evaluate_loss(model, validation_stream)
    model.train()
    total_steps = steps

    for step in range(start_step, total_steps):
        current_lr = learning_rate(step, total_steps, learning_rate_value, effective_warmup)
        for group in optimizer.param_groups:
            group["lr"] = current_lr
        optimizer.zero_grad(set_to_none=True)
        accumulated = 0.0
        for _ in range(grad_accum):
            x, y = sample_batch(
                train_stream,
                batch_size,
                model.context,
                generator,
                document_spans=train_document_spans,
                document_weights=train_document_weights,
            )
            loss = nn.functional.cross_entropy(
                model(x).reshape(-1, VOCAB_SIZE),
                y.reshape(-1),
                ignore_index=PAD,
            )
            (loss / grad_accum).backward()
            accumulated += float(loss.detach().item()) / grad_accum
        nn.utils.clip_grad_norm_(model.parameters(), training_parameters["gradient_clip_norm"])
        optimizer.step()
        last_loss = accumulated
        completed = step + 1

        if completed % save_every == 0 or completed == total_steps:
            checkpoint_state = {
                "schema_version": CHECKPOINT_SCHEMA_VERSION,
                "config": config,
                "seed": seed,
                "step": completed,
                "target_steps": total_steps,
                "training_parameters": training_parameters,
                "dataset_fingerprint": fingerprint,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "batch_rng_state": generator.get_state(),
                "initial_validation": initial_validation,
                "last_training_loss": last_loss,
            }
            checkpoint_state["integrity_sha256"] = checkpoint_integrity_sha256(checkpoint_state)
            _atomic_torch_save(checkpoint_state, checkpoint_path)

    final_validation = evaluate_loss(model, validation_stream)
    boundary = eos_boundary_metrics(model, validation_rows)
    weights_path = output_dir / "nano-text-v1.safetensors"
    # Tied token embedding/output weights share storage; safetensors requires
    # independent storage for each serialized tensor key.
    export_state = {
        key: value.detach().cpu().clone().contiguous()
        for key, value in model.state_dict().items()
    }
    _atomic_safetensors_save(export_state, weights_path)
    report = {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "model": "otl-nano-text-v1-experimental",
        "evaluation_context_policy": EVALUATION_CONTEXT_POLICY,
        "validation_context_policy": EVALUATION_CONTEXT_POLICY,
        "config": config,
        "seed": seed,
        "steps": total_steps,
        "training_parameters": training_parameters,
        "effective_warmup_steps": effective_warmup,
        "resumed_from": start_step,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "prepared_manifest_sha256": corpus_approval["prepared_manifest_sha256"],
        "input_corpus_sha256": corpus_approval["input_corpus_sha256"],
        "corpus_approval": corpus_approval["document"],
        "corpus_approval_sha256": corpus_approval["sha256"],
        "dataset_fingerprint": fingerprint,
        "training_documents": len(train_rows),
        "validation_documents": len(validation_rows),
        "corpus_documents": manifest["documents"],
        "corpus_source_groups": manifest["source_groups"],
        "corpus_licenses": sorted(manifest["licenses"]),
        "corpus_jurisdictions": sorted(manifest["jurisdictions"]),
        "training_source_groups": manifest["splits"]["train.jsonl"]["source_groups"],
        "validation_source_groups": manifest["splits"]["validation.jsonl"]["source_groups"],
        "initial_validation": initial_validation,
        "final_validation": final_validation,
        "final_validation_eos_boundary": boundary,
        "last_training_loss": last_loss,
        "final_test_loaded": False,
        "final_test_scored": False,
        "trained_on_final_test": False,
        "files": {
            weights_path.name: {"bytes": weights_path.stat().st_size, "sha256": sha256_file(weights_path)},
            checkpoint_path.name: {"bytes": checkpoint_path.stat().st_size, "sha256": sha256_file(checkpoint_path)},
        },
        "production_ready": False,
        "qualification_status": "experimental_unqualified",
    }
    _atomic_json_write(report, output_dir / "manifest.json")
    return report


@_preserve_torch_runtime_state
def load_weights(
    path: Path,
    config: dict[str, int],
    trusted_reviewer_keys_path: Path | None = None,
) -> Model:
    """Check adjacent run-manifest consistency and weight SHA-256 before loading."""
    path = require_path_outside_repository(path, "Nano model weights")
    manifest_path = path.parent / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrainingArtifactError("Nano run manifest is missing or invalid") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != RUN_MANIFEST_SCHEMA_VERSION:
        raise TrainingArtifactError("Unsupported Nano run-manifest schema")
    training_parameters = manifest.get("training_parameters")
    if (not isinstance(training_parameters, dict)
            or manifest.get("evaluation_context_policy") != EVALUATION_CONTEXT_POLICY
            or manifest.get("validation_context_policy") != EVALUATION_CONTEXT_POLICY
            or training_parameters.get("evaluation_context_policy") != EVALUATION_CONTEXT_POLICY):
        raise TrainingArtifactError("Nano run manifest has a missing or stale validation context policy")
    if training_parameters.get("initialization_policy") != INITIALIZATION_POLICY:
        raise TrainingArtifactError("Nano run manifest has a missing or unsupported initialization policy")
    if manifest.get("model") != "otl-nano-text-v1-experimental":
        raise TrainingArtifactError("Run manifest does not describe this Nano model family")
    if manifest.get("production_ready") is not False or manifest.get("qualification_status") != "experimental_unqualified":
        raise TrainingArtifactError("Run manifest does not carry the expected experimental qualification state")
    if manifest.get("config") != config:
        raise TrainingArtifactError("Requested model configuration differs from the run manifest")
    verify_embedded_run_approval(manifest, trusted_reviewer_keys_path)

    file_record = manifest.get("files", {}).get(path.name) if isinstance(manifest.get("files"), dict) else None
    if not isinstance(file_record, dict):
        raise TrainingArtifactError("Run manifest does not inventory the requested weights file")
    try:
        actual_bytes = path.stat().st_size
        actual_sha256 = sha256_file(path)
    except OSError as exc:
        raise TrainingArtifactError("Nano model weights are missing or unreadable") from exc
    if type(file_record.get("bytes")) is not int or file_record["bytes"] != actual_bytes:
        raise TrainingArtifactError("Nano model weights byte count differs from the run manifest")
    if file_record.get("sha256") != actual_sha256:
        raise TrainingArtifactError("Nano model weights SHA-256 differs from the run manifest")

    try:
        model = Model(**config)
        raw = load_file(str(path))
        model.load_state_dict(raw)
    except Exception as exc:
        raise TrainingArtifactError("Nano model weights are invalid for the declared configuration") from exc
    return model.eval()


def _create_exclusive_json(path: Path, value: dict[str, Any]) -> None:
    """Create a one-use evaluation reservation without replacing an existing one."""
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


@_prepared_dataset_activity_lock
def evaluate_final_test(
    prepared_dir: Path,
    weights_path: Path,
    batch_size: int = 8,
    trusted_reviewer_keys_path: Path | None = None,
) -> dict[str, Any]:
    """Open and score a prepared corpus's held-out final-test split exactly once."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Evaluation batch_size must be a positive integer")
    prepared_dir = require_path_outside_repository(prepared_dir, "Prepared corpus")
    weights_path = require_path_outside_repository(weights_path, "Nano model weights")

    lock_path = prepared_dir / FINAL_EVALUATION_LOCK
    report_path = prepared_dir / FINAL_EVALUATION_REPORT
    if lock_path.exists() or report_path.exists():
        raise TrainingArtifactError("Final-test evaluation has already been reserved or completed")

    corpus_approval = verify_independent_corpus_approval(prepared_dir, trusted_reviewer_keys_path)
    prepared_manifest, train_rows, validation_rows = load_prepared_dataset(prepared_dir)
    prepared_manifest_path = prepared_dir / "manifest.json"
    prepared_manifest_sha256 = sha256_file(prepared_manifest_path)
    if prepared_manifest_sha256 != corpus_approval["prepared_manifest_sha256"]:
        raise TrainingArtifactError("Prepared corpus manifest changed after independent approval verification")
    dataset_fingerprint = sha256_bytes(
        json.dumps(prepared_manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )

    run_manifest_path = weights_path.parent / "manifest.json"
    try:
        run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrainingArtifactError("Candidate run manifest is missing or invalid") from exc
    if not isinstance(run_manifest, dict):
        raise TrainingArtifactError("Candidate run manifest must be a JSON object")
    if run_manifest.get("schema_version") != RUN_MANIFEST_SCHEMA_VERSION:
        raise TrainingArtifactError("Candidate run manifest uses an unsupported schema")
    training_parameters = run_manifest.get("training_parameters")
    if (not isinstance(training_parameters, dict)
            or run_manifest.get("evaluation_context_policy") != EVALUATION_CONTEXT_POLICY
            or run_manifest.get("validation_context_policy") != EVALUATION_CONTEXT_POLICY
            or training_parameters.get("evaluation_context_policy") != EVALUATION_CONTEXT_POLICY):
        raise TrainingArtifactError("Candidate validation context policy is missing or stale")
    if run_manifest.get("dataset_fingerprint") != dataset_fingerprint:
        raise TrainingArtifactError("Candidate was not trained on this exact prepared corpus")
    if run_manifest.get("prepared_manifest_sha256") != prepared_manifest_sha256:
        raise TrainingArtifactError("Candidate training manifest hash differs from this prepared corpus")
    if run_manifest.get("corpus_approval_sha256") != corpus_approval["sha256"]:
        raise TrainingArtifactError("Candidate was trained under a different independent corpus approval")
    verify_embedded_run_approval(run_manifest, trusted_reviewer_keys_path)
    if run_manifest.get("production_ready") is not False or run_manifest.get("qualification_status") != "experimental_unqualified":
        raise TrainingArtifactError("Candidate run is missing the expected experimental qualification state")
    config = run_manifest.get("config")
    if not isinstance(config, dict) or set(config) != {"width", "layers", "heads", "context"}:
        raise TrainingArtifactError("Candidate run manifest is missing its complete model configuration")
    if type(run_manifest.get("steps")) is not int or run_manifest["steps"] < 1:
        raise TrainingArtifactError("Candidate run manifest has an invalid training step count")
    if type(run_manifest.get("seed")) is not int:
        raise TrainingArtifactError("Candidate run manifest has an invalid seed")
    if run_manifest.get("training_documents") != len(train_rows):
        raise TrainingArtifactError("Candidate training document count differs from the prepared corpus")
    if run_manifest.get("validation_documents") != len(validation_rows):
        raise TrainingArtifactError("Candidate validation document count differs from the prepared corpus")
    groups_by_split = prepared_manifest["groups_by_split"]
    if run_manifest.get("training_source_groups") != len(groups_by_split["train"]):
        raise TrainingArtifactError("Candidate training source-group count differs from the prepared corpus")
    if run_manifest.get("validation_source_groups") != len(groups_by_split["validation"]):
        raise TrainingArtifactError("Candidate validation source-group count differs from the prepared corpus")

    model = load_weights(weights_path, config, trusted_reviewer_keys_path)
    files = run_manifest.get("files")
    weight_record = files.get(weights_path.name) if isinstance(files, dict) else None
    if not isinstance(weight_record, dict):
        raise TrainingArtifactError("Candidate run manifest does not inventory the requested weights")
    candidate_manifest_sha256 = sha256_file(run_manifest_path)
    lock_record = {
        "schema_version": 1,
        "policy": FINAL_EVALUATION_POLICY,
        "status": "started",
        "prepared_manifest_sha256": prepared_manifest_sha256,
        "final_test_sha256": prepared_manifest["splits"]["final_test.jsonl"]["sha256"],
        "candidate_manifest_sha256": candidate_manifest_sha256,
        "candidate_weights_sha256": weight_record["sha256"],
        "dataset_fingerprint": dataset_fingerprint,
        "training_updates_during_evaluation": 0,
    }
    try:
        _create_exclusive_json(lock_path, lock_record)
    except FileExistsError as exc:
        raise TrainingArtifactError("Another final-test evaluation has already reserved this dataset") from exc

    try:
        final_path = prepared_dir / "final_test.jsonl"
        try:
            final_bytes = final_path.read_bytes()
        except OSError as exc:
            raise TrainingArtifactError("Final-test split is missing or unreadable") from exc
        if sha256_bytes(final_bytes) != prepared_manifest["splits"]["final_test.jsonl"]["sha256"]:
            raise TrainingArtifactError("Final-test split changed after integrity preflight")
        try:
            final_text = final_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise TrainingArtifactError("Final-test split is not valid UTF-8") from exc

        raw_final_rows: list[dict[str, Any]] = []
        for line_number, line in enumerate(final_text.splitlines(), 1):
            try:
                raw_final_rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise TrainingArtifactError(
                    f"Invalid JSON in final_test.jsonl:{line_number}"
                ) from exc

        try:
            final_rows = validate_records(raw_final_rows, minimum_documents=1)
        except DataAdmissionError as exc:
            raise TrainingArtifactError(f"Final-test provenance or license validation failed: {exc}") from exc

        canonical_by_id = {row["doc_id"]: row for row in final_rows}
        for index, row in enumerate(raw_final_rows):
            if not isinstance(row, dict):
                raise TrainingArtifactError(f"Invalid final-test document at row {index}")
            canonical = canonical_by_id.get(row.get("doc_id"))
            if canonical is None or row != canonical:
                raise TrainingArtifactError(
                    f"Final-test document is not in canonical sanitized form: {row.get('doc_id', index)}"
                )

        final_metadata = prepared_manifest["splits"]["final_test.jsonl"]
        expected_groups = set(groups_by_split["final_test"])
        final_groups = {row["source_group"] for row in final_rows}
        if len(final_rows) != final_metadata["documents"]:
            raise TrainingArtifactError("Final-test document count differs from the prepared manifest")
        if len(final_groups) != final_metadata["source_groups"] or final_groups != expected_groups:
            raise TrainingArtifactError("Final-test source groups differ from the prepared manifest")

        prior_ids = {row["doc_id"] for row in train_rows + validation_rows}
        prior_text_hashes = {row["normalized_sha256"] for row in train_rows + validation_rows}
        prior_groups = set(groups_by_split["train"]) | set(groups_by_split["validation"])
        final_ids = {row["doc_id"] for row in final_rows}
        final_text_hashes = {row["normalized_sha256"] for row in final_rows}
        if final_ids & prior_ids:
            raise TrainingArtifactError("Final-test document IDs overlap training or validation")
        if final_text_hashes & prior_text_hashes:
            raise TrainingArtifactError("Final-test text overlaps training or validation")
        if final_groups & prior_groups:
            raise TrainingArtifactError("Final-test source groups overlap training or validation")

        final_metrics = evaluate_loss(model, build_stream(final_rows), batch_size=batch_size)
        eos_metrics = eos_boundary_metrics(model, final_rows)
        report = {
            "schema_version": 2,
            "evaluation_protocol": FINAL_EVALUATION_POLICY,
            "evaluation_context_policy": EVALUATION_CONTEXT_POLICY,
            "qualification_status": "experimental_unqualified",
            "candidate": {
                "model": run_manifest["model"],
                "config": config,
                "seed": run_manifest["seed"],
                "steps": run_manifest["steps"],
                "run_manifest_sha256": candidate_manifest_sha256,
                "weights_sha256": weight_record["sha256"],
            },
            "evaluation": {
                "prepared_manifest_sha256": prepared_manifest_sha256,
                "final_test_sha256": final_metadata["sha256"],
                "documents": len(final_rows),
                "source_groups": len(final_groups),
                "loss": final_metrics["loss"],
                "perplexity": final_metrics["perplexity"],
                "scored_tokens": final_metrics["tokens"],
                "context_policy": final_metrics["context_policy"],
                "context_stride_tokens": final_metrics["context_stride_tokens"],
                "eos_boundary": eos_metrics,
            },
            "controls": {
                "final_test_loaded": True,
                "final_test_scored": True,
                "training_updates": 0,
                "raw_text_retained": False,
                "production_approved": False,
            },
        }
        _atomic_json_write(report, report_path)
        lock_record["status"] = "completed"
        lock_record["report_sha256"] = sha256_file(report_path)
        _atomic_json_write(lock_record, lock_path)
        return report
    except Exception as exc:
        lock_record["status"] = "incomplete"
        lock_record["failure_type"] = type(exc).__name__
        try:
            _atomic_json_write(lock_record, lock_path)
        except OSError:
            pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare_parser = sub.add_parser("prepare")
    prepare_parser.add_argument("--input", type=Path, required=True)
    prepare_parser.add_argument("--out", type=Path, required=True)
    prepare_parser.add_argument("--seed", type=int, default=5301)
    review_packet_parser = sub.add_parser(
        "review-packet",
        help="Export a text-free, unsigned rights/provenance inventory for an independent reviewer",
    )
    review_packet_parser.add_argument("--input", type=Path, required=True)
    review_packet_parser.add_argument("--prepared", type=Path, required=True)
    review_packet_parser.add_argument("--out", type=Path, required=True)
    verify_review_packet_parser = sub.add_parser(
        "verify-review-packet",
        help="Verify review-packet integrity and confirm it remains unsigned and text-free",
    )
    verify_review_packet_parser.add_argument("--packet", type=Path, required=True)
    verify_review_packet_parser.add_argument(
        "--expected-sha256",
        required=True,
        help="Fingerprint received separately through an authenticated channel",
    )
    train_parser = sub.add_parser("train")
    train_parser.add_argument("--prepared", type=Path, required=True)
    train_parser.add_argument("--out", type=Path, required=True)
    train_parser.add_argument("--steps", type=int, default=1000)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--width", type=int, default=128)
    train_parser.add_argument("--layers", type=int, default=4)
    train_parser.add_argument("--heads", type=int, default=4)
    train_parser.add_argument("--context", type=int, default=256)
    train_parser.add_argument("--batch-size", type=int, default=8)
    train_parser.add_argument("--grad-accum", type=int, default=2)
    train_parser.add_argument("--learning-rate", type=float, default=3e-4)
    train_parser.add_argument("--warmup-steps", type=int, default=100)
    train_parser.add_argument("--save-every", type=int, default=100)
    train_parser.add_argument("--resume", action="store_true")
    train_parser.add_argument("--trusted-reviewer-keys", type=Path, required=True)
    evaluate_parser = sub.add_parser("evaluate-final")
    evaluate_parser.add_argument("--prepared", type=Path, required=True)
    evaluate_parser.add_argument("--weights", type=Path, required=True)
    evaluate_parser.add_argument("--batch-size", type=int, default=8)
    evaluate_parser.add_argument("--trusted-reviewer-keys", type=Path, required=True)
    generate_parser = sub.add_parser("generate")
    generate_parser.add_argument("--weights", type=Path, required=True)
    generate_parser.add_argument("--prompt", required=True)
    generate_parser.add_argument("--max-new-tokens", type=int, default=128)
    generate_parser.add_argument("--temperature", type=float, default=0.8)
    generate_parser.add_argument("--top-k", type=int, default=40, help="Use 0 to disable top-k filtering")
    generate_parser.add_argument("--seed", type=int, default=42)
    generate_parser.add_argument("--width", type=int, default=128)
    generate_parser.add_argument("--layers", type=int, default=4)
    generate_parser.add_argument("--heads", type=int, default=4)
    generate_parser.add_argument("--context", type=int, default=256)
    generate_parser.add_argument("--trusted-reviewer-keys", type=Path, required=True)
    verify_parser = sub.add_parser("verify-approval")
    verify_parser.add_argument("--prepared", type=Path, required=True)
    verify_parser.add_argument("--trusted-reviewer-keys", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare_dataset(args.input, args.out, args.seed)
    elif args.command == "review-packet":
        result = export_corpus_review_packet(args.input, args.prepared, args.out)
    elif args.command == "verify-review-packet":
        result = verify_corpus_review_packet(args.packet, args.expected_sha256)
    elif args.command == "train":
        result = train(
            args.prepared,
            args.out,
            {"width": args.width, "layers": args.layers, "heads": args.heads, "context": args.context},
            args.steps,
            args.seed,
            args.batch_size,
            args.grad_accum,
            learning_rate_value=args.learning_rate,
            warmup_steps=args.warmup_steps,
            save_every=args.save_every,
            resume=args.resume,
            trusted_reviewer_keys_path=args.trusted_reviewer_keys,
        )
    elif args.command == "evaluate-final":
        result = evaluate_final_test(
            args.prepared,
            args.weights,
            batch_size=args.batch_size,
            trusted_reviewer_keys_path=args.trusted_reviewer_keys,
        )
    elif args.command == "verify-approval":
        approval = verify_independent_corpus_approval(args.prepared, args.trusted_reviewer_keys)
        result = {
            "approval_sha256": approval["sha256"],
            "prepared_manifest_sha256": approval["prepared_manifest_sha256"],
            "input_corpus_sha256": approval["input_corpus_sha256"],
            "reviewer_id": approval["payload"]["reviewer_id"],
            "review_id": approval["payload"]["review_id"],
            "expires_at": approval["payload"]["expires_at"],
            "verified": True,
        }
    else:
        model = load_weights(
            args.weights,
            {"width": args.width, "layers": args.layers, "heads": args.heads, "context": args.context},
            trusted_reviewer_keys_path=args.trusted_reviewer_keys,
        )
        result = generate(
            model,
            args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k or None,
            seed=args.seed,
        )
        print(result, end="", flush=True)
        return 0
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
