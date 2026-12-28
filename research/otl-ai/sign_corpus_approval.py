"""Create a detached Ed25519 approval for an independently reviewed OTL Nano corpus.

Run this offline, as the independent reviewer, after reviewing the exact raw corpus,
source editions, rights evidence, prepared splits and territorial scope. This utility
does not determine whether the material is legally cleared; it records and signs the
reviewer's explicit decision. The private key and trusted public-key registry must
both live outside the repository.
"""
from __future__ import annotations

import argparse
import base64
import getpass
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import nano_text as nano


def _outside_repository(path: Path, label: str) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        raise ValueError(f"{label} path must be absolute")
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"{label} file does not exist or cannot be resolved") from exc
    repository_root = Path(nano.__file__).resolve().parents[2]
    if resolved.is_relative_to(repository_root):
        raise ValueError(f"{label} must be stored outside the repository")
    if not resolved.is_file():
        raise ValueError(f"{label} must be a regular file")
    return resolved


def _load_private_key(path: Path) -> Ed25519PrivateKey:
    key_path = _outside_repository(path, "Reviewer private key")
    key_bytes = key_path.read_bytes()
    try:
        key = serialization.load_pem_private_key(key_bytes, password=None)
    except TypeError:
        password = getpass.getpass("Reviewer private-key passphrase: ").encode("utf-8")
        key = serialization.load_pem_private_key(key_bytes, password=password)
    except (ValueError, OSError) as exc:
        raise ValueError("Reviewer private key is not a valid PEM key") from exc
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError("Reviewer signing key must use Ed25519")
    return key


def _build_payload(
    manifest: dict[str, Any],
    manifest_sha256: str,
    reviewer_id: str,
    reviewer_key_id: str,
    review_id: str,
    edition_scope: str,
    review_summary: str,
    jurisdictions: list[str],
    evidence_urls: list[str],
    expires_days: int,
) -> dict[str, Any]:
    if type(expires_days) is not int or not 1 <= expires_days <= 90:
        raise ValueError("Approval expiry must be between 1 and 90 days")
    normalized_jurisdictions = sorted(set(jurisdictions))
    if (not normalized_jurisdictions
            or any(len(value) not in (2, 3) or not value.isalpha() or value.upper() != value
                   for value in normalized_jurisdictions)):
        raise ValueError("Provide one or more uppercase ISO-style jurisdiction codes")
    required_jurisdictions = set(manifest.get("jurisdictions", []))
    if set(normalized_jurisdictions) != required_jurisdictions:
        missing = ", ".join(sorted(required_jurisdictions - set(normalized_jurisdictions)))
        unexpected = ", ".join(sorted(set(normalized_jurisdictions) - required_jurisdictions))
        raise ValueError(
            "Reviewer jurisdiction scope must exactly match source-record scope; "
            f"missing: {missing or 'none'}; unexpected: {unexpected or 'none'}"
        )
    normalized_evidence = sorted(set(evidence_urls))
    if not normalized_evidence or any(not nano._https_url(value) for value in normalized_evidence):
        raise ValueError("Provide one or more unique HTTPS evidence URLs")
    if not reviewer_id.strip() or not reviewer_key_id.strip() or not review_id.strip():
        raise ValueError("Reviewer and review identifiers are required")
    if not edition_scope.strip() or len(edition_scope) > 2000:
        raise ValueError("Edition scope must be nonempty and at most 2,000 characters")
    if not review_summary.strip() or len(review_summary) > 4000:
        raise ValueError("Review summary must be nonempty and at most 4,000 characters")

    issued_at = datetime.now(timezone.utc)
    return {
        "decision": "cleared_for_training",
        "prepared_manifest_sha256": manifest_sha256,
        "input_corpus_sha256": manifest["input_corpus_sha256"],
        "review_id": review_id.strip(),
        "reviewer_id": reviewer_id.strip(),
        "reviewer_key_id": reviewer_key_id.strip(),
        "independent_review": True,
        "conflict_of_interest": False,
        "documents": manifest["documents"],
        "source_groups": manifest["source_groups"],
        "licenses": sorted(manifest["licenses"]),
        "jurisdictions": normalized_jurisdictions,
        "edition_scope": edition_scope.strip(),
        "review_summary": review_summary.strip(),
        "evidence_urls": normalized_evidence,
        "issued_at": issued_at.isoformat(),
        "expires_at": (issued_at + timedelta(days=expires_days)).isoformat(),
    }


def create_approval(
    prepared_dir: Path,
    raw_input_corpus_path: Path,
    private_key_path: Path,
    trusted_reviewer_keys_path: Path,
    reviewer_id: str,
    reviewer_key_id: str,
    review_id: str,
    edition_scope: str,
    review_summary: str,
    jurisdictions: list[str],
    evidence_urls: list[str],
    expires_days: int = 30,
) -> dict[str, Any]:
    prepared_dir = nano.require_path_outside_repository(prepared_dir, "Prepared corpus")
    if not prepared_dir.is_dir():
        raise ValueError("Prepared corpus path must be a directory")

    # Validate every manifest and split hash; this loads only train/validation.
    # final_test.jsonl remains hash-checked and is never parsed by the trainer.
    manifest, _, _ = nano.load_prepared_dataset(prepared_dir)
    raw_input_corpus_path = nano.require_path_outside_repository(
        raw_input_corpus_path, "Raw input corpus"
    )
    actual_input_sha256 = nano.sha256_file(raw_input_corpus_path)
    if actual_input_sha256 != manifest.get("input_corpus_sha256"):
        raise ValueError("Raw input corpus bytes do not match the prepared manifest SHA-256")
    manifest_bytes = (prepared_dir / "manifest.json").read_bytes()
    manifest_sha256 = nano.sha256_bytes(manifest_bytes)

    trusted_keyring = nano._trusted_reviewer_keyring(trusted_reviewer_keys_path)
    trusted = trusted_keyring.get(reviewer_key_id)
    if trusted is None or trusted["reviewer_id"] != reviewer_id:
        raise ValueError("Reviewer identity/key ID does not match the external trusted keyring")

    private_key = _load_private_key(private_key_path)
    public_key = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    if public_key != trusted["public_key"]:
        raise ValueError("Private key does not match the independently trusted reviewer public key")

    payload = _build_payload(
        manifest,
        manifest_sha256,
        reviewer_id,
        reviewer_key_id,
        review_id,
        edition_scope,
        review_summary,
        jurisdictions,
        evidence_urls,
        expires_days,
    )
    approval = {
        "schema_version": nano.CORPUS_APPROVAL_SCHEMA_VERSION,
        "payload": payload,
        "signature_ed25519": base64.b64encode(
            private_key.sign(nano.canonical_json_bytes(payload))
        ).decode("ascii"),
    }
    approval_path = prepared_dir / nano.CORPUS_APPROVAL_FILENAME
    descriptor = os.open(approval_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(approval, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        verified = nano.verify_independent_corpus_approval(
            prepared_dir,
            trusted_reviewer_keys_path,
        )
        return {
            "approval_path": str(approval_path),
            "approval_sha256": verified["sha256"],
            "prepared_manifest_sha256": verified["prepared_manifest_sha256"],
            "input_corpus_sha256": verified["input_corpus_sha256"],
            "review_id": payload["review_id"],
            "reviewer_id": payload["reviewer_id"],
            "expires_at": payload["expires_at"],
            "verified": True,
        }
    except Exception:
        approval_path.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--input-corpus", type=Path, required=True)
    parser.add_argument("--private-key", type=Path, required=True)
    parser.add_argument("--trusted-reviewer-keys", type=Path, required=True)
    parser.add_argument("--reviewer-id", required=True)
    parser.add_argument("--reviewer-key-id", required=True)
    parser.add_argument("--review-id", required=True)
    parser.add_argument("--edition-scope", required=True)
    parser.add_argument("--review-summary", required=True)
    parser.add_argument("--jurisdiction", action="append", required=True)
    parser.add_argument("--evidence-url", action="append", required=True)
    parser.add_argument("--expires-days", type=int, default=30)
    args = parser.parse_args()
    result = create_approval(
        args.prepared,
        args.input_corpus,
        args.private_key,
        args.trusted_reviewer_keys,
        args.reviewer_id,
        args.reviewer_key_id,
        args.review_id,
        args.edition_scope,
        args.review_summary,
        args.jurisdiction,
        args.evidence_url,
        args.expires_days,
    )
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
