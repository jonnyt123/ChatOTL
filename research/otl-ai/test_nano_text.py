"""Regression tests for the OTL Nano document-level training engine."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock
from pathlib import Path

import torch
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from sign_corpus_approval import create_approval

import nano_text as nano


def fixture_records(count: int = 120) -> list[dict]:
    rows = []
    for index in range(count):
        text = (
            f"Document {index} describes a small town, its people, and the events "
            f"that changed their lives. The account includes ordinary details and "
            f"clear sentences for language modeling. Unique reference {index}."
        )
        rows.append({
            "doc_id": f"doc-{index:04d}",
            "source": f"Reviewed collection {index}",
            "source_group": f"independent-work-{index:04d}",
            "source_url": f"https://example.org/source/{index}",
            "license": "CC0-1.0",
            "license_url": "https://example.org/licenses/CC0-1.0",
            "authorized": True,
            "rights_review": {
                "review_id": f"review-{index:04d}",
                "reviewer_id": f"independent-reviewer-{index:04d}",
                "review_record_url": f"https://example.org/reviews/{index}",
                "review_record_sha256": hashlib.sha256(f"review-{index}".encode()).hexdigest(),
                "edition_scope": f"Reviewed source edition {index}",
                "jurisdictions": ["CA", "US"],
                "conflict_of_interest": False,
                "decision": "cleared_for_training",
                "independent_review": True,
                "evidence_urls": [f"https://example.org/rights/{index}"],
            },
            "text": text,
        })
    return rows


class NanoTextModelTests(unittest.TestCase):
    def test_transformer_layers_have_independent_reproducible_initialization(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(12345)
            first = nano.Model(width=32, layers=3, heads=2, context=32)
            first_weights = [
                layer.linear1.weight.detach().clone()
                for layer in first.blocks.layers
            ]
            self.assertFalse(torch.equal(first_weights[0], first_weights[1]))
            self.assertFalse(torch.equal(first_weights[1], first_weights[2]))

            torch.manual_seed(12345)
            second = nano.Model(width=32, layers=3, heads=2, context=32)
            for first_layer, second_layer in zip(first.blocks.layers, second.blocks.layers):
                self.assertTrue(torch.equal(first_layer.linear1.weight, second_layer.linear1.weight))
                self.assertTrue(torch.equal(first_layer.self_attn.in_proj_weight, second_layer.self_attn.in_proj_weight))

    def test_run_manifest_requires_declared_initialization_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {"width": 32, "layers": 1, "heads": 2, "context": 32}
            model = nano.Model(**config)
            weights_path = root / "nano-text-v1.safetensors"
            from safetensors.torch import save_file
            save_file(
                {key: value.detach().cpu().clone().contiguous() for key, value in model.state_dict().items()},
                str(weights_path),
            )
            manifest = {
                "schema_version": nano.RUN_MANIFEST_SCHEMA_VERSION,
                "model": "otl-nano-text-v1-experimental",
                "evaluation_context_policy": nano.EVALUATION_CONTEXT_POLICY,
                "validation_context_policy": nano.EVALUATION_CONTEXT_POLICY,
                "training_parameters": {"evaluation_context_policy": nano.EVALUATION_CONTEXT_POLICY, "initialization_policy": "missing"},
                "config": config,
                "production_ready": False,
                "qualification_status": "experimental_unqualified",
                "files": {
                    weights_path.name: {
                        "bytes": weights_path.stat().st_size,
                        "sha256": nano.sha256_file(weights_path),
                    }
                },
            }
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(nano.TrainingArtifactError, "initialization policy"):
                nano.load_weights(weights_path, config)


class NanoTextAdmissionTests(unittest.TestCase):
    def test_requires_independent_rights_review(self):
        rows = fixture_records()
        rows[0]["rights_review"]["independent_review"] = False
        with self.assertRaises(nano.DataAdmissionError):
            nano.validate_records(rows)

    def test_rejects_unbounded_document(self):
        rows = fixture_records()
        rows[0]["text"] = "word " * (nano.MAX_DOCUMENT_BYTES // 4 + 100)
        with self.assertRaises(nano.DataAdmissionError):
            nano.validate_records(rows)

    def test_requires_hash_bound_reviewer_record_and_jurisdiction_scope(self):
        rows = fixture_records()
        rows[0]["rights_review"]["review_record_sha256"] = "not-a-hash"
        with self.assertRaises(nano.DataAdmissionError):
            nano.validate_records(rows)

    def test_cc_by_requires_preserved_attribution(self):
        rows = fixture_records()
        rows[0]["license"] = "CC-BY-4.0"
        rows[0]["license_url"] = "https://creativecommons.org/licenses/by/4.0/"
        with self.assertRaises(nano.DataAdmissionError):
            nano.validate_records(rows)

    def test_rejects_normalized_duplicate_documents(self):
        rows = fixture_records()
        rows[1]["text"] = rows[0]["text"].upper()
        with self.assertRaises(nano.DataAdmissionError):
            nano.validate_records(rows)

    def test_source_groups_are_disjoint(self):
        records = nano.validate_records(fixture_records())
        splits = nano.split_by_source_group(records, seed=5301)
        groups = {name: {row["source_group"] for row in rows} for name, rows in splits.items()}
        self.assertTrue(groups["train"])
        self.assertTrue(groups["validation"])
        self.assertTrue(groups["final_test"])
        self.assertFalse(groups["train"] & groups["validation"])
        self.assertFalse(groups["train"] & groups["final_test"])
        self.assertFalse(groups["validation"] & groups["final_test"])

    def test_smallest_supported_corpus_gets_balanced_deterministic_group_splits(self):
        records = nano.validate_records(fixture_records(count=30))
        first = nano.split_by_source_group(records, seed=5301)
        second = nano.split_by_source_group(list(reversed(records)), seed=5301)
        first_groups = {
            name: sorted({row["source_group"] for row in rows})
            for name, rows in first.items()
        }
        second_groups = {
            name: sorted({row["source_group"] for row in rows})
            for name, rows in second.items()
        }
        self.assertEqual(first_groups, second_groups)
        self.assertEqual(
            {name: len(groups) for name, groups in first_groups.items()},
            {"train": 24, "validation": 3, "final_test": 3},
        )
        self.assertEqual(sum(len(groups) for groups in first_groups.values()), 30)


class NanoTextArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.input = self.root / "reviewed.jsonl"
        self.prepared = self.root / "prepared"
        self.private_key = Ed25519PrivateKey.generate()
        public_key = self.private_key.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        self.private_key_path = self.root / "reviewer-private-key.pem"
        self.private_key_path.write_bytes(self.private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        ))
        self.keyring_path = self.root / "external-reviewer-keyring.json"
        self.keyring_path.write_text(json.dumps({
            "schema_version": 1,
            "reviewers": [{
                "key_id": "test-external-reviewer-key",
                "reviewer_id": "synthetic-test-reviewer",
                "public_key_base64": base64.b64encode(public_key).decode("ascii"),
                "status": "active",
                "independent": True,
                "conflict_of_interest": False,
                "scope": nano.CORPUS_REVIEW_SCOPE,
            }],
        }), encoding="utf-8")
        self.previous_keyring_env = os.environ.get(nano.TRUSTED_REVIEWER_KEYS_ENV)
        os.environ[nano.TRUSTED_REVIEWER_KEYS_ENV] = str(self.keyring_path)
        with self.input.open("w", encoding="utf-8") as stream:
            for row in fixture_records():
                stream.write(json.dumps(row) + "\n")
        self.manifest = nano.prepare_dataset(self.input, self.prepared, seed=5301)
        self.sign_approval(self.prepared)

    def sign_approval(self, prepared_dir: Path, jurisdictions: list[str] | None = None) -> dict:
        manifest_bytes = (prepared_dir / "manifest.json").read_bytes()
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        issued_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        payload = {
            "decision": "cleared_for_training",
            "prepared_manifest_sha256": nano.sha256_bytes(manifest_bytes),
            "input_corpus_sha256": manifest["input_corpus_sha256"],
            "review_id": "synthetic-test-review-2026-001",
            "reviewer_id": "synthetic-test-reviewer",
            "reviewer_key_id": "test-external-reviewer-key",
            "independent_review": True,
            "conflict_of_interest": False,
            "documents": manifest["documents"],
            "source_groups": manifest["source_groups"],
            "licenses": sorted(manifest["licenses"]),
            "jurisdictions": sorted(set(jurisdictions if jurisdictions is not None else ["CA", "US"])),
            "edition_scope": "Test fixture editions and the complete prepared split manifest.",
            "review_summary": "Synthetic test-only approval signed by an ephemeral Ed25519 fixture key. This is not legal clearance and must never be used outside automated tests.",
            "evidence_urls": ["https://example.org/synthetic-test-review"],
            "issued_at": issued_at.isoformat(),
            "expires_at": (issued_at + timedelta(days=30)).isoformat(),
        }
        approval = {
            "schema_version": nano.CORPUS_APPROVAL_SCHEMA_VERSION,
            "payload": payload,
            "signature_ed25519": base64.b64encode(
                self.private_key.sign(nano.canonical_json_bytes(payload))
            ).decode("ascii"),
        }
        (prepared_dir / nano.CORPUS_APPROVAL_FILENAME).write_text(
            json.dumps(approval, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return approval

    def tearDown(self):
        if self.previous_keyring_env is None:
            os.environ.pop(nano.TRUSTED_REVIEWER_KEYS_ENV, None)
        else:
            os.environ[nano.TRUSTED_REVIEWER_KEYS_ENV] = self.previous_keyring_env
        self.temp.cleanup()


    def test_offline_signer_requires_the_trusted_reviewers_matching_private_key(self):
        approval_path = self.prepared / nano.CORPUS_APPROVAL_FILENAME
        approval_path.unlink()
        result = create_approval(
            self.prepared,
            self.input,
            self.private_key_path,
            self.keyring_path,
            reviewer_id="synthetic-test-reviewer",
            reviewer_key_id="test-external-reviewer-key",
            review_id="synthetic-test-review-2026-002",
            edition_scope="All source editions represented in the prepared corpus.",
            review_summary="Synthetic test-only signing exercise; not legal clearance.",
            jurisdictions=["CA", "US"],
            evidence_urls=["https://example.org/synthetic-test-review"],
            expires_days=30,
        )
        self.assertTrue(result["verified"])
        self.assertEqual(
            result["prepared_manifest_sha256"],
            nano.sha256_file(self.prepared / "manifest.json"),
        )
        approval_path.unlink()

        unrelated_key = Ed25519PrivateKey.generate()
        unrelated_path = self.root / "unrelated-reviewer-private-key.pem"
        unrelated_path.write_bytes(unrelated_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        ))
        with self.assertRaisesRegex(ValueError, "does not match the independently trusted"):
            create_approval(
                self.prepared,
                self.input,
                unrelated_path,
                self.keyring_path,
                reviewer_id="synthetic-test-reviewer",
                reviewer_key_id="test-external-reviewer-key",
                review_id="synthetic-test-review-2026-003",
                edition_scope="All source editions represented in the prepared corpus.",
                review_summary="Synthetic test-only signing exercise; not legal clearance.",
                jurisdictions=["CA", "US"],
                evidence_urls=["https://example.org/synthetic-test-review"],
                expires_days=30,
            )
        self.assertFalse(approval_path.exists())

    def test_offline_signer_requires_exact_corpus_jurisdiction_scope(self):
        approval_path = self.prepared / nano.CORPUS_APPROVAL_FILENAME
        approval_path.unlink()
        with self.assertRaisesRegex(ValueError, "must exactly match source-record scope"):
            create_approval(
                self.prepared,
                self.input,
                self.private_key_path,
                self.keyring_path,
                reviewer_id="synthetic-test-reviewer",
                reviewer_key_id="test-external-reviewer-key",
                review_id="synthetic-test-review-2026-005",
                edition_scope="All source editions represented in the prepared corpus.",
                review_summary="Synthetic test-only signing exercise; not legal clearance.",
                jurisdictions=["CA", "US", "GB"],
                evidence_urls=["https://example.org/synthetic-test-review"],
                expires_days=30,
            )
        self.assertFalse(approval_path.exists())

    def test_offline_signer_rejects_raw_input_hash_mismatch(self):
        approval_path = self.prepared / nano.CORPUS_APPROVAL_FILENAME
        approval_path.unlink()
        altered_input = self.root / "altered-reviewed.jsonl"
        altered_input.write_bytes(self.input.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "do not match the prepared manifest SHA-256"):
            create_approval(
                self.prepared,
                altered_input,
                self.private_key_path,
                self.keyring_path,
                reviewer_id="synthetic-test-reviewer",
                reviewer_key_id="test-external-reviewer-key",
                review_id="synthetic-test-review-2026-004",
                edition_scope="All source editions represented in the prepared corpus.",
                review_summary="Synthetic test-only signing exercise; not legal clearance.",
                jurisdictions=["CA", "US"],
                evidence_urls=["https://example.org/synthetic-test-review"],
                expires_days=30,
            )
        self.assertFalse(approval_path.exists())

    def test_training_fails_closed_without_detached_signed_approval(self):
        (self.prepared / nano.CORPUS_APPROVAL_FILENAME).unlink()
        output = self.root / "unapproved-run"
        config = {"width": 32, "layers": 1, "heads": 2, "context": 32}
        with self.assertRaisesRegex(nano.TrainingArtifactError, "approval is missing or invalid"):
            nano.train(
                self.prepared, output, config=config, steps=1,
                batch_size=2, grad_accum=1, warmup_steps=0, save_every=1,
            )
        self.assertFalse(output.exists())

    def test_corpus_approval_rejects_payload_tampering(self):
        approval_path = self.prepared / nano.CORPUS_APPROVAL_FILENAME
        approval = json.loads(approval_path.read_text(encoding="utf-8"))
        approval["payload"]["review_summary"] = "Tampered after the reviewer signed."
        approval_path.write_text(json.dumps(approval, indent=2), encoding="utf-8")
        with self.assertRaisesRegex(nano.TrainingArtifactError, "signature is invalid"):
            nano.verify_independent_corpus_approval(self.prepared)

    def test_corpus_approval_rejects_a_changed_prepared_manifest(self):
        manifest_path = self.prepared / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["input_corpus_sha256"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(nano.TrainingArtifactError, "not bound to this exact prepared-corpus manifest"):
            nano.verify_independent_corpus_approval(self.prepared)

    def test_corpus_approval_requires_exact_source_record_jurisdictions(self):
        self.sign_approval(self.prepared, jurisdictions=["US"])
        with self.assertRaisesRegex(nano.TrainingArtifactError, "exactly match the prepared corpus"):
            nano.verify_independent_corpus_approval(self.prepared)

    def test_corpus_approval_requires_the_trusted_reviewer_key(self):
        keyring = json.loads(self.keyring_path.read_text(encoding="utf-8"))
        keyring["reviewers"] = []
        self.keyring_path.write_text(json.dumps(keyring), encoding="utf-8")
        with self.assertRaisesRegex(nano.TrainingArtifactError, "contains no approved reviewer keys"):
            nano.verify_independent_corpus_approval(self.prepared)

    def test_corpus_approval_rejects_expired_signed_decisions(self):
        approval_path = self.prepared / nano.CORPUS_APPROVAL_FILENAME
        approval = json.loads(approval_path.read_text(encoding="utf-8"))
        payload = approval["payload"]
        issued_at = datetime.now(timezone.utc) - timedelta(days=32)
        payload["issued_at"] = issued_at.isoformat()
        payload["expires_at"] = (issued_at + timedelta(days=30)).isoformat()
        approval["signature_ed25519"] = base64.b64encode(
            self.private_key.sign(nano.canonical_json_bytes(payload))
        ).decode("ascii")
        approval_path.write_text(json.dumps(approval, indent=2), encoding="utf-8")
        with self.assertRaisesRegex(nano.TrainingArtifactError, "has expired"):
            nano.verify_independent_corpus_approval(self.prepared)

    def test_trusted_keyring_and_corpus_data_must_be_outside_the_repository(self):
        with self.assertRaisesRegex(nano.TrainingArtifactError, "outside the repository"):
            nano._trusted_reviewer_keyring(Path(nano.__file__).resolve())
        with self.assertRaisesRegex(nano.TrainingArtifactError, "outside the repository"):
            nano.require_path_outside_repository(Path(nano.__file__).resolve(), "Prepared corpus")
        with self.assertRaisesRegex(nano.TrainingArtifactError, "outside the repository"):
            nano.require_path_outside_repository(Path(nano.__file__).resolve(), "Raw input corpus")
        with self.assertRaisesRegex(nano.TrainingArtifactError, "outside the repository"):
            nano.train(self.prepared, Path(nano.__file__).resolve())
        with self.assertRaisesRegex(nano.TrainingArtifactError, "outside the repository"):
            nano.load_weights(
                Path(nano.__file__).resolve(),
                {"width": 32, "layers": 1, "heads": 2, "context": 32},
            )
        with self.assertRaisesRegex(nano.TrainingArtifactError, "outside the repository"):
            nano.evaluate_final_test(self.prepared, Path(nano.__file__).resolve())
        repository_directory = Path(nano.__file__).resolve().parent
        with self.assertRaisesRegex(nano.TrainingArtifactError, "outside the repository"):
            nano.train(repository_directory, self.root / "repo-local-training-guard")
        with self.assertRaisesRegex(nano.TrainingArtifactError, "outside the repository"):
            nano.evaluate_final_test(repository_directory, self.root / "repo-local-evaluation-guard")
        self.assertFalse((repository_directory / nano.FINAL_EVALUATION_ACTIVITY_LOCK).exists())

    def test_prepare_rejects_repository_local_raw_or_prepared_paths(self):
        repository_file = Path(nano.__file__).resolve()
        with self.assertRaisesRegex(nano.TrainingArtifactError, "outside the repository"):
            nano.prepare_dataset(repository_file, self.root / "repo-input-prepared")
        with self.assertRaisesRegex(nano.TrainingArtifactError, "outside the repository"):
            nano.prepare_dataset(self.input, repository_file)

    def test_review_packet_exports_hash_bound_metadata_without_training_text(self):
        (self.prepared / nano.CORPUS_APPROVAL_FILENAME).unlink()
        output = self.root / "independent-review-packet.json"
        result = nano.export_corpus_review_packet(self.input, self.prepared, output)
        packet = json.loads(output.read_text(encoding="utf-8"))
        unsigned_packet = {key: value for key, value in packet.items() if key != "packet_content_sha256"}

        self.assertEqual(result["review_status"], "awaiting_independent_human_review")
        self.assertFalse(result["training_authorized"])
        self.assertEqual(packet["training_authorized"], False)
        self.assertFalse(packet["approval_signature_created"])
        self.assertFalse(packet["contains_training_text"])
        self.assertEqual(
            packet["corpus"]["input_corpus_sha256"],
            nano.sha256_file(self.input),
        )
        self.assertEqual(
            packet["corpus"]["prepared_manifest_sha256"],
            nano.sha256_file(self.prepared / "manifest.json"),
        )
        self.assertEqual(len(packet["records"]), len(fixture_records()))
        self.assertEqual(
            {record["split"] for record in packet["records"]},
            {"train", "validation", "final_test"},
        )
        self.assertTrue(all("text" not in record for record in packet["records"]))
        self.assertTrue(all(
            record["declared_rights_review"]["verification_status"]
            == "metadata_only_not_independently_verified"
            for record in packet["records"]
        ))
        self.assertEqual(
            packet["corpus"]["splits"]["final_test"]["sha256"],
            self.manifest["splits"]["final_test.jsonl"]["sha256"],
        )
        self.assertEqual(
            packet["packet_content_sha256"],
            nano.sha256_bytes(nano.canonical_json_bytes(unsigned_packet)),
        )
        self.assertFalse((self.prepared / nano.CORPUS_APPROVAL_FILENAME).exists())

    def test_review_packet_verifier_confirms_integrity_and_unsigned_status(self):
        (self.prepared / nano.CORPUS_APPROVAL_FILENAME).unlink()
        packet_path = self.root / "review-packet.json"
        nano.export_corpus_review_packet(self.input, self.prepared, packet_path)
        packet = json.loads(packet_path.read_text(encoding="utf-8"))
        result = nano.verify_corpus_review_packet(packet_path, packet["packet_content_sha256"])
        self.assertTrue(result["verified"])
        self.assertFalse(result["training_authorized"])
        self.assertTrue(result["independent_fingerprint_match"])
        self.assertTrue(result["packet_checksum_is_unkeyed"])
        self.assertEqual(result["verification_scope"], "packet_integrity_and_schema_only")
        self.assertEqual(result["documents"], len(fixture_records()))
        self.assertEqual(result["review_packet_sha256"], packet["packet_content_sha256"])

    def test_review_packet_verifier_rejects_payload_tampering(self):
        (self.prepared / nano.CORPUS_APPROVAL_FILENAME).unlink()
        packet_path = self.root / "review-packet.json"
        nano.export_corpus_review_packet(self.input, self.prepared, packet_path)
        packet = json.loads(packet_path.read_text(encoding="utf-8"))
        expected_sha256 = packet["packet_content_sha256"]
        packet["records"][0]["source"] = "Changed after export"
        packet_path.write_text(json.dumps(packet), encoding="utf-8")
        with self.assertRaisesRegex(nano.TrainingArtifactError, "content SHA-256"):
            nano.verify_corpus_review_packet(packet_path, expected_sha256)

    def test_review_packet_verifier_rejects_rebalanced_but_non_deterministic_splits(self):
        (self.prepared / nano.CORPUS_APPROVAL_FILENAME).unlink()
        packet_path = self.root / "review-packet.json"
        nano.export_corpus_review_packet(self.input, self.prepared, packet_path)
        packet = json.loads(packet_path.read_text(encoding="utf-8"))
        splits = packet["corpus"]["splits"]

        # Keep three validation groups but move the remaining validation groups
        # into train. All record assignments and aggregate counts stay internally
        # consistent; only the promised deterministic 80/10/10 policy is violated.
        moved_groups = splits["validation"]["source_group_ids"][:-3]
        splits["validation"]["source_group_ids"] = splits["validation"]["source_group_ids"][-3:]
        splits["train"]["source_group_ids"].extend(moved_groups)
        for name in ("train", "validation", "final_test"):
            splits[name]["source_groups"] = len(splits[name]["source_group_ids"])
        assignments = {
            group: name
            for name in ("train", "validation", "final_test")
            for group in splits[name]["source_group_ids"]
        }
        split_counts = {name: 0 for name in ("train", "validation", "final_test")}
        for record in packet["records"]:
            record["split"] = assignments[record["source_group"]]
            split_counts[record["split"]] += 1
        for name, count in split_counts.items():
            splits[name]["documents"] = count

        packet.pop("packet_content_sha256")
        packet["packet_content_sha256"] = nano.sha256_bytes(nano.canonical_json_bytes(packet))
        packet_path.write_text(json.dumps(packet), encoding="utf-8")
        with self.assertRaisesRegex(
            nano.TrainingArtifactError,
            "do not match the deterministic seeded 80/10/10 split",
        ):
            nano.verify_corpus_review_packet(packet_path, packet["packet_content_sha256"])

    def test_review_packet_verifier_requires_the_separately_supplied_fingerprint(self):
        (self.prepared / nano.CORPUS_APPROVAL_FILENAME).unlink()
        packet_path = self.root / "review-packet.json"
        nano.export_corpus_review_packet(self.input, self.prepared, packet_path)
        packet = json.loads(packet_path.read_text(encoding="utf-8"))
        trusted_fingerprint = packet["packet_content_sha256"]
        packet["records"][0]["source"] = "Changed after export with recomputed self-checksum"
        packet.pop("packet_content_sha256")
        packet["packet_content_sha256"] = nano.sha256_bytes(nano.canonical_json_bytes(packet))
        packet_path.write_text(json.dumps(packet), encoding="utf-8")
        with self.assertRaisesRegex(nano.TrainingArtifactError, "independently supplied SHA-256 fingerprint"):
            nano.verify_corpus_review_packet(packet_path, trusted_fingerprint)
        with self.assertRaisesRegex(nano.TrainingArtifactError, "64-character SHA-256 fingerprint"):
            nano.verify_corpus_review_packet(packet_path, "not-a-hash")

    def test_review_packet_verifier_rejects_claims_of_authorization_and_text_inclusion(self):
        (self.prepared / nano.CORPUS_APPROVAL_FILENAME).unlink()
        packet_path = self.root / "review-packet.json"
        nano.export_corpus_review_packet(self.input, self.prepared, packet_path)
        original = json.loads(packet_path.read_text(encoding="utf-8"))

        for field, value in (
            ("training_authorized", True),
            ("approval_signature_created", True),
            ("contains_training_text", True),
        ):
            packet = {**original, field: value}
            packet.pop("packet_content_sha256")
            packet["packet_content_sha256"] = nano.sha256_bytes(nano.canonical_json_bytes(packet))
            packet_path.write_text(json.dumps(packet), encoding="utf-8")
            with self.subTest(field=field):
                with self.assertRaisesRegex(nano.TrainingArtifactError, "must remain unsigned"):
                    nano.verify_corpus_review_packet(packet_path, packet["packet_content_sha256"])

        packet = json.loads(json.dumps(original))
        packet["records"][0]["text"] = "This must never be present in an unsigned review packet."
        packet.pop("packet_content_sha256")
        packet["packet_content_sha256"] = nano.sha256_bytes(nano.canonical_json_bytes(packet))
        packet_path.write_text(json.dumps(packet), encoding="utf-8")
        with self.assertRaisesRegex(nano.TrainingArtifactError, "unsupported schema"):
            nano.verify_corpus_review_packet(packet_path, packet["packet_content_sha256"])

    def test_review_packet_verifier_rejects_repository_local_paths(self):
        repository_file = Path(nano.__file__).resolve()
        with self.assertRaisesRegex(nano.TrainingArtifactError, "outside the repository"):
            nano.verify_corpus_review_packet(repository_file, "0" * 64)

    def test_review_packet_refuses_repository_local_paths(self):
        (self.prepared / nano.CORPUS_APPROVAL_FILENAME).unlink()
        repository_file = Path(nano.__file__).resolve()
        with self.assertRaisesRegex(nano.TrainingArtifactError, "outside the repository"):
            nano.export_corpus_review_packet(repository_file, self.prepared, self.root / "packet.json")
        with self.assertRaisesRegex(nano.TrainingArtifactError, "outside the repository"):
            nano.export_corpus_review_packet(self.input, repository_file, self.root / "packet.json")
        with self.assertRaisesRegex(nano.TrainingArtifactError, "outside the repository"):
            nano.export_corpus_review_packet(self.input, self.prepared, repository_file)

    def test_review_packet_rejects_changed_raw_corpus_bytes(self):
        (self.prepared / nano.CORPUS_APPROVAL_FILENAME).unlink()
        with self.input.open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaisesRegex(nano.TrainingArtifactError, "do not match the prepared manifest"):
            nano.export_corpus_review_packet(
                self.input, self.prepared, self.root / "mismatched-packet.json"
            )
        self.assertFalse((self.root / "mismatched-packet.json").exists())

    def test_review_packet_reconstructs_final_test_hash_without_parsing_split(self):
        (self.prepared / nano.CORPUS_APPROVAL_FILENAME).unlink()
        final_test_path = self.prepared / "final_test.jsonl"
        tampered_bytes = b"this is intentionally not JSON and must never be parsed\n"
        final_test_path.write_bytes(tampered_bytes)
        manifest_path = self.prepared / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["splits"]["final_test.jsonl"]["sha256"] = nano.sha256_bytes(tampered_bytes)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        with self.assertRaisesRegex(
            nano.TrainingArtifactError,
            "Prepared final_test.jsonl does not exactly match the original corpus",
        ):
            nano.export_corpus_review_packet(
                self.input, self.prepared, self.root / "tampered-final-test-packet.json"
            )
        self.assertFalse((self.root / "tampered-final-test-packet.json").exists())

    def test_review_packet_never_overwrites_an_existing_file_or_claims_existing_approval(self):
        output = self.root / "review-packet.json"
        output.write_text("preserve this file", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            nano.export_corpus_review_packet(self.input, self.prepared, output)
        self.assertEqual(output.read_text(encoding="utf-8"), "preserve this file")

        output.unlink()
        with self.assertRaisesRegex(nano.TrainingArtifactError, "already contains an approval"):
            nano.export_corpus_review_packet(self.input, self.prepared, output)
        self.assertFalse(output.exists())

    def test_prepare_failure_does_not_leave_partial_dataset_directory(self):
        output = self.root / "atomic-prepared"
        with mock.patch.object(nano, "_write_jsonl", side_effect=OSError("simulated storage failure")):
            with self.assertRaises(OSError):
                nano.prepare_dataset(self.input, output, seed=5301)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob(".atomic-prepared.*")), [])

    def test_prepared_splits_are_hash_verified(self):
        manifest, train, validation = nano.load_prepared_dataset(self.prepared)
        self.assertEqual(len(train), manifest["splits"]["train.jsonl"]["documents"])
        self.assertEqual(len(validation), manifest["splits"]["validation.jsonl"]["documents"])
        self.assertFalse(manifest["final_test_used_for_training"])

    def test_corrupt_train_split_is_rejected(self):
        path = self.prepared / "train.jsonl"
        path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
        with self.assertRaises(nano.TrainingArtifactError):
            nano.load_prepared_dataset(self.prepared)

    def test_manifest_duplicate_source_group_is_rejected(self):
        path = self.prepared / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["groups_by_split"]["train"].append(manifest["groups_by_split"]["train"][0])
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        with self.assertRaises(nano.TrainingArtifactError):
            nano.load_prepared_dataset(self.prepared)

    def test_record_hash_mismatch_is_rejected_even_when_split_hash_is_recomputed(self):
        train_path = self.prepared / "train.jsonl"
        rows = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines()]
        rows[0]["text"] += " Tampered content."
        train_path.write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
            encoding="utf-8",
        )
        manifest_path = self.prepared / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["splits"]["train.jsonl"]["sha256"] = nano.sha256_file(train_path)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        with self.assertRaises(nano.TrainingArtifactError):
            nano.load_prepared_dataset(self.prepared)

    def test_prepared_rows_cannot_drop_independent_rights_review(self):
        train_path = self.prepared / "train.jsonl"
        rows = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines()]
        rows[0].pop("rights_review")
        train_path.write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
            encoding="utf-8",
        )
        manifest_path = self.prepared / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["splits"]["train.jsonl"]["sha256"] = nano.sha256_file(train_path)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        with self.assertRaises(nano.TrainingArtifactError):
            nano.load_prepared_dataset(self.prepared)

    def test_prepared_rows_cannot_substitute_unreviewed_license(self):
        train_path = self.prepared / "train.jsonl"
        rows = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines()]
        rows[0]["license"] = "UNREVIEWED"
        train_path.write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
            encoding="utf-8",
        )
        manifest_path = self.prepared / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["splits"]["train.jsonl"]["sha256"] = nano.sha256_file(train_path)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        with self.assertRaises(nano.TrainingArtifactError):
            nano.load_prepared_dataset(self.prepared)

    def test_final_test_is_integrity_checked_but_not_parsed_or_scored(self):
        final_path = self.prepared / "final_test.jsonl"
        final_path.write_text("deliberately not JSON and must never be opened by train()", encoding="utf-8")
        manifest_path = self.prepared / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["splits"]["final_test.jsonl"]["sha256"] = nano.sha256_file(final_path)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        self.sign_approval(self.prepared)

        config = {"width": 32, "layers": 1, "heads": 2, "context": 32}
        report = nano.train(
            self.prepared,
            self.root / "run",
            config=config,
            steps=1,
            seed=42,
            batch_size=2,
            grad_accum=1,
            warmup_steps=1,
            save_every=1,
        )
        self.assertFalse(report["final_test_loaded"])
        self.assertFalse(report["final_test_scored"])
        self.assertFalse(report["trained_on_final_test"])
        self.assertEqual(report["qualification_status"], "experimental_unqualified")
        self.assertEqual(report["schema_version"], nano.RUN_MANIFEST_SCHEMA_VERSION)
        self.assertEqual(report["evaluation_context_policy"], nano.EVALUATION_CONTEXT_POLICY)
        self.assertEqual(report["validation_context_policy"], nano.EVALUATION_CONTEXT_POLICY)
        self.assertEqual(
            report["training_parameters"],
            {
                "corpus_approval_sha256": nano.verify_independent_corpus_approval(self.prepared)["sha256"],
                "batch_size": 2,
                "grad_accum": 1,
                "learning_rate": 3e-4,
                "warmup_steps": 1,
                "effective_warmup_steps": 1,
                "save_every": 1,
                "optimizer": "AdamW",
                "weight_decay": 0.1,
                "gradient_clip_norm": 1.0,
                "learning_rate_schedule": "linear_warmup_cosine_decay_10pct_floor_v1",
                "loss_function": "cross_entropy_ignore_pad_document_isolated_v2",
                "target_masking": "ignore_eos_to_bos_boundary_v1",
                "document_boundary_policy": "isolate_context_per_document_v1",
                "batch_sampling": "uniform_document_window_v2",
                "initialization_policy": nano.INITIALIZATION_POLICY,
                "evaluation_context_policy": nano.EVALUATION_CONTEXT_POLICY,
            },
        )
        self.assertEqual(report["effective_warmup_steps"], 1)
        self.assertTrue((self.root / "run" / "nano-text-v1.safetensors").is_file())
        weights_path = self.root / "run" / "nano-text-v1.safetensors"
        loaded = nano.load_weights(weights_path, config)
        self.assertIsInstance(loaded, nano.Model)
        self.assertFalse(loaded.training)
        generated = nano.generate(loaded, "A short prompt", max_new_tokens=2, temperature=0)
        self.assertIsInstance(generated, str)

        bad_config = {**config, "width": 64}
        with self.assertRaises(nano.TrainingArtifactError):
            nano.load_weights(weights_path, bad_config)

        original = weights_path.read_bytes()
        corrupted = original[:-1] + bytes([original[-1] ^ 0x01])
        weights_path.write_bytes(corrupted)
        with self.assertRaises(nano.TrainingArtifactError):
            nano.load_weights(weights_path, config)

    def test_train_restores_global_torch_state_after_success_and_failure(self):
        original_threads = torch.get_num_threads()
        original_deterministic = torch.are_deterministic_algorithms_enabled()
        original_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        original_rng = torch.random.get_rng_state().clone()
        try:
            torch.set_num_threads(2)
            torch.use_deterministic_algorithms(False)
            torch.manual_seed(7319)
            expected_rng = torch.random.get_rng_state().clone()
            config = {"width": 32, "layers": 1, "heads": 2, "context": 32}
            nano.train(
                self.prepared,
                self.root / "runtime-state-success",
                config=config,
                steps=1,
                seed=7319,
                batch_size=2,
                grad_accum=1,
                warmup_steps=0,
                save_every=1,
            )
            self.assertEqual(torch.get_num_threads(), 2)
            self.assertFalse(torch.are_deterministic_algorithms_enabled())
            self.assertTrue(torch.equal(torch.random.get_rng_state(), expected_rng))

            def interrupt(_value, _path):
                raise RuntimeError("simulated checkpoint write failure")

            with mock.patch.object(nano, "_atomic_torch_save", side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, "simulated checkpoint write failure"):
                    nano.train(
                        self.prepared,
                        self.root / "runtime-state-failure",
                        config=config,
                        steps=1,
                        seed=7319,
                        batch_size=2,
                        grad_accum=1,
                        warmup_steps=0,
                        save_every=1,
                    )
            self.assertEqual(torch.get_num_threads(), 2)
            self.assertFalse(torch.are_deterministic_algorithms_enabled())
            self.assertTrue(torch.equal(torch.random.get_rng_state(), expected_rng))
        finally:
            torch.set_num_threads(original_threads)
            torch.random.set_rng_state(original_rng)
            torch.use_deterministic_algorithms(original_deterministic, warn_only=original_warn_only)

    def test_training_and_final_evaluation_cannot_overlap(self):
        activity_lock = self.prepared / nano.FINAL_EVALUATION_ACTIVITY_LOCK
        activity_lock.write_text('{"status":"active"}', encoding="utf-8")
        config = {"width": 32, "layers": 1, "heads": 2, "context": 32}
        with self.assertRaisesRegex(nano.TrainingArtifactError, "operation is active"):
            nano.train(
                self.prepared,
                self.root / "concurrent-training",
                config=config,
                steps=1,
                seed=5310,
                batch_size=2,
                grad_accum=1,
                warmup_steps=0,
                save_every=1,
            )
        with self.assertRaisesRegex(nano.TrainingArtifactError, "operation is active"):
            nano.evaluate_final_test(
                self.prepared,
                self.root / "not-a-candidate" / "nano-text-v1.safetensors",
            )
        self.assertFalse((self.prepared / nano.FINAL_EVALUATION_LOCK).exists())
        self.assertFalse((self.prepared / nano.FINAL_EVALUATION_REPORT).exists())

    def test_final_evaluation_scores_once_and_blocks_future_training(self):
        output = self.root / "final-eval-candidate"
        config = {"width": 32, "layers": 1, "heads": 2, "context": 32}
        nano.train(
            self.prepared,
            output,
            config=config,
            steps=1,
            seed=5311,
            batch_size=2,
            grad_accum=1,
            warmup_steps=0,
            save_every=1,
        )
        report = nano.evaluate_final_test(
            self.prepared,
            output / "nano-text-v1.safetensors",
            batch_size=4,
        )
        expected_docs = self.manifest["splits"]["final_test.jsonl"]["documents"]
        self.assertEqual(report["evaluation"]["documents"], expected_docs)
        self.assertEqual(report["evaluation_protocol"], nano.FINAL_EVALUATION_POLICY)
        self.assertEqual(report["evaluation_context_policy"], nano.EVALUATION_CONTEXT_POLICY)
        self.assertEqual(
            report["evaluation"]["context_policy"],
            nano.EVALUATION_CONTEXT_POLICY,
        )
        self.assertEqual(
            report["evaluation"]["context_stride_tokens"],
            config["context"] // 4,
        )
        self.assertGreater(report["evaluation"]["perplexity"], 0)
        self.assertGreater(report["evaluation"]["scored_tokens"], 0)
        self.assertTrue(report["controls"]["final_test_loaded"])
        self.assertTrue(report["controls"]["final_test_scored"])
        self.assertEqual(report["controls"]["training_updates"], 0)
        self.assertFalse(report["controls"]["raw_text_retained"])

        lock_path = self.prepared / nano.FINAL_EVALUATION_LOCK
        report_path = self.prepared / nano.FINAL_EVALUATION_REPORT
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        self.assertEqual(lock["status"], "completed")
        self.assertEqual(lock["report_sha256"], nano.sha256_file(report_path))
        report_text = report_path.read_text(encoding="utf-8")
        self.assertNotIn("Document 0 describes a small town", report_text)

        with self.assertRaisesRegex(nano.TrainingArtifactError, "already been reserved"):
            nano.evaluate_final_test(self.prepared, output / "nano-text-v1.safetensors")
        with self.assertRaisesRegex(nano.TrainingArtifactError, "final-test split has been opened"):
            nano.train(
                self.prepared,
                self.root / "training-after-final-eval",
                config=config,
                steps=1,
                seed=5311,
                batch_size=2,
                grad_accum=1,
                warmup_steps=0,
                save_every=1,
            )

    def test_final_evaluation_rejects_stale_context_policy_before_reserving_split(self):
        output = self.root / "stale-context-policy-candidate"
        config = {"width": 32, "layers": 1, "heads": 2, "context": 32}
        nano.train(
            self.prepared,
            output,
            config=config,
            steps=1,
            seed=5315,
            batch_size=2,
            grad_accum=1,
            warmup_steps=0,
            save_every=1,
        )
        manifest_path = output / "manifest.json"
        run_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        run_manifest["validation_context_policy"] = "legacy_non_overlapping_v0"
        manifest_path.write_text(json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8")

        with self.assertRaisesRegex(nano.TrainingArtifactError, "validation context policy"):
            nano.evaluate_final_test(self.prepared, output / "nano-text-v1.safetensors")
        self.assertFalse((self.prepared / nano.FINAL_EVALUATION_LOCK).exists())
        self.assertFalse((self.prepared / nano.FINAL_EVALUATION_REPORT).exists())

    def test_final_evaluation_rejects_candidate_from_another_prepared_corpus(self):
        other_prepared = self.root / "other-prepared"
        nano.prepare_dataset(self.input, other_prepared, seed=5302)
        self.sign_approval(other_prepared)
        output = self.root / "wrong-panel-candidate"
        config = {"width": 32, "layers": 1, "heads": 2, "context": 32}
        nano.train(
            self.prepared,
            output,
            config=config,
            steps=1,
            seed=5312,
            batch_size=2,
            grad_accum=1,
            warmup_steps=0,
            save_every=1,
        )
        with self.assertRaisesRegex(nano.TrainingArtifactError, "exact prepared corpus"):
            nano.evaluate_final_test(other_prepared, output / "nano-text-v1.safetensors")
        self.assertFalse((other_prepared / nano.FINAL_EVALUATION_LOCK).exists())

    def test_final_evaluation_detects_cross_split_content_leakage(self):
        final_path = self.prepared / "final_test.jsonl"
        train_rows = [
            json.loads(line)
            for line in (self.prepared / "train.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        final_rows = [
            json.loads(line)
            for line in final_path.read_text(encoding="utf-8").splitlines()
        ]
        final_rows[0]["text"] = train_rows[0]["text"]
        final_rows[0]["text_sha256"] = nano.sha256_bytes(final_rows[0]["text"].encode("utf-8"))
        final_rows[0]["normalized_sha256"] = nano.canonical_text_hash(final_rows[0]["text"])
        final_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in final_rows),
            encoding="utf-8",
        )
        manifest_path = self.prepared / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["splits"]["final_test.jsonl"]["sha256"] = nano.sha256_file(final_path)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        self.sign_approval(self.prepared)

        output = self.root / "leaked-final-candidate"
        config = {"width": 32, "layers": 1, "heads": 2, "context": 32}
        nano.train(
            self.prepared,
            output,
            config=config,
            steps=1,
            seed=5313,
            batch_size=2,
            grad_accum=1,
            warmup_steps=0,
            save_every=1,
        )
        with self.assertRaisesRegex(nano.TrainingArtifactError, "text overlaps training or validation"):
            nano.evaluate_final_test(self.prepared, output / "nano-text-v1.safetensors")
        lock = json.loads((self.prepared / nano.FINAL_EVALUATION_LOCK).read_text(encoding="utf-8"))
        self.assertEqual(lock["status"], "incomplete")
        self.assertEqual(lock["failure_type"], "TrainingArtifactError")
        self.assertFalse((self.prepared / nano.FINAL_EVALUATION_REPORT).exists())

    def test_train_rejects_non_integer_steps_before_creating_output(self):
        output = self.root / "invalid-step-run"
        with self.assertRaises(ValueError):
            nano.train(
                self.prepared,
                output,
                config={"width": 32, "layers": 1, "heads": 2, "context": 32},
                steps=1.5,
            )
        self.assertFalse(output.exists())

    def test_resume_keeps_original_initial_validation(self):
        output = self.root / "resume-run"
        config = {"width": 32, "layers": 1, "heads": 2, "context": 32}
        first = nano.train(
            self.prepared, output, config=config, steps=2, seed=43,
            batch_size=2, grad_accum=1, warmup_steps=1, save_every=1,
        )
        resumed = nano.train(
            self.prepared, output, config=config, steps=2, seed=43,
            batch_size=2, grad_accum=1, warmup_steps=1, save_every=1,
            resume=True,
        )
        self.assertEqual(resumed["resumed_from"], 2)
        self.assertEqual(resumed["initial_validation"], first["initial_validation"])
        self.assertEqual(resumed["final_validation"], first["final_validation"])

    def test_interrupted_training_resumes_to_same_weights_as_uninterrupted_run(self):
        config = {"width": 32, "layers": 1, "heads": 2, "context": 32}
        settings = {
            "config": config,
            "steps": 3,
            "seed": 5309,
            "batch_size": 2,
            "grad_accum": 1,
            "learning_rate_value": 3e-4,
            "warmup_steps": 1,
            "save_every": 1,
        }
        uninterrupted_dir = self.root / "uninterrupted-run"
        resumed_dir = self.root / "interrupted-run"
        expected = nano.train(self.prepared, uninterrupted_dir, **settings)

        atomic_save = nano._atomic_torch_save

        def interrupt_after_first_checkpoint(value, path):
            atomic_save(value, path)
            if value["step"] == 1:
                raise RuntimeError("simulated interruption after durable checkpoint")

        with mock.patch.object(nano, "_atomic_torch_save", side_effect=interrupt_after_first_checkpoint):
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                nano.train(self.prepared, resumed_dir, **settings)

        checkpoint = resumed_dir / "training-state.pt"
        self.assertTrue(checkpoint.is_file())
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.assertEqual(state["step"], 1)

        resumed = nano.train(self.prepared, resumed_dir, resume=True, **settings)
        expected_weights = uninterrupted_dir / "nano-text-v1.safetensors"
        resumed_weights = resumed_dir / "nano-text-v1.safetensors"
        self.assertEqual(nano.sha256_file(expected_weights), nano.sha256_file(resumed_weights))
        self.assertEqual(expected["initial_validation"], resumed["initial_validation"])
        self.assertEqual(expected["final_validation"], resumed["final_validation"])
        self.assertEqual(resumed["resumed_from"], 1)

    def test_resume_rejects_checkpoint_tensor_tampering(self):
        output = self.root / "tampered-checkpoint"
        config = {"width": 32, "layers": 1, "heads": 2, "context": 32}
        settings = {
            "config": config,
            "steps": 1,
            "seed": 5307,
            "batch_size": 2,
            "grad_accum": 1,
            "warmup_steps": 0,
            "save_every": 1,
        }
        nano.train(self.prepared, output, **settings)
        checkpoint = output / "training-state.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        key = next(iter(state["model"]))
        altered = state["model"][key].clone()
        altered.reshape(-1)[0] += 1
        state["model"][key] = altered
        torch.save(state, checkpoint)
        with self.assertRaisesRegex(nano.TrainingArtifactError, "content-integrity"):
            nano.train(self.prepared, output, resume=True, **settings)

    def test_resume_wraps_unreadable_checkpoint_as_artifact_error(self):
        output = self.root / "unreadable-checkpoint"
        config = {"width": 32, "layers": 1, "heads": 2, "context": 32}
        settings = {
            "config": config,
            "steps": 1,
            "seed": 5308,
            "batch_size": 2,
            "grad_accum": 1,
            "warmup_steps": 0,
            "save_every": 1,
        }
        nano.train(self.prepared, output, **settings)
        (output / "training-state.pt").write_bytes(b"not a PyTorch checkpoint")
        with self.assertRaisesRegex(nano.TrainingArtifactError, "unreadable or corrupt"):
            nano.train(self.prepared, output, resume=True, **settings)

    def test_resume_rejects_changed_training_hyperparameters(self):
        output = self.root / "resume-hyperparameters"
        config = {"width": 32, "layers": 1, "heads": 2, "context": 32}
        nano.train(
            self.prepared, output, config=config, steps=1, seed=45,
            batch_size=2, grad_accum=1, warmup_steps=1, save_every=1,
        )
        with self.assertRaises(nano.TrainingArtifactError):
            nano.train(
                self.prepared, output, config=config, steps=1, seed=45,
                batch_size=3, grad_accum=1, warmup_steps=1, save_every=1,
                resume=True,
            )

    def test_resume_rejects_changed_target_steps(self):
        output = self.root / "resume-mismatch"
        config = {"width": 32, "layers": 1, "heads": 2, "context": 32}
        nano.train(
            self.prepared, output, config=config, steps=1, seed=44,
            batch_size=2, grad_accum=1, warmup_steps=1, save_every=1,
        )
        with self.assertRaises(nano.TrainingArtifactError):
            nano.train(
                self.prepared, output, config=config, steps=2, seed=44,
                batch_size=2, grad_accum=1, warmup_steps=1, save_every=1,
                resume=True,
            )


    def test_weight_loading_rejects_stale_validation_context_policy(self):
        for field in ("evaluation_context_policy", "validation_context_policy", "training_parameters"):
            with self.subTest(field=field):
                output = self.root / f"stale-weight-policy-{field}"
                config = {"width": 32, "layers": 1, "heads": 2, "context": 32}
                nano.train(
                    self.prepared,
                    output,
                    config=config,
                    steps=1,
                    seed=5316,
                    batch_size=2,
                    grad_accum=1,
                    warmup_steps=0,
                    save_every=1,
                )
                manifest_path = output / "manifest.json"
                run_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if field == "training_parameters":
                    run_manifest[field]["evaluation_context_policy"] = "legacy_non_overlapping_v0"
                else:
                    run_manifest[field] = "legacy_non_overlapping_v0"
                manifest_path.write_text(
                    json.dumps(run_manifest, indent=2) + "\n",
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(nano.TrainingArtifactError, "validation context policy"):
                    nano.load_weights(output / "nano-text-v1.safetensors", config)


class FixedLogitModel(torch.nn.Module):
    context = 32

    def __init__(self, token_ids: list[int]):
        super().__init__()
        self.token_ids = token_ids
        self.calls = 0

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        logits = torch.full((*tokens.shape, nano.VOCAB_SIZE), -1000.0, device=tokens.device)
        token_id = self.token_ids[min(self.calls, len(self.token_ids) - 1)]
        self.calls += 1
        logits[:, -1, token_id] = 1000.0
        return logits


class StructuralLogitModel(torch.nn.Module):
    context = 32

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(
            (*tokens.shape, nano.VOCAB_SIZE),
            dtype=torch.float32,
            device=tokens.device,
        )
        logits[..., nano.PAD] = 20.0
        logits[..., nano.BOS] = 20.0
        logits[..., nano.EOS] = 1.0
        return logits


class BoundaryLeakDetectingModel(torch.nn.Module):
    context = 32

    def __init__(self):
        super().__init__()
        self.crossed_document_boundary = False

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        for row in tokens.tolist():
            if 65 in row and 66 in row:
                self.crossed_document_boundary = True
        return torch.zeros((*tokens.shape, nano.VOCAB_SIZE), dtype=torch.float32)


class BatchRecordingModel(nano.Model):
    def __init__(self):
        super().__init__(width=32, layers=1, heads=2, context=32)
        self.seen_batch_sizes: list[int] = []

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        self.seen_batch_sizes.append(tokens.shape[0])
        return super().forward(tokens)



class InputRecordingModel(torch.nn.Module):
    context = 32

    def __init__(self):
        super().__init__()
        self.seen_inputs: list[list[int]] = []

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        self.seen_inputs.extend(tokens.detach().cpu().tolist())
        return torch.zeros(
            (*tokens.shape, nano.VOCAB_SIZE),
            dtype=torch.float32,
            device=tokens.device,
        )


class NanoTextModelTests(unittest.TestCase):
    def test_generation_decodes_bytes_and_stops_at_eos(self):
        model = FixedLogitModel([ord("H"), ord("i"), nano.EOS])
        model.train()
        text = nano.generate(model, "prompt", max_new_tokens=8, temperature=0)
        self.assertEqual(text, "Hi")
        self.assertEqual(model.calls, 3)
        self.assertTrue(model.training)

    def test_generation_never_emits_pad_or_bos(self):
        model = FixedLogitModel([nano.PAD])
        # After structural-token masking, the remaining tied logits select byte 0.
        text = nano.generate(model, "", max_new_tokens=1, temperature=0)
        self.assertEqual(text, "\x00")

    def test_eos_boundary_metrics_use_generation_legal_vocabulary(self):
        model = StructuralLogitModel()
        metrics = nano.eos_boundary_metrics(
            model,
            [{"text": "A sufficiently long document for EOS boundary calibration."}],
        )
        expected_probability = math.exp(1.0) / (256.0 + math.exp(1.0))
        self.assertEqual(
            metrics["probability_policy"],
            nano.EOS_BOUNDARY_METRIC_POLICY,
        )
        self.assertAlmostEqual(
            metrics["mean_eos_probability_at_document_end"],
            expected_probability,
            places=7,
        )
        self.assertAlmostEqual(
            metrics["mean_eos_probability_at_internal_position"],
            expected_probability,
            places=7,
        )

    def test_eos_boundary_metrics_restore_model_training_mode(self):
        model = StructuralLogitModel().train()
        nano.eos_boundary_metrics(
            model,
            [{"text": "A sufficiently long document for EOS boundary calibration."}],
        )
        self.assertTrue(model.training)

    def test_evaluation_uses_batch_size_without_changing_metrics(self):
        torch.manual_seed(91)
        model = BatchRecordingModel()
        stream = nano.build_stream([{
            "text": (
                "The river moved past the village while families prepared for the winter market. "
                "People carried baskets along the road and discussed the work ahead. "
            ) * 8
        }])
        single = nano.evaluate_loss(model, stream, batch_size=1)
        model.seen_batch_sizes.clear()
        batched = nano.evaluate_loss(model, stream, batch_size=8)
        self.assertGreater(max(model.seen_batch_sizes), 1)
        self.assertLessEqual(max(model.seen_batch_sizes), 8)
        self.assertEqual(single["tokens"], batched["tokens"])
        self.assertAlmostEqual(single["loss"], batched["loss"], places=5)
        self.assertTrue(math.isclose(single["perplexity"], batched["perplexity"], rel_tol=1e-6))

    def test_evaluation_uses_overlapping_context_and_scores_each_target_once(self):
        text = "".join(chr(33 + (index % 90)) for index in range(140))
        stream = nano.build_stream([{"text": text}])
        model = InputRecordingModel().train()

        metrics = nano.evaluate_loss(model, stream, batch_size=1)

        stride = model.context // 4
        expected_starts = []
        scored_through = 0
        for start in range(0, len(stream) - 1, stride):
            if scored_through >= len(stream) - 1:
                break
            expected_starts.append(start)
            end = min(start + model.context + 1, len(stream))
            scored_through = max(scored_through, end - 1)

        self.assertEqual(len(model.seen_inputs), len(expected_starts))
        self.assertEqual(model.seen_inputs[0], stream[:model.context])
        self.assertEqual(model.seen_inputs[1], stream[stride:stride + model.context])
        self.assertEqual(metrics["tokens"], len(stream) - 1)
        self.assertEqual(metrics["context_policy"], nano.EVALUATION_CONTEXT_POLICY)
        self.assertEqual(metrics["context_stride_tokens"], stride)
        self.assertTrue(model.training)

    def test_overlapping_evaluation_matches_independent_per_token_context_oracle(self):
        torch.manual_seed(5317)
        model = nano.Model(width=32, layers=1, heads=2, context=32).eval()
        stream = nano.build_stream([
            {"text": "First document has enough different words to exercise the full context window. " * 3},
            {"text": "Second document must restart its context and never see the first document. " * 3},
        ])

        actual = nano.evaluate_loss(model, stream, batch_size=3)
        segments = []
        current = []
        for token in stream:
            current.append(token)
            if token == nano.EOS:
                segments.append(current)
                current = []
        self.assertEqual(current, [])

        # Independent per-target oracle: each target is assigned to the first
        # overlapping window that introduces it. Its causal prefix is therefore
        # the suffix beginning at that window's start, not an unbounded stream
        # prefix. This independently checks the evaluator's window policy and
        # model logits without reusing its batched loss implementation.
        expected_loss = 0.0
        expected_tokens = 0
        stride = model.context // 4
        with torch.no_grad():
            for segment in segments:
                scored_through = 0
                final_target = len(segment) - 1
                for window_start in range(0, final_target, stride):
                    if scored_through >= final_target:
                        break
                    window_end = min(window_start + model.context + 1, len(segment))
                    first_new_target = max(window_start + 1, scored_through + 1)
                    for target_index in range(first_new_target, window_end):
                        prefix = segment[window_start:target_index]
                        inputs = torch.tensor(prefix, dtype=torch.long).unsqueeze(0)
                        target = torch.tensor([segment[target_index]], dtype=torch.long)
                        logits = model(inputs)[:, -1, :]
                        token_loss = torch.nn.functional.cross_entropy(
                            logits, target, reduction="sum"
                        )
                        expected_loss += float(token_loss.item())
                        expected_tokens += 1
                    scored_through = max(scored_through, window_end - 1)

        self.assertEqual(actual["tokens"], expected_tokens)
        self.assertTrue(math.isclose(
            actual["loss"],
            expected_loss / expected_tokens,
            rel_tol=1e-6,
            abs_tol=1e-7,
        ))

    def test_evaluation_scores_each_document_target_exactly_once(self):
        stream = [nano.BOS, *range(140), nano.EOS]
        model = InputRecordingModel()
        scored_targets = []
        original_cross_entropy = torch.nn.functional.cross_entropy

        def capture_targets(logits, targets, *args, **kwargs):
            scored_targets.extend(
                int(value)
                for value in targets.reshape(-1).tolist()
                if int(value) != nano.PAD
            )
            return original_cross_entropy(logits, targets, *args, **kwargs)

        with mock.patch.object(torch.nn.functional, "cross_entropy", side_effect=capture_targets):
            metrics = nano.evaluate_loss(model, stream, batch_size=3)

        expected_targets = [*range(140), nano.EOS]
        self.assertEqual(sorted(scored_targets), expected_targets)
        self.assertEqual(len(scored_targets), len(set(scored_targets)))
        self.assertEqual(metrics["tokens"], len(expected_targets))

    def test_evaluation_restores_model_mode_when_document_validation_fails(self):
        model = InputRecordingModel().train()
        valid_stream = nano.build_stream([{
            "text": "A complete sample document for testing both model execution modes."
        }])
        nano.evaluate_loss(model, valid_stream, batch_size=1)
        self.assertTrue(model.training)

        model.eval()
        nano.evaluate_loss(model, valid_stream, batch_size=1)
        self.assertFalse(model.training)

        with self.assertRaisesRegex(ValueError, "complete BOS/EOS pairs"):
            nano.evaluate_loss(model, [nano.BOS, 65, nano.EOS, nano.BOS], batch_size=1)
        self.assertFalse(model.training)

    def test_evaluation_rejects_nonpositive_batch_size(self):
        model = BatchRecordingModel()
        with self.assertRaises(ValueError):
            nano.evaluate_loss(model, [nano.BOS, 65, nano.EOS], batch_size=0)

    def test_model_is_causal(self):
        torch.manual_seed(7)
        model = nano.Model(width=32, layers=1, heads=2, context=32).eval()
        prefix = torch.tensor([[nano.BOS, 65, 66, 67]], dtype=torch.long)
        extended = torch.tensor([[nano.BOS, 65, 66, 67, 88, 89]], dtype=torch.long)
        with torch.no_grad():
            left = model(prefix)
            right = model(extended)
        self.assertTrue(torch.allclose(left, right[:, :prefix.shape[1]], atol=1e-6, rtol=1e-5))

    def test_sample_batch_accepts_exact_minimum_stream_length(self):
        context = 32
        stream = torch.arange(context + 1, dtype=torch.long)
        generator = torch.Generator().manual_seed(13)
        x, y = nano.sample_batch(stream, batch_size=1, context=context, generator=generator)
        self.assertTrue(torch.equal(x[0], stream[:-1]))
        self.assertTrue(torch.equal(y[0], stream[1:]))

    def test_sample_batch_pads_documents_when_corpus_is_shorter_than_context(self):
        stream = torch.tensor(
            [nano.BOS, 65, nano.EOS, nano.BOS, 66, nano.EOS],
            dtype=torch.long,
        )
        inputs, targets = nano.sample_batch(
            stream,
            batch_size=4,
            context=8,
            generator=torch.Generator().manual_seed(42),
        )
        self.assertEqual(tuple(inputs.shape), (4, 8))
        self.assertEqual(tuple(targets.shape), (4, 8))
        self.assertFalse(torch.any(targets == nano.BOS).item())
        for row in inputs.tolist():
            content = set(row) & {65, 66}
            self.assertLessEqual(len(content), 1)
        self.assertTrue(torch.any(targets == nano.PAD).item())

    def test_sample_batch_never_mixes_neighboring_documents(self):
        stream = nano.build_stream([
            {"text": "A" * 48},
            {"text": "B" * 48},
        ])
        inputs, _targets = nano.sample_batch(
            stream,
            batch_size=256,
            context=8,
            generator=torch.Generator().manual_seed(41),
        )
        for row in inputs.tolist():
            content_bytes = set(row) & {65, 66}
            self.assertLessEqual(len(content_bytes), 1)

    def test_evaluation_resets_context_at_document_boundaries(self):
        model = BoundaryLeakDetectingModel()
        stream = nano.build_stream([
            {"text": "A" * 48},
            {"text": "B" * 48},
        ])
        metrics = nano.evaluate_loss(model, stream, batch_size=8)
        self.assertGreater(metrics["tokens"], 0)
        self.assertFalse(model.crossed_document_boundary)

    def test_sample_batch_never_uses_structural_bos_as_a_target(self):
        stream = nano.build_stream([
            {"text": "First document contains a few complete sentences for model training."},
            {"text": "Second document contains another set of complete sentences for training."},
        ])
        _inputs, targets = nano.sample_batch(
            stream,
            batch_size=32,
            context=8,
            generator=torch.Generator().manual_seed(17),
        )
        self.assertFalse(torch.any(targets == nano.BOS).item())

    def test_evaluation_excludes_eos_to_bos_boundary_targets(self):
        model = BatchRecordingModel()
        stream = [
            nano.BOS, 65, nano.EOS,
            nano.BOS, 66, nano.EOS,
        ]
        metrics = nano.evaluate_loss(model, stream, batch_size=2)
        self.assertEqual(metrics["tokens"], 4)

    def test_sample_batch_can_select_last_valid_window(self):
        stream = torch.arange(200, dtype=torch.long)
        context = 32
        final_start = len(stream) - context - 1
        generator = torch.Generator().manual_seed(12)
        with mock.patch("nano_text.torch.randint", return_value=torch.tensor([final_start])):
            x, y = nano.sample_batch(stream, batch_size=1, context=context, generator=generator)
        self.assertEqual(x[0, 0].item(), final_start)
        self.assertEqual(y[0, -1].item(), len(stream) - 1)

    def test_sample_batch_accepts_prebuilt_tensor(self):
        stream = torch.arange(200, dtype=torch.long)
        generator = torch.Generator().manual_seed(11)
        x, y = nano.sample_batch(stream, batch_size=2, context=32, generator=generator)
        self.assertEqual(tuple(x.shape), (2, 32))
        self.assertTrue(torch.equal(x[:, 1:], y[:, :-1]))


if __name__ == "__main__":
    unittest.main()
