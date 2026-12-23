import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from nano51_review_gate import inspect, ArtifactError

CANDIDATE = "0b62589cd92bd558bdcf8e5466943f7248a9d5a1"


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")


def write_sums(root):
    lines = []
    for path in sorted(root.iterdir()):
        if path.is_file() and path.name != "SHA256SUMS":
            lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    (root / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")


class Nano51GateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.panel = root / "panel"
        self.inputs = root / "inputs"
        self.checkpoint = root / "checkpoint"
        self.panel.mkdir(); self.inputs.mkdir(); self.checkpoint.mkdir()
        self.frozen = root / "frozen.json"
        self.disposition = root / "disposition.json"
        self.tokenizer = root / "tokenizer.json"
        self.review = root / "review.json"

        sources = []
        source_ids = list(range(10, 20))
        for source_id in source_ids:
            raw_name, meta_name = f"pg{source_id}.txt", f"pg{source_id}-metadata.html"
            (self.panel / raw_name).write_text(f"source edition {source_id}", encoding="utf-8")
            (self.panel / meta_name).write_text(f"metadata edition {source_id}", encoding="utf-8")
            sources.append({
                "id": source_id, "title": f"Edition {source_id}",
                "source_sha256": hashlib.sha256((self.panel / raw_name).read_bytes()).hexdigest(),
                "metadata_sha256": hashlib.sha256((self.panel / meta_name).read_bytes()).hexdigest(),
            })

        rows = []
        for index in range(512):
            source_id = source_ids[index % 10]
            text = f"Distinct narrative passage {index} from source {source_id}."
            rows.append({"id": index + 1, "source_book": source_id, "text": text,
                         "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                         "normalized_sha256": hashlib.sha256(f"normalized {index}".encode()).hexdigest()})
        (self.panel / "candidate-panel.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        selected = {str(source_id): sum(1 for r in rows if r["source_book"] == source_id) for source_id in source_ids}
        write_json(self.panel / "manifest.json", {
            "selected_passages": 512, "selected_per_book": selected, "sources": sources,
            "training_admission": 0, "final_evaluation_admission": 0,
            "historical_clearance_complete": False,
        })
        write_sums(self.panel)

        narrative = []
        for index in range(256):
            source_id = source_ids[index % 10]
            donor_id = next(r["id"] for r in rows if r["source_book"] != source_id)
            ordered = [index % 100 + 1] * 72 + [777] * 24
            shuffled = [index % 100 + 2] * 72 + [777] * 24
            unrelated = [index % 100 + 3] * 72 + [777] * 24
            narrative.append({"id": index + 1, "source_book": source_id, "donor_id": donor_id,
                              "donor_book": rows[donor_id - 1]["source_book"], "target_start": 72,
                              "ordered": ordered, "shuffled": shuffled, "unrelated": unrelated})
        write_json(self.inputs / "narrative-candidates.json", narrative)
        write_json(self.inputs / "generation-candidates.json", [
            {"id": f"prompt-{i}", "prompt": f"Tell a short story about subject {i}.", "requires_ending": True}
            for i in range(100)
        ])
        (self.inputs / "supplemental-rejected.txt").write_text("", encoding="utf-8")
        write_json(self.inputs / "supplemental-screen.json", {
            "candidate_panel_sha256": hashlib.sha256((self.panel / "candidate-panel.jsonl").read_bytes()).hexdigest(),
            "historical_clearance_complete": False, "independent_review": "pending",
            "rejected_ids": [], "surviving_passages": 512,
        })
        self.tokenizer.write_text("test tokenizer bytes", encoding="utf-8")
        write_json(self.inputs / "manifest.json", {
            "panel_sha256": hashlib.sha256((self.panel / "candidate-panel.jsonl").read_bytes()).hexdigest(),
            "tokenizer_sha256": hashlib.sha256(self.tokenizer.read_bytes()).hexdigest(),
            "passages": 512, "narrative_triplets": 256, "generation_prompts": 100,
            "final_evaluation_admission": 0, "actual_updates": 0, "scores_computed": False,
            "human_review_required": True, "promotion": "blocked",
        })
        write_sums(self.inputs)

        model_bytes = {
            "model-fp32.safetensors": b"fp32 checkpoint fixture",
            "model-int8.safetensors": b"int8 checkpoint fixture",
            "model-step492640.pt": b"optimizer checkpoint fixture",
        }
        for name, data in model_bytes.items():
            (self.checkpoint / name).write_bytes(data)
        write_json(self.frozen, {
            "candidate": {"commit": CANDIDATE, "step": 492640, "path": "foundation47/wide-output",
                          "fp32_sha256": hashlib.sha256(model_bytes["model-fp32.safetensors"]).hexdigest(),
                          "int8_sha256": hashlib.sha256(model_bytes["model-int8.safetensors"]).hexdigest(),
                          "checkpoint_sha256": hashlib.sha256(model_bytes["model-step492640.pt"]).hexdigest()},
            "config": {"vocab": 1028},
        })
        write_json(self.disposition, {"disposition": "archived_experimental_snapshot", "qualified_v1_release": False,
                                      "training": {"stopped": True, "further_v1_updates_authorized": 0}})

    def tearDown(self):
        self.temp.cleanup()

    def run_gate(self, review=None):
        return inspect(self.panel, self.inputs, self.frozen, self.disposition, self.tokenizer, self.checkpoint, review)

    def test_valid_immutable_inputs_remain_blocked_without_review(self):
        report = self.run_gate()
        self.assertEqual(report["status"], "BLOCKED_PENDING_INDEPENDENT_REVIEW")
        self.assertIn("independent_review_record_missing", report["review_blockers"])
        self.assertFalse(report["scoring_performed"])
        self.assertEqual(report["training_updates"], 0)

    def test_complete_hash_bound_review_only_allows_separate_scoring(self):
        panel_sums = {line.split("  ")[1]: line.split("  ")[0] for line in (self.panel / "SHA256SUMS").read_text().splitlines()}
        input_sums = {line.split("  ")[1]: line.split("  ")[0] for line in (self.inputs / "SHA256SUMS").read_text().splitlines()}
        expected = {
            "frozen_manifest_sha256": hashlib.sha256(self.frozen.read_bytes()).hexdigest(),
            "disposition_sha256": hashlib.sha256(self.disposition.read_bytes()).hexdigest(),
            "tokenizer_sha256": hashlib.sha256(self.tokenizer.read_bytes()).hexdigest(),
            "fp32_weights_sha256": hashlib.sha256((self.checkpoint / "model-fp32.safetensors").read_bytes()).hexdigest(),
            "int8_weights_sha256": hashlib.sha256((self.checkpoint / "model-int8.safetensors").read_bytes()).hexdigest(),
            "optimizer_state_sha256": hashlib.sha256((self.checkpoint / "model-step492640.pt").read_bytes()).hexdigest(),
            "panel_manifest_sha256": panel_sums["manifest.json"],
            "candidate_panel_sha256": panel_sums["candidate-panel.jsonl"],
            "input_manifest_sha256": input_sums["manifest.json"],
            "supplemental_screen_sha256": input_sums["supplemental-screen.json"],
            "narrative_candidates_sha256": input_sums["narrative-candidates.json"],
            "generation_candidates_sha256": input_sums["generation-candidates.json"],
        }
        sources = []
        for source_id in range(10, 20):
            sources.append({"id": source_id, "decision": "cleared_for_evaluation", "jurisdictions_reviewed": ["US", "CA"],
                            "evidence_urls": [f"https://example.test/rights/{source_id}"], "basis": "Independently reviewed edition-level rights evidence."})
        write_json(self.review, {
            "schema_version": 1, "signed_at_utc": "2026-12-22T20:00:00Z",
            "reviewer": {"full_name": "Independent Reviewer", "affiliation": "External QA", "public_profile_url": "https://example.test/reviewer",
                         "independent_from_development": True, "conflicts_disclosed": True, "identity_verified_by_owner": True},
            "reviewed_artifact_hashes": expected,
            "rights_review": {"historical_and_territorial_clearance_complete": True, "sources": sources},
            "leakage_review": {"training_overlap_checked": True, "all_prior_evaluation_overlap_checked": True,
                               "quarantine_checked": True, "customer_data_absent": True},
            "panel_review": {"passage_panel_approved": True, "narrative_panel_approved": True,
                             "generation_prompts_approved": True, "input_review_complete": True},
        })
        report = self.run_gate(self.review)
        self.assertEqual(report["status"], "READY_FOR_SEPARATE_SCORING")
        self.assertFalse(report["scoring_performed"])
        self.assertFalse(report["qualified_v1_release"])
        self.assertFalse(report["production_approved"])

    def test_review_cannot_be_reused_after_panel_changes(self):
        write_json(self.review, {"schema_version": 1, "reviewed_artifact_hashes": {"candidate_panel_sha256": "0" * 64}})
        report = self.run_gate(self.review)
        self.assertIn("review_hash_mismatch:candidate_panel_sha256", report["review_blockers"])

    def test_corrupt_source_artifact_fails_integrity(self):
        (self.panel / "pg10.txt").write_text("tampered", encoding="utf-8")
        with self.assertRaises(ArtifactError):
            self.run_gate()

    def test_mismatched_narrative_target_suffix_fails(self):
        data = json.loads((self.inputs / "narrative-candidates.json").read_text())
        data[0]["unrelated"][72] = 12
        write_json(self.inputs / "narrative-candidates.json", data)
        write_sums(self.inputs)
        with self.assertRaises(ArtifactError):
            self.run_gate()

    def test_checkpoint_mismatch_fails_closed(self):
        (self.checkpoint / "model-int8.safetensors").write_bytes(b"tampered int8")
        with self.assertRaises(ArtifactError):
            self.run_gate()


if __name__ == "__main__":
    unittest.main()
