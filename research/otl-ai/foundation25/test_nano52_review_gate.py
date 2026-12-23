import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from nano52_review_gate import inspect, PanelError


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")


def write_sums(root):
    lines = []
    for path in sorted(root.iterdir()):
        if path.is_file() and path.name != "SHA256SUMS":
            lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    (root / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")


class Nano52ReviewGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.panel = self.root / "panel"
        self.panel.mkdir()
        sources = []
        source_ids = list(range(10, 20))
        for source_id in source_ids:
            raw = f"pg{source_id}.txt"
            meta = f"pg{source_id}-metadata.html"
            (self.panel / raw).write_text(f"source edition {source_id}", encoding="utf-8")
            (self.panel / meta).write_text(f"metadata edition {source_id}", encoding="utf-8")
            sources.append({
                "id": source_id, "title": f"Work {source_id}", "author": f"Author {source_id}",
                "original_publication_year": 1900, "author_death_year": 1920,
                "edition_url": f"https://example.test/edition/{source_id}",
                "metadata_url": f"https://example.test/metadata/{source_id}",
                "source_sha256": hashlib.sha256((self.panel / raw).read_bytes()).hexdigest(),
                "metadata_sha256": hashlib.sha256((self.panel / meta).read_bytes()).hexdigest(),
            })
        rows = []
        for index in range(512):
            source_id = source_ids[index % 10]
            text = (f"Distinct passage number {index}, from the selected source edition {source_id}. " * 12).strip()
            rows.append({
                "id": index + 1, "source_book": source_id, "source_author": f"Author {source_id}",
                "text": text, "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "normalized_sha256": hashlib.sha256(" ".join(__import__("re").findall(r"[^\W_]+(?:'[^\W_]+)*", text.lower())).encode()).hexdigest(),
            })
        (self.panel / "candidate-panel.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )
        counts = {str(source_id): sum(row["source_book"] == source_id for row in rows) for source_id in source_ids}
        (self.panel / "rejected.txt").write_text("1\n", encoding="utf-8")
        (self.panel / "execution-source.txt").write_text("fixture-commit\n", encoding="utf-8")
        write_json(self.panel / "manifest.json", {
            "selected_passages": 512, "independent_source_works": 10, "independent_authors": 10,
            "sources": sources, "selected_per_book": counts, "rejected_passages": 1,
            "total_comparison_records": 2769000,
            "comparison_counts": {"nano50_candidate_passages": 512, "nano50_generation_prompts": 100},
            "training_admission": 0, "final_evaluation_admission": 0, "scores_computed": False,
            "actual_updates": 0, "historical_clearance_complete": False,
            "independent_review": "pending", "promotion": "blocked",
        })
        write_sums(self.panel)
        self.review = self.root / "review.json"

    def tearDown(self):
        self.temp.cleanup()

    def test_missing_review_stays_blocked(self):
        result = inspect(self.panel)
        self.assertEqual(result["status"], "BLOCKED_PENDING_INDEPENDENT_REVIEW")
        self.assertFalse(result["scoring_performed"])
        self.assertEqual(result["training_admission"], 0)

    def _write_complete_review(self):
        sums = {
            line.split("  ", 1)[1]: line.split("  ", 1)[0]
            for line in (self.panel / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        }
        sums["SHA256SUMS"] = hashlib.sha256((self.panel / "SHA256SUMS").read_bytes()).hexdigest()
        source_rows = []
        for source_id in range(10, 20):
            source_rows.append({
                "id": source_id, "decision": "cleared_for_evaluation",
                "jurisdictions_reviewed": ["CA", "US"],
                "evidence_urls": [f"https://example.test/rights/{source_id}"],
                "basis": "Edition-specific author, publication and territory evidence reviewed.",
                "edition_specific_material_reviewed": True,
            })
        write_json(self.review, {
            "schema_version": 1, "signed_at_utc": "2026-12-22T21:00:00Z",
            "reviewer": {
                "full_name": "Independent Reviewer", "affiliation": "External QA",
                "public_profile_url": "https://example.test/reviewer",
                "independent_from_development": True, "conflicts_disclosed": True,
                "identity_verified_by_owner": True,
            },
            "reviewed_artifact_hashes": sums,
            "rights_review": {"complete": True, "sources": source_rows},
            "leakage_review": {
                "tinystories_train_checked": True, "tinystories_validation_checked": True,
                "prior_quarantine_checked": True, "prior_nano50_panel_and_prompts_checked": True,
                "prior_model_evaluation_checked": True, "prior_rehearsal_prompts_and_outputs_checked": True,
                "customer_data_absent": True,
            },
            "panel_review": {
                "all_ten_sources_reviewed": True, "passage_quality_approved": True,
                "source_balance_approved": True, "overlap_report_approved": True,
            },
        })

    def test_complete_hash_bound_review_only_allows_evaluation_design(self):
        self._write_complete_review()
        result = inspect(self.panel, self.review)
        self.assertEqual(result["status"], "READY_FOR_SEPARATE_EVALUATION_DESIGN")
        self.assertFalse(result["scoring_performed"])
        self.assertFalse(result["production_approved"])

    def test_review_expires_when_panel_bytes_change(self):
        self._write_complete_review()
        with (self.panel / "candidate-panel.jsonl").open("a", encoding="utf-8") as stream:
            stream.write("\n")
        with self.assertRaises(PanelError):
            inspect(self.panel, self.review)

    def test_tampered_source_is_rejected(self):
        (self.panel / "pg10.txt").write_text("tampered", encoding="utf-8")
        with self.assertRaises(PanelError):
            inspect(self.panel)

    def test_source_count_or_author_duplication_is_rejected(self):
        manifest = json.loads((self.panel / "manifest.json").read_text(encoding="utf-8"))
        manifest["sources"][-1]["author"] = manifest["sources"][0]["author"]
        write_json(self.panel / "manifest.json", manifest)
        write_sums(self.panel)
        with self.assertRaises(PanelError):
            inspect(self.panel)

    def test_unbalanced_panel_is_rejected(self):
        rows = [json.loads(line) for line in (self.panel / "candidate-panel.jsonl").read_text().splitlines()]
        rows[0]["source_book"] = 11
        rows[0]["source_author"] = "Author 11"
        (self.panel / "candidate-panel.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        write_sums(self.panel)
        with self.assertRaises(PanelError):
            inspect(self.panel)


if __name__ == "__main__":
    unittest.main()
