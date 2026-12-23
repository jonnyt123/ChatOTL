""""Offline tests for Nano52's deterministic panel selection and source ledger."""
import unittest

from nano52_panel import SPECS, PANEL_SIZE, validate_specs, select_round_robin


class Nano52PanelTests(unittest.TestCase):
    def test_ten_distinct_authors_and_works(self):
        self.assertTrue(validate_specs())
        self.assertEqual(len({row[0] for row in SPECS}), 10)
        self.assertEqual(len({row[2] for row in SPECS}), 10)

    def test_candidate_screen_dates(self):
        for _, _, _, publication, death in SPECS:
            self.assertLessEqual(publication, 1930)
            self.assertLessEqual(death, 1955)

    def test_round_robin_selection_is_balanced(self):
        rows = []
        row_id = 1
        for book, *_ in SPECS:
            for index in range(60):
                rows.append({
                    "id": row_id,
                    "source_book": book,
                    "normalized_sha256": f"{row_id:064x}",
                    "text": f"passage {row_id}",
                })
                row_id += 1
        chosen = select_round_robin(rows)
        self.assertEqual(len(chosen), PANEL_SIZE)
        counts = {book: sum(item["source_book"] == book for item in chosen) for book, *_ in SPECS}
        self.assertEqual(set(counts.values()), {51, 52})
        self.assertEqual(len({item["id"] for item in chosen}), PANEL_SIZE)

    def test_round_robin_selection_is_reproducible(self):
        rows = []
        row_id = 1
        for book, *_ in SPECS:
            for _ in range(60):
                rows.append({"id": row_id, "source_book": book, "normalized_sha256": f"{row_id:064x}"})
                row_id += 1
        self.assertEqual(select_round_robin(rows), select_round_robin(rows))

    def test_insufficient_panel_rejected(self):
        with self.assertRaises(ValueError):
            select_round_robin([])

    def test_duplicate_author_spec_rejected(self):
        invalid = list(SPECS)
        invalid[-1] = (*invalid[-1][:2], SPECS[0][2], *invalid[-1][3:])
        with self.assertRaises(ValueError):
            validate_specs(tuple(invalid))


if __name__ == "__main__":
    unittest.main()
