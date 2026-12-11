import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from tinystories_import import export, stories, SEPARATOR


class ImportTests(unittest.TestCase):
    def test_boundaries(self):
        data = ' First story. ' + SEPARATOR + '\n' + SEPARATOR + 'Last story.'
        for size in range(1, 30):
            self.assertEqual(list(stories(io.StringIO(data), size)), [(0, 'First story.'), (2, 'Last story.')])

    def test_verified_export_and_dedup(self):
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d) / 'stories.txt', Path(d) / 'rows.jsonl'
            raw = ('First story.' + SEPARATOR + 'FIRST STORY!' + SEPARATOR + 'Another story.' + SEPARATOR + 'Unused.').encode()
            src.write_bytes(raw)
            sha = hashlib.sha256(raw).hexdigest()
            result = export(src, out, 'validation', 2, expected_sha=sha)
            self.assertEqual(result['quarantined_documents'], 2)
            self.assertEqual(result['exact_duplicates_skipped'], 1)
            rows = [json.loads(x) for x in out.read_text().splitlines()]
            self.assertEqual([r['upstream_id'] for r in rows], ['validation:0', 'validation:2'])
            self.assertTrue(all(r['split'] == 'quarantine' for r in rows))
            with self.assertRaises(FileExistsError):
                export(src, out, 'validation', 2, expected_sha=sha)

    def test_invalid_hash_no_output(self):
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d) / 'stories.txt', Path(d) / 'rows.jsonl'
            src.write_text('Some text.')
            with self.assertRaises(ValueError):
                export(src, out, 'train', 2)
            self.assertFalse(out.exists())

    def test_oversized_story(self):
        with self.assertRaises(ValueError):
            list(stories(io.StringIO('x' * 50), chunk_size=3, max_chars=20))


if __name__ == '__main__':
    unittest.main()
